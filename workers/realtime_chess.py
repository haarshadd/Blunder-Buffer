"""Poll tournament rounds and reconcile predictions with the durable ledger."""
from __future__ import annotations

import argparse
import time
import sqlite3
import requests
from contextlib import closing

from dataclasses import dataclass
from datetime import datetime, timezone

from live.config import TournamentConfig, SOURCES
from live.events import ChessGameEvent
from live.tournament_store import record_round
from live.staged_predict import stage0, stage1, DB_PATH
from core.ledger import init_ledger, resolve_prediction
from workers.adapters.lichess_broadcast import LichessBroadcastAdapter

from workers.adapters.base import (
    ChessSourceAdapter,
)

from workers.adapters.chess_results import (
    ChessResultsAdapter,
)


@dataclass
class WorkerState:

    events: dict[str, ChessGameEvent]

    def __init__(self):
        self.events = {}

    def apply(
        self,
        incoming: list[ChessGameEvent],
    ):
        """
        Compare incoming events against previous state.

        Returns:

            new_events
            changed_events
        """

        new_events = []
        changed_events = []

        for event in incoming:

            previous = self.events.get(
                event.event_id
            )

            if previous is None:

                self.events[
                    event.event_id
                ] = event

                new_events.append(event)

            elif previous != event:

                self.events[
                    event.event_id
                ] = event

                changed_events.append(event)

        return (
            new_events,
            changed_events,
        )


class RealtimeChessWorker:

    def __init__(
        self,
        config: TournamentConfig,
        adapter: ChessSourceAdapter,
        db_path=None,
    ):

        self.db_path = db_path if db_path is not None else DB_PATH
        init_ledger(self.db_path)
        self.config = config
        self.adapter = adapter

        self.state = WorkerState()

        self._stop = False
        self.official_results = {}

    def stop(self):
        self._stop = True

    def poll_round(
        self,
        round_number: int,
    ):

        events = (
            self.adapter.fetch_events(
                round_number
            )
        )

        if self.official_results:
            from workers.adapters.chessmanager import name_key
            def apply_official(event):
                result = self.official_results.get((round_number,name_key(event.white),name_key(event.black)))
                if result:
                    return event.with_updates(result=result,status="finished")
                return event
            events = [apply_official(e) for e in events]
        if isinstance(self.adapter, LichessBroadcastAdapter):
            record_round(self.db_path, events, self.adapter.tour, len(self.adapter.rounds))

        (
            new_events,
            changed_events,
        ) = self.state.apply(events)

        finished = [
            event
            for event in (
                changed_events
                + new_events
            )
            if event.has_result
        ]

        now = datetime.now(
            timezone.utc
        ).isoformat()

        print(
            f"[{now}] "
            f"round={round_number} "
            f"fetched={len(events)} "
            f"new={len(new_events)} "
            f"changed={len(changed_events)} "
            f"finished={len(finished)}"
        )

        for event in new_events:
            print(f"  NEW {event.event_id} {event.status}")
        for event in changed_events:
            print(f"  UPD {event.event_id} {event.status} {event.result}")

        for event in new_events + changed_events:
            try:
                self.reconcile(event)
            except Exception:
                # Retry even if the next source snapshot is unchanged.
                for pending in new_events + changed_events:
                    self.state.events.pop(pending.event_id, None)
                raise
        return {
            "events": events,
            "new": new_events,
            "changed": changed_events,
            "finished": finished,
        }

    def reconcile(self, event):
        key = event.event_id
        # Include pre-snapshot ledger entries, even if the final PGN lost its ECO.
        prefix = key + ":t1:"
        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute("""
                SELECT event_id, model_version_id, resolved_at FROM predictions_ledger
                WHERE event_id=? AND sport='chess'
                UNION ALL
                SELECT event_id, model_version_id, resolved_at FROM predictions_ledger
                WHERE event_id>=? AND event_id<? AND sport='chess'
            """, (key, prefix, key + ":t1;")).fetchall()
        if event.has_result:
            for event_id, version, resolved in rows:
                if resolved is None:
                    score = resolve_prediction(self.db_path, event_id, version, event.result)
                    if score is not None:
                        print(f"  RESOLVED {event_id} {event.result} surprise={score:.4f}")
            return
        if event.status == "cancelled" or any(row[2] for row in rows):
            return
        args = dict(white=event.white, black=event.black, event_id=key, db_path=self.db_path,
                    as_of_date=datetime.now(timezone.utc).date().isoformat(),
                    scheduled_time=event.scheduled_time, white_rating=event.white_rating,
                    black_rating=event.black_rating, white_fide_id=event.white_fide_id,
                    black_fide_id=event.black_fide_id, use_fide=event.source=="lichess_broadcast")
        if self.config.predict_pregame and not any(row[0] == key for row in rows):
            print("  T0", stage0(**args)["probabilities"])
        if event.eco and not any(row[0].startswith(prefix) for row in rows):
            print("  T1", stage1(eco=event.eco, **args)["probabilities"])

    def run(
        self,
        rounds: list[int],
    ):

        try:

            while not self._stop:

                for round_number in rounds:

                    try:
                        self.poll_round(round_number)
                    except requests.RequestException as error:
                        print(f"Round {round_number} fetch failed: {error}")
                        if error.response is not None and error.response.status_code == 429:
                            time.sleep(60)
                            break

                if self._stop:
                    break

                time.sleep(
                    max(
                        5,
                        self.config.poll_seconds,
                    )
                )

        finally:

            self.adapter.close()


def build_adapter(
    config: TournamentConfig,
) -> ChessSourceAdapter:

    if config.source == "lichess_broadcast":
        return LichessBroadcastAdapter(config.tournament_id, config.section)

    if config.source == "chess_results":

        return ChessResultsAdapter(
            tournament_id=config.tournament_id,
            section=config.section,
        )

    raise ValueError(
        f"Unsupported chess source: "
        f"{config.source}"
    )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Blunder Buffer "
            "real-time chess worker"
        )
    )

    parser.add_argument(
        "--tournament-id",
        required=True,
    )

    parser.add_argument(
        "--section",
        default="open",
    )

    parser.add_argument(
        "--round",
        type=int,
        action="append",
        dest="rounds",
    )

    parser.add_argument(
        "--poll",
        type=int,
        default=60,
    )

    parser.add_argument("--once", action="store_true", help="Sync selected rounds once and exit")
    parser.add_argument("--source", choices=SOURCES, default="chess_results")
    parser.add_argument("--db-path", default=DB_PATH)
    args = parser.parse_args()

    rounds = (
        args.rounds
        or [1]
    )

    config = TournamentConfig(
        tournament_id=args.tournament_id,
        source=args.source,
        section=args.section,
        poll_seconds=max(
            5,
            args.poll,
        ),
    )

    worker = RealtimeChessWorker(
        config,
        build_adapter(config),
        db_path=args.db_path,
    )

    if args.once:
        try:
            for n in rounds:
                worker.poll_round(n)
        finally:
            worker.adapter.close()
    else:
        worker.run(rounds)


if __name__ == "__main__":
    main()