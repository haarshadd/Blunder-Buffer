import sqlite3
from datetime import datetime,timezone

from core.ledger import init_ledger
from live.events import ChessGameEvent
from workers.realtime_chess import RealtimeChessWorker
from live.config import TournamentConfig


class FakeAdapter:
    def __init__(self):
        self.poll_count = 0

    def fetch_events(self, round_number):
        self.poll_count += 1

        result = None if self.poll_count < 4 else "white"

        return [
            ChessGameEvent(
                tournament_id="recovery-test",
                section="open",
                round_number=round_number,
                board=1,
                white="Carlsen, Magnus",
                black="Caruana, Fabiano",
                eco={2:"C00",3:"C02"}.get(self.poll_count),
                white_rating=2860,
                scheduled_time=datetime(2026,9,11,tzinfo=timezone.utc),
                result=result,
                source="test",
            )
        ]

    def close(self):
        pass


def test_worker_resolves_finished_event_after_state_restart(tmp_path):
    db_path = str(tmp_path / "test.db")

    init_ledger(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE baseline_features (
            game_id INTEGER,
            date TEXT,
            white TEXT,
            black TEXT,
            white_elo REAL,
            black_elo REAL,
            elo_diff REAL,
            has_elo INTEGER,
            white_historical_wins INTEGER,
            black_historical_wins INTEGER,
            historical_draws INTEGER,
            target_result INTEGER,
            w_rest REAL,
            b_rest REAL,
            w_fatigue REAL,
            b_fatigue REAL,
            w_tilt REAL,
            b_tilt REAL,
            black_draw_rate_10 REAL
        )
    """)
    conn.executemany(
        """
        INSERT INTO baseline_features (
            game_id, date, white, black,
            white_elo, black_elo, elo_diff, has_elo,
            white_historical_wins, black_historical_wins,
            historical_draws, target_result,
            w_rest, b_rest, w_fatigue, b_fatigue,
            w_tilt, b_tilt, black_draw_rate_10
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (1, "2026-09-10", "Carlsen, Magnus", "Other, Player",
             2840, 2500, 340, 1, 50, 10, 5, 1, 0, 0, 0, 0, 0, 0, 0),
            (2, "2026-09-10", "Other, Player", "Caruana, Fabiano",
             2500, 2790, -290, 1, 10, 20, 5, -1, 0, 0, 0, 0, 0, 0, 0),
        ],
    )
    conn.commit()
    conn.close()


    config = TournamentConfig(
        tournament_id="recovery-test",
        section="open",
        poll_seconds=5,
    )

    adapter = FakeAdapter()
    worker = RealtimeChessWorker(config, adapter, db_path)

    # First poll: game has not finished, so T0 is generated.
    first = worker.poll_round(1)
    assert len(first["new"]) == 1
    assert first["new"][0].has_result is False

    opening = worker.poll_round(1)
    assert opening["changed"][0].eco == "C00"
    restarted = RealtimeChessWorker(config, adapter, db_path)
    restarted.poll_round(1)  # revised ECO must not replace the first T1
    second = RealtimeChessWorker(config, adapter, db_path).poll_round(1)
    assert second["finished"][0].result == "white"
    key = first["new"][0].event_id
    conn = sqlite3.connect(db_path)
    query = """SELECT event_id,actual_outcome,surprise_score,resolved_at
               FROM predictions_ledger ORDER BY id"""
    original = conn.execute(query).fetchall()
    assert [r[0] for r in original] == [key,key+":t1:C00"]
    assert all(r[1]=="white" and r[2]>=0 and r[3] for r in original)
    from core.ledger import resolve_prediction
    assert resolve_prediction(db_path,key,"pregame_meta_wd_v1","black") is None
    RealtimeChessWorker(config, adapter, db_path).poll_round(1)
    assert conn.execute(query).fetchall() == original
    conn.close()

    from core.replay_buffer import build_training_batch
    from train_meta import fetch_features_for_batch
    for version in ("pregame_meta_wd_v1","opening_meta_v1"):
        batch = build_training_batch(db_path,"chess",version,10,"2000","1990")
        assert len(batch) == 1
        frame = fetch_features_for_batch(batch,db_path)
        assert len(frame) == 1
        assert frame.iloc[0].target_result == 2
        assert frame.iloc[0].elo_diff == 70
        assert ("eco_oof_prob_white" in frame) == (version=="opening_meta_v1")
