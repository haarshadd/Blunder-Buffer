"""Poll a public Lichess broadcast, using one-based round ordering."""
from datetime import datetime, timezone
from io import StringIO
import re
import time

import chess.pgn
import requests

from live.events import ChessGameEvent
from workers.adapters.base import ChessSourceAdapter

API = "https://lichess.org/api/broadcast"
RESULTS = {"1-0": "white", "0-1": "black", "1/2-1/2": "draw"}
# Conservative, longest matching standard-start prefix. Unknown lines wait for ECO.
PREFIXES = {
    "e2e4 e7e5 g1f3 b8c6 f1b5": "C60",
    "e2e4 e7e5 g1f3 b8c6 f1c4": "C50",
    "e2e4 e7e5 g1f3 g8f6": "C42",
    "e2e4 e7e5 g1f3 b8c6": "C44",
    "e2e4 c7c5 g1f3 d7d6": "B50",
    "e2e4 c7c5 g1f3 b8c6": "B30",
    "e2e4 c7c5 g1f3 e7e6": "B40",
    "e2e4 e7e6 d2d4 d7d5": "C00",
    "e2e4 c7c6 d2d4 d7d5": "B12",
    "d2d4 d7d5 c2c4 e7e6": "D30",
    "d2d4 d7d5 c2c4 c7c6": "D10",
    "d2d4 d7d5 c2c4 d5c4": "D20",
    "d2d4 g8f6 c2c4 g7g6": "E60",
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4": "E20",
}


def opening(headers, moves):
    code = headers.get("ECO", "").strip().upper()
    if re.fullmatch("[A-E][0-9]{2}", code):
        return code
    if "FEN" not in headers:
        for size in range(min(10, len(moves)), 3, -1):
            code = PREFIXES.get(" ".join(moves[:size]))
            if code:
                return code
    return None


def number(value):
    return int(value) if value and value.isdecimal() and int(value) else None


class LichessBroadcastAdapter(ChessSourceAdapter):
    def __init__(self, tournament_id, section="open", session=None):
        self.tournament_id = tournament_id
        self.section = section
        self.session = session or requests.Session()
        self.rounds = []
        self.tour = {}
        self.refresh_at = 0

    def schedule(self):
        if time.monotonic() >= self.refresh_at:
            response = self.session.get(f"{API}/{self.tournament_id}", timeout=20)
            response.raise_for_status()
            body = response.json()
            self.rounds = body["rounds"]
            self.tour = body.get("tour", {})
            self.refresh_at = time.monotonic() + 60
        return self.rounds

    def fetch_events(self, round_number):
        if round_number < 1:
            raise ValueError("Round numbers start at 1")
        self.schedule()
        if round_number > len(self.rounds):
            return []
        info = self.rounds[round_number - 1]
        timestamp = info.get("startsAt") or info.get("startedAt")
        start = datetime.fromtimestamp(timestamp / 1000, timezone.utc) if timestamp else None
        url = f"{API}/round/{info['id']}.pgn"
        response = self.session.get(url, timeout=30)
        response.raise_for_status()
        stream = StringIO(response.content.decode("utf-8-sig"))
        events = []
        while (game := chess.pgn.read_game(stream)) is not None:
            h = game.headers
            if game.errors or any(h.get(k, "?").strip() in ("?", "") for k in ("White", "Black")):
                continue
            moves = tuple(move.uci() for move in game.mainline_moves())
            result = RESULTS.get(h["Result"])
            game_url = h.get("GameURL","").rstrip("/")
            game_id = game_url.rsplit("/",1)[-1] if game_url else None
            scheduled = start
            if not start and h.get("UTCDate") and h.get("UTCTime"):
                try:
                    scheduled = datetime.strptime(
                        h["UTCDate"]+" "+h["UTCTime"], "%Y.%m.%d %H:%M:%S"
                    ).replace(tzinfo=timezone.utc)
                except ValueError:
                    pass
            events.append(ChessGameEvent(
                tournament_id=self.tournament_id, section=self.section,
                round_number=round_number, board=number(h.get("Board")),
                white=h["White"].strip(), black=h["Black"].strip(),
                white_rating=number(h.get("WhiteElo")), black_rating=number(h.get("BlackElo")),
                source_game_id=game_id,
                white_fide_id=h.get("WhiteFideId"), black_fide_id=h.get("BlackFideId"),
                scheduled_time=scheduled, moves=moves, eco=opening(h, moves), result=result,
                status="finished" if result else "live" if moves else "scheduled",
                source="lichess_broadcast", source_url=h.get("GameURL") or url,
            ))
        return events

    def close(self):
        self.session.close()
