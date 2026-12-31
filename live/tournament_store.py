"""Persist public pairings separately from forecasts (including already finished games)."""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone


def record_round(db, events, tour, round_count):
    if not events:
        return
    with closing(sqlite3.connect(db, timeout=30)) as con, con:
        con.execute("""CREATE TABLE IF NOT EXISTS tournament_games(
            game_id TEXT PRIMARY KEY, tournament TEXT, section TEXT, title TEXT,
            format TEXT, rounds INTEGER, round_no INTEGER, white TEXT, black TEXT,
            white_rating INTEGER, black_rating INTEGER, result TEXT, eco TEXT,
            updated TEXT, url TEXT)""")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        con.executemany("""INSERT INTO tournament_games VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(game_id) DO UPDATE SET
            result=coalesce(excluded.result,tournament_games.result),
            eco=coalesce(excluded.eco,tournament_games.eco),
            white_rating=coalesce(excluded.white_rating,tournament_games.white_rating),
            black_rating=coalesce(excluded.black_rating,tournament_games.black_rating),
            rounds=excluded.rounds, updated=excluded.updated""", [
            (e.event_id,e.tournament_id,e.section,tour.get("name",e.tournament_id),
             tour.get("info",{}).get("format",""),round_count,e.round_number,
             e.white,e.black,e.white_rating,e.black_rating,e.result,e.eco,now,e.source_url)
            for e in events if e.status!="cancelled"
        ])
