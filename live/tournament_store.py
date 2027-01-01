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
        columns = {r[1] for r in con.execute("PRAGMA table_info(tournament_games)")}
        for field in ("white_fide_id","black_fide_id"):
            if field not in columns:
                con.execute("ALTER TABLE tournament_games ADD COLUMN "+field+" TEXT")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        con.executemany("""INSERT INTO tournament_games(
            game_id,tournament,section,title,format,rounds,round_no,white,black,
            white_rating,black_rating,result,eco,updated,url,white_fide_id,black_fide_id)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(game_id) DO UPDATE SET
            result=coalesce(excluded.result,tournament_games.result),
            eco=coalesce(excluded.eco,tournament_games.eco),
            white_rating=coalesce(excluded.white_rating,tournament_games.white_rating),
            black_rating=coalesce(excluded.black_rating,tournament_games.black_rating),
            white_fide_id=coalesce(excluded.white_fide_id,tournament_games.white_fide_id),
            black_fide_id=coalesce(excluded.black_fide_id,tournament_games.black_fide_id),
            rounds=excluded.rounds, updated=excluded.updated""", [
            (e.event_id,e.tournament_id,e.section,tour.get("name",e.tournament_id),
             tour.get("info",{}).get("format",""),round_count,e.round_number,
             e.white,e.black,e.white_rating,e.black_rating,e.result,e.eco,now,e.source_url,
             e.white_fide_id,e.black_fide_id)
            for e in events if e.status!="cancelled"
        ])
