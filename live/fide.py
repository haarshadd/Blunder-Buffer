"""Local-only FIDE identity lookup. Never infer a FIDE ID from an initial."""
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import json
import re
import sqlite3

_TAG = re.compile(r'^\[(White|Black)FideId\s+"([^"]*)"\s*\]\s*$', re.I | re.M)


def normalize(value):
    text = str(value or "").strip()
    if re.fullmatch(r"[0-9]{1,10}", text) and int(text):
        return str(int(text))


def pgn_ids(pgn):
    header = re.split(r"\r?\n\s*\r?\n", pgn or "", maxsplit=1)[0]
    ids = {"white": set(), "black": set()}
    for color, raw in _TAG.findall(header):
        ids[color.lower()].add(normalize(raw))
    w, b = (next(iter(v)) if len(v) == 1 else None for v in ids.values())
    return (w, b) if w != b else (None, None)


@lru_cache(maxsize=1)
def _index(db, revision):
    """Build once per historical import, without changing the source database."""
    index = defaultdict(list)
    with closing(sqlite3.connect(db)) as conn:
        rows = conn.execute("""
            SELECT f.game_id,f.date,f.white_elo,f.black_elo,f.target_result,c.opening,
                   substr(c.pgn,1,4096)
            FROM baseline_features f JOIN chess_games c ON c.id=f.game_id
            WHERE f.target_result IN (-1,0,1) AND f.date IS NOT NULL
        """)
        for key, day, we, be, y, eco, pgn in rows:
            w, b = pgn_ids(pgn)
            row = (key,day,w,b,we,be,y,eco)
            for player in (w,b):
                if player:
                    index[player].append(row)
    return index


def history(db, ids, cutoff, eco=None):
    """Return each game once, with exact numeric identity keys in place of names."""
    wanted = {normalize(i) for i in ids} - {None}
    if not wanted:
        return []
    records = {}
    with closing(sqlite3.connect(db)) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if {"chess_games","baseline_features"} <= tables:
            revision = tuple(conn.execute("SELECT max(rowid) FROM "+table).fetchone()
                             for table in ("chess_games","baseline_features"))
            index = _index(str(Path(db).resolve()), revision)
            for player in wanted:
                for key,day,w,b,we,be,y,opening in index.get(player, ()):
                    if day < cutoff and (not eco or eco == opening):
                        records[key] = (day,w or "?",b or "?",we,be,y)
        if {"live_samples","predictions_ledger"} <= tables:
            live = conn.execute("""
                SELECT game_id,game_date,inputs,actual_outcome
                FROM live_samples JOIN predictions_ledger USING(event_id,model_version_id)
                WHERE stage=? AND resolved_at IS NOT NULL AND game_date < ?
            """, ("T1" if eco else "T0",cutoff))
            for key,day,raw,outcome in live:
                sample = json.loads(raw)
                w,b = (normalize(sample.get(side+"_fide_id")) for side in ("white","black"))
                if w == b or not wanted.intersection((w,b)) or (eco and sample.get("eco") != eco):
                    continue
                f = sample["features"]
                y = {"white":1,"black":-1,"draw":0}[outcome]
                records[key] = (day,w or "?",b or "?",f["white_elo"],f["black_elo"],y)
    return [records[k] for k in sorted(records,key=lambda k:(records[k][0],str(k)))]
