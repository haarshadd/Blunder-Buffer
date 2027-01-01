"""Live Baseline + Momentum feature adapter.

This is intentionally conservative: if player history is unavailable, it uses
neutral values instead of fabricating a rating/form signal.
"""
from __future__ import annotations
from datetime import date
from contextlib import closing
from itertools import takewhile
import os, sqlite3
import numpy as np
import pickle

ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DB_PATH=os.path.join(ROOT,'data','omni_pundit.db')
BASE_MODEL=os.path.join(ROOT,'saved_models','baseline_expert.pkl')
MOM_MODEL=os.path.join(ROOT,'saved_models','momentum_expert_xgb.pkl')

def _key(name):
    return name.replace(" ", "").casefold()


def _matches(player, name):
    surname, _, given = _key(player).partition(",")
    other, _, initials = _key(name).partition(",")
    return surname == other and (not given or not initials or
                                 given.startswith(initials) or initials.startswith(given))


def history(db_path, white, black, cutoff, *, roster=None):
    """Only use completed games from earlier days. Dates lack round ordering."""
    with closing(sqlite3.connect(db_path)) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        rows = []
        if "baseline_features" in tables:
            import json
            surnames = list({p.split(",")[0].strip().lower() for p in (roster or [white,black])})
            rows = conn.execute("""
                WITH names AS (SELECT value FROM json_each(?))
                SELECT date,white,black,white_elo,black_elo,target_result
                FROM baseline_features WHERE date < ? AND target_result IS NOT NULL AND (
                  lower(trim(substr(white,1,instr(white||',',',')-1))) IN names OR
                  lower(trim(substr(black,1,instr(black||',',',')-1))) IN names)
                ORDER BY date,game_id
            """, (json.dumps(surnames),cutoff)).fetchall()
        if "live_samples" in tables:
            rows.extend(conn.execute("""
                SELECT game_date,json_extract(inputs,'$.white'),json_extract(inputs,'$.black'),
                       json_extract(inputs,'$.features.white_elo'),json_extract(inputs,'$.features.black_elo'),
                       CASE actual_outcome WHEN 'white' THEN 1 WHEN 'black' THEN -1 ELSE 0 END
                FROM live_samples JOIN predictions_ledger USING(event_id,model_version_id)
                WHERE stage='T0' AND resolved_at IS NOT NULL AND game_date < ?
            """, (cutoff,)))
    return sorted(rows, key=lambda row: row[0])


def player_history(rows, player):
    games = []
    for day,w,b,we,be,y in rows:
        if _matches(player,w):
            games.append((day, 'white', we, be, y))
        elif _matches(player,b):
            games.append((day, 'black', be, we, -y))
    return games


def context(games, cutoff):
    ages = [(date.fromisoformat(cutoff)-date.fromisoformat(g[0][:10])).days for g in games]
    rest = min(90, ages[-1]) if ages else 30
    fatigue = sum(age < 7 for age in ages)
    tilt = sum(1 for _ in takewhile(lambda g:g[4] == -1, reversed(games)))
    draws = [g[4] == 0 for g in games[-10:] if g[1] == "black"]
    return rest, fatigue, tilt, sum(draws)/len(draws) if draws else 0.


def build_pregame_features(white, black, as_of_date, db_path=DB_PATH, *,
                           white_rating=None, black_rating=None, scheduled_time=None):
    cutoff = (scheduled_time.date().isoformat() if scheduled_time else str(as_of_date)[:10])
    rows = history(db_path, white, black, cutoff)
    return pair_features(white,black,cutoff,white_rating,black_rating,rows)


def pair_features(white,black,cutoff,white_rating,black_rating,rows):
    wg, bg = player_history(rows,white), player_history(rows,black)
    def rating(value, games):
        return value or next((g[2] for g in reversed(games) if g[2]), 0)
    we, be = rating(white_rating,wg), rating(black_rating,bg)
    wr,wf,wt,_ = context(wg,cutoff)
    br,bf,bt,draw = context(bg,cutoff)
    h2h = []
    for _,w,b,_,_,y in rows:
        if _matches(white,w) and _matches(black,b):
            h2h.append(y)
        elif _matches(white,b) and _matches(black,w):
            h2h.append(-y)
    return dict(white_elo=we, black_elo=be, has_elo=int(bool(we and be)),
                elo_diff=we-be if we and be else 0,
                white_historical_wins=h2h.count(1), black_historical_wins=h2h.count(-1),
                historical_draws=h2h.count(0), rest_diff=wr-br, fatigue_diff=wf-bf,
                tilt_diff=wt-bt, black_draw_rate_10=draw)


def baseline_probs(white,black,date,db_path=DB_PATH,features=None):
    f = features or build_pregame_features(white,black,date,db_path)
    cols = ["white_elo","black_elo","elo_diff","has_elo","white_historical_wins",
            "black_historical_wins","historical_draws"]
    with open(BASE_MODEL,"rb") as handle:
        art = pickle.load(handle)
    X = np.array([[f[k] for k in cols]],dtype=float)
    p = art["model"].predict_proba(art["scaler"].transform(X))[0]
    return dict(zip(["black","draw","white"],map(float,p)))


def momentum(games,color,rating):
    rated = [g for g in games if g[2] and g[3]]
    def residual(g):
        return (1+g[4])/2 - 1/(1+10**((g[3]-g[2])/400))
    recent = [residual(g) for g in rated[-10:]]
    same = [residual(g) for g in rated if g[1]==color][-5:]
    return np.array([np.mean(recent) if recent else 0,
                     rating-rated[-10][2] if rating and len(rated)>=10 else 0,
                     np.std(recent,ddof=1) if len(recent)>1 else 0,
                     np.mean(same) if same else 0])


def baseline_and_momentum(white,black,date,db_path=DB_PATH,features=None,*,rows=None):
    f = features or build_pregame_features(white,black,date,db_path)
    base = baseline_probs(white,black,date,db_path,f)
    if rows is None:
        rows = history(db_path,white,black,date)
    w = momentum(player_history(rows,white),"white",f["white_elo"])
    b = momentum(player_history(rows,black),"black",f["black_elo"])
    with open(MOM_MODEL,"rb") as handle:
        art = pickle.load(handle)
    p = art["model"].predict_proba(np.array([w-b]))[0]
    return base,dict(zip(["black","draw","white"],map(float,p))),{}
