"""Local T0 inference. Only the rounded public pack is suitable for publication."""
from collections import Counter
from functools import lru_cache
from datetime import datetime, timezone

import numpy as np

from core.registry import active_model
from live import fide, pairings
from live.tournament import score_rows


def model_weight(white_games, black_games):
    """Provisional sample-size policy, not a fitted measure of confidence."""
    low, high = sorted((white_games, black_games))
    if low >= 20:
        return 1.
    if low >= 5:
        return .5
    if high >= 20:
        return .25
    return 0.


def blend(model, prior, weight):
    raw = np.asarray(model, dtype=float)
    if raw.shape != (3,) or not np.isfinite(raw).all() or min(raw) < 0 or not np.isclose(raw.sum(), 1):
        raise ValueError("Invalid trained forecast")
    return (weight * raw + (1-weight) * np.asarray(prior)).tolist()


@lru_cache(maxsize=4)
def field_matrix(db, ids, ratings, day, path):
    """Share the same T0 policy across local simulations and published forecasts."""
    keys = tuple(fid or f"missing-{i}" for i,fid in enumerate(ids))
    rows = fide.history(db, ids, day)
    model, counts = score_rows(rows, keys, ratings, day, path)
    matrix = np.full(model.shape, np.nan)
    methods = {}
    for i,we in enumerate(ratings):
        for j,be in enumerate(ratings):
            if i == j:
                continue
            prior = pairings.elo(we,be)
            weight = model_weight(counts[i],counts[j])
            if not prior:
                methods[i,j] = "Unscored"
                continue
            matrix[i,j] = blend(model[i,j],prior,weight) if weight else prior
            methods[i,j] = "T0" if weight == 1 else "Hybrid" if weight else "Elo"
    last = {}
    for day,w,b,*_ in rows:
        last[w] = last[b] = day
    return matrix,methods,counts,[last.get(k) for k in keys]


def make_pack(db, event, now=None):
    """Score both colors for every possible rated pairing. Keep the audit private."""
    now = now or datetime.now(timezone.utc)
    day = now.date().isoformat()
    roster = {}
    for r in event["rounds"]:
        for g in r["boards"]:
            for side, color in (("white","w"),("black","b")):
                name, fid = g[side], fide.normalize(g.get(color+"f"))
                if name in roster and roster[name][0] and fid and roster[name][0] != fid:
                    raise ValueError("Conflicting FIDE IDs for one broadcast name")
                roster[name] = (fid, g[color])
    if not 2 <= len(roster) <= 250:
        raise ValueError("Unsupported broadcast field size")
    names = list(roster)
    ids, ratings = zip(*roster.values())
    if any(count > 1 for fid,count in Counter(ids).items() if fid):
        raise ValueError("Repeated FIDE ID under different broadcast names")
    version, path = active_model(db, "pregame")
    matrix, methods, counts, last = field_matrix(str(db),ids,ratings,day,str(path))
    forecasts = {}
    for i,w in enumerate(names):
        for j,b in enumerate(names):
            if i == j or methods[i,j] in ("Elo","Unscored"):
                continue
            p, method = matrix[i,j], methods[i,j]
            white = pairings.player_key(w,ids[i],ratings[i])
            black = pairings.player_key(b,ids[j],ratings[j])
            # Store only the public matchup and two rounded probabilities.
            pw = round(p[2], 5)
            pd = min(round(p[1], 5), round(1-pw, 5))
            forecasts.setdefault(white,{})[black] = [pw,pd,method]
    pack = dict(tournament=event["id"],asOf=now.isoformat(timespec="seconds"),forecasts=forecasts)
    audit = dict(version=version,counts=dict(zip(names,counts)),
                 methods=dict(Counter(methods.values())),last=dict(zip(names,last)))
    return pack, audit
