"""Monte Carlo tournament forecasts. Scenario results never enter the ledger."""
import json
import pickle
import sqlite3
from collections import defaultdict
from contextlib import closing
from functools import lru_cache

import numpy as np

from live import features_live as features
from live import swiss, official


def tournaments(db):
    with closing(sqlite3.connect(db)) as con:
        if not con.execute("SELECT 1 FROM sqlite_master WHERE name='tournament_games'").fetchone():
            return []
        return [dict(id=t, section=s, title=name) for t,s,name in con.execute("""
            SELECT tournament,section,title FROM tournament_games
            GROUP BY tournament,section ORDER BY max(updated) DESC
        """)]


def load_games(db, tournament, section):
    with closing(sqlite3.connect(db)) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute("""
            SELECT g.*, coalesce(o.stage,json_extract(p.inputs,'$.method'),p.stage) AS stage,
                   coalesce(l1.predicted_probs,l0.predicted_probs) AS probs,
                   coalesce(json_extract(o.inputs,'$.eco'),g.eco) AS opening
            FROM tournament_games g
            LEFT JOIN live_samples o ON o.game_id=g.game_id AND o.stage='T1'
            LEFT JOIN live_samples p ON p.game_id=g.game_id AND p.stage='T0'
            LEFT JOIN predictions_ledger l1 ON l1.event_id=o.event_id AND l1.model_version_id=o.model_version_id
            LEFT JOIN predictions_ledger l0 ON l0.event_id=p.event_id AND l0.model_version_id=p.model_version_id
            WHERE tournament=? AND section=? ORDER BY round_no, g.game_id
        """,(tournament,section)).fetchall()
    games = [dict(r) for r in rows]
    if not games:
        raise ValueError("No published pairings found")
    for g in games:
        if g["probs"]:
            g["probs"] = json.loads(g["probs"])
    return games


@lru_cache(maxsize=4)
def matchup_matrix(db, names, ratings, day, model_path):
    """Batch-score every color assignment once, freezing form at the forecast date."""
    rows = features.history(db,None,None,day,roster=names)
    return score_rows(rows,names,ratings,day,model_path)[0]


def score_rows(rows,names,ratings,day,model_path):
    """Batch inference for either legacy name keys or strictly matched FIDE keys."""
    import torch
    from live.pregame import WideAndDeepContext
    counts = []
    by_surname = defaultdict(list)
    for row in rows:
        for surname in {p.split(",")[0].strip().casefold() for p in row[1:3]}:
            by_surname[surname].append(row)
    stats, h2h = [], defaultdict(lambda:[0,0,0])
    for name, rating in zip(names,ratings):
        history = by_surname[name.split(",")[0].strip().casefold()]
        games = features.player_history(history,name)
        counts.append(len(games))
        elo = rating or next((g[2] for g in reversed(games) if g[2]),0)
        stats.append((elo,features.context(games,day),
                      features.momentum(games,"white",elo),features.momentum(games,"black",elo)))
    roster = defaultdict(list)
    for i,name in enumerate(names):
        roster[name.split(",")[0].strip().casefold()].append(i)
    def ids(name):
        return [i for i in roster[name.split(",")[0].strip().casefold()]
                if features._matches(names[i],name)]
    for _,w,b,_,_,y in rows:
        for i in ids(w):
            for j in ids(b):
                h2h[i,j][{1:0,-1:1,0:2}[y]] += 1
                h2h[j,i][{-1:0,1:1,0:2}[y]] += 1
    with open(model_path,"rb") as f:
        meta = pickle.load(f)
    wide, baseline, form = [], [], []
    for i,(we,w,wm,_) in enumerate(stats):
        for j,(be,b,_,bm) in enumerate(stats):
            diff = we-be if we and be else 0
            has = int(bool(we and be))
            ctx = dict(elo_diff=diff,has_elo=has,rest_diff=w[0]-b[0],fatigue_diff=w[1]-b[1],
                       tilt_diff=w[2]-b[2],black_draw_rate_10=b[3])
            wide.append([ctx[k] for k in meta["wide_cols"]])
            baseline.append([we,be,diff,has,*h2h[i,j]])
            form.append(wm-bm)
    with open(features.BASE_MODEL,"rb") as f:
        base = pickle.load(f)
    with open(features.MOM_MODEL,"rb") as f:
        mom = pickle.load(f)
    deep = np.hstack([base["model"].predict_proba(base["scaler"].transform(baseline)),
                      mom["model"].predict_proba(np.asarray(form))])
    net = WideAndDeepContext(deep.shape[1],len(meta["wide_cols"]))
    net.load_state_dict(meta["model_state_dict"])
    net.eval()
    with torch.no_grad():
        x = torch.FloatTensor(meta["wide_scaler"].transform(wide))
        p = torch.softmax(net(x,torch.FloatTensor(deep)),1).numpy()
    return p.reshape(len(names),len(names),3), counts


def simulate(games,names,probs,runs,rounds,locks,seed=42,info=None,ratings=None,export=None):
    """Play known boards first and never sample an already confirmed result."""
    rng = np.random.default_rng(seed)
    info = info or dict(byes=[],rules=[],points={},completed=0,warnings=[])
    ratings = ratings or {}
    n = len(names)
    index = {name:i for i,name in enumerate(names)}
    last = max(g["round_no"] for g in games)
    if not last <= rounds <= 30 or not 1 <= runs <= 10000 or n>250:
        raise ValueError("Unsupported field, round or simulation count")
    if runs*n*n>160_000_000 or runs*n*rounds>15000000:
        raise ValueError("Use fewer simulations for this field size")
    pending = {g["game_id"] for g in games if not g["result"]}
    if not set(locks)<=pending or not set(locks.values())<={"white","draw","black"}:
        raise ValueError("A locked result is stale or invalid. Reset the scenario.")
    points = np.zeros((runs,n))
    black_wins = np.zeros_like(points)
    progressive = np.zeros_like(points)
    colors = np.zeros((runs,n),dtype=np.int16)
    last_color = np.zeros_like(colors)
    streak = np.zeros_like(colors)
    met = np.zeros((runs,n,n),dtype=bool)
    had_bye = np.zeros((runs,n),bool)
    opponents = np.full((rounds,runs,n),-1,dtype=np.int16)
    results = np.zeros_like(opponents,dtype=np.float32)
    voluntary = np.zeros((rounds,n),bool)
    actual = np.zeros(n)
    count = np.zeros(n,dtype=int)
    boards = []
    outcomes = []
    row = np.arange(runs)
    def sample(p,u):
        return ((u>=p[...,0]).astype(float)+(u>=p[...,0]+p[...,1]).astype(float))/2

    def play(r,w,b,value,forfeit=False):
        rr = row[:,None] if np.ndim(w) else row
        results[r,rr,w]=value
        results[r,rr,b]=1-value
        if forfeit:
            had_bye[rr,w] |= value==1
            had_bye[rr,b] |= value==0
            return
        opponents[r,rr,w]=b
        opponents[r,rr,b]=w
        met[rr,w,b]=met[rr,b,w]=True
        black_wins[rr,b]+=value==0
        for side,sign in ((w,1),(b,-1)):
            colors[rr,side]+=sign
            streak[rr,side]=np.where(last_color[rr,side]==sign,streak[rr,side]+1,1)
            last_color[rr,side]=sign

    active=set()
    for r in range(last):
        present=set()
        for g in games:
            if g["round_no"]!=r+1:
                continue
            w,b=index[g["white"]],index[g["black"]]
            present.update([w,b])
            key=g["game_id"]
            result=g["result"] or locks.get(key)
            u=rng.random(runs)
            p=np.asarray(g["probs"] if g["probs"] else probs[w,b],dtype=float)
            if g["result"] and not np.isfinite(p).all():
                p = np.zeros(3)
                p[{"black":0,"draw":1,"white":2}[g["result"]]] = 1.
            if p.shape!=(3,) or not np.isfinite(p).all() or min(p)<0 or abs(sum(p)-1)>1e-4:
                raise ValueError("Invalid model probabilities")
            value={"white":1,"draw":.5,"black":0}[result] if result else sample(p,u)
            if export is not None and not g["result"]:
                outcomes.append(np.asarray(value*2,dtype=np.uint8))
            if g["result"]:
                actual[w]+=value
                actual[b]+=1-value
            play(r,w,b,value,g.get("forfeit",False))
            count[[w,b]]+=1
            if not g["result"] or r+1==last:
                boards.append(dict(id=key,white=names[w],black=names[b],result=g["result"],
                                   eco=g["opening"],stage=g["stage"] or ("Final" if g["result"] else "T0 estimate"),
                                   p=p.tolist() if g["probs"] or not g["result"] else None))
        for number,name,award in info["byes"]:
            if number!=r+1:
                continue
            i=index[name]
            present.add(i)
            actual[i]+=award
            results[r,:,i]=award
            voluntary[r,i]=award<1
            had_bye[:,i] |= award==1
        points+=results[r]
        if info["completed"]==r+1:
            for name,total in info["points"].items():
                if name in index and total!=actual[index[name]]:
                    info["warnings"].append(f"Score mismatch for {name} after round {r+1}")
        progressive+=points
        active=present
    seed_order=np.array(sorted(active,key=lambda i:(-ratings.get(names[i],0),names[i])))
    for r in range(last,rounds):
        w,b,bye=swiss.pair(points,active,seed_order,met,colors,last_color,streak,had_bye)
        if bye is not None:
            results[r,row,bye]=1
            had_bye[row,bye]=True
        if not np.isfinite(probs[w,b]).all():
            raise ValueError("Missing ratings for a projected pairing")
        play(r,w,b,sample(probs[w,b],rng.random(w.shape)))
        points+=results[r]
        progressive+=points
    rules=info["rules"] or list(swiss.RULES[:3])
    ranks=swiss.rank(points,opponents,results,black_wins,progressive,rules,rng,voluntary)
    if export is not None:
        # Per-trial samples let a static client condition estimates on selected results.
        export(np.column_stack([ranks,points*2,*outcomes]).astype("uint8"),names)
    players = [dict(name=name,points=float(actual[i]),games=int(count[i]),active=i in active,
                    mean=float(points[:,i].mean()),win=float(np.mean(ranks[:,i]==1)),
                    podium=float(np.mean(ranks[:,i]<=3)),top10=float(np.mean(ranks[:,i]<=10)),
                    rank=float(ranks[:,i].mean())) for i,name in enumerate(names)]
    players.sort(key=lambda p:(-p["win"],-p["mean"],p["name"]))
    return dict(players=players,boards=boards,round=last,rounds=rounds,runs=runs,
                byes=info["byes"],rules=rules,official=info.get("source"),
                verified=info["completed"],warnings=info["warnings"],extra=info.get("extra",0),
                complete=len(games)-len(pending),pending=len(pending),active=len(active))


def forecast(db,tournament,section,runs=2000,locks=None,rounds=None,export=None):
    from core.registry import active_model
    games = load_games(db,tournament,section)
    info = official.reconcile(db,tournament,section,games)
    ratings = {}
    for g in games:
        for c in ("white","black"):
            ratings[g[c]] = g[c+"_rating"] or ratings.get(g[c],0)
    for _,name,_ in info["byes"]:
        ratings.setdefault(name,0)
    names = tuple(ratings)
    if len(names)>250:
        raise ValueError("Up to 250 players supported")
    version,path = active_model(db,"pregame")
    updated = max(g["updated"] for g in games)
    from live.fide import normalize
    ids = {}
    for g in games:
        for color in ("white","black"):
            fid = normalize(g.get(color+"_fide_id"))
            if fid and ids.setdefault(g[color],fid) != fid:
                raise ValueError("Conflicting FIDE IDs for a player")
    if ids:
        from live.hybrid import field_matrix
        if len(set(ids.values())) != len(ids):
            raise ValueError("Duplicate FIDE identity in standings")
        keys = tuple(ids.get(n) for n in names)
        matrix, methods, _, _ = field_matrix(str(db),keys,tuple(ratings.values()),updated[:10],str(path))
        for g in games:
            if not g["result"] and not g["probs"]:
                g["stage"] = methods[names.index(g["white"]),names.index(g["black"])]
        version += " with FIDE history and Elo fallback"
    else:
        matrix = matchup_matrix(str(db),names,tuple(ratings.values()),updated[:10],str(path))
    swiss = "swiss" in (games[-1]["format"] or "").lower()
    last = games[-1]["round_no"]
    horizon = rounds or (games[-1]["rounds"] if swiss else last)
    data = simulate(games,names,matrix,runs,horizon,locks or {},info=info,ratings=ratings,export=export)
    data.update(updated=updated,title=games[-1]["title"],format=games[-1]["format"],
                model=version,available=games[-1]["rounds"],swiss=swiss)
    return data
