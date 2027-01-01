"""Public board forecasts. No private model, history or ledger access."""
from collections import Counter
from datetime import datetime, timezone
import re
import time

import numpy as np
import requests

from live.tournament import simulate
from live.fide import normalize

RESULTS = {"1-0": "white", "0-1": "black", "½-½": "draw", "1/2-1/2": "draw"}
RUNS = 2000


def elo(white, black):
    """Black/draw/white heuristic preserving Elo expected score."""
    if not white or not black:
        return None
    score = 1 / (1 + 10 ** ((black - white - 25) / 400))
    draw = 0.30 * 4 * score * (1 - score)
    return [(1 - score) - draw / 2, draw, score - draw / 2]


def rating(player):
    value = str(player.get("rating", ""))
    if value.isascii() and value.isdecimal() and 0 < len(value) <= 4 and 100 <= int(value) <= 4000:
        return int(value)


def boards(games, previous):
    saved = {(b["id"], b["white"], b["black"]): b for b in previous}
    output = []
    for game in games:
        players = game.get("players") or []
        if len(players) != 2 or any(p.get("title") == "BOT" for p in players):
            continue
        white, black = (str(p.get("name") or "").strip() for p in players)
        if any(p.casefold() in ("", "?", "bye", "tbd", "unknown") for p in (white, black)):
            continue
        status = game.get("status", "*")
        if status != "*" and status not in RESULTS:
            continue
        key = game["id"]
        old = saved.get((key, white, black), {})
        w, b = map(rating, players)
        wf, bf = (normalize(player.get("fideId")) for player in players)
        if wf == bf and wf:
            continue
        if any(new and old.get(k) and old[k] != new for k,new in (("wf",wf),("bf",bf))):
            old = {}
        result = RESULTS.get(status) or old.get("result")
        # Never generate a new forecast for an already decided board.
        p = old.get("p") if result else elo(w, b)
        locked = (old.get("method") in ("T0","Hybrid") and old.get("p")
                  and (wf,bf,w,b) == (old.get("wf"),old.get("bf"),old["w"],old["b"]))
        if result and p:
            w, b = old["w"], old["b"]
        if locked:
            p = old["p"]
        method = old.get("method","Elo") if result or locked else "Elo"
        output.append(dict(id=key, white=white, black=black, w=w, b=b, p=p, result=result,
                           wf=wf, bf=bf, method=method if p else None))
    return output


def player_key(name, fid, rating):
    # Missing IDs may key a public opponent, never a historical match.
    return (normalize(fid) or "name:"+name) + "@" + str(rating)


def lookup(pack, w, b):
    entry = pack.get("forecasts",{}).get(w,{}).get(b)
    if not entry:
        return None
    pw,pd,method = entry
    if method not in ("Hybrid","T0") or not (0 <= pw <= 1 and 0 <= pd <= 1 and pw+pd <= 1+1e-10):
        raise ValueError("Invalid public forecast")
    return [max(0.,1-pw-pd),pd,pw],method


def apply_pack(event, pack):
    """Apply only to open boards and future simulations. Leave actual results intact."""
    if not pack or pack.get("tournament") != event["id"] or not event.get("ready"):
        return
    as_of = datetime.fromisoformat(pack["asOf"]).timestamp()*1000
    current = event["rounds"][-1]
    start = event.get("start")
    if not start or as_of <= start:
        for g in current["boards"]:
            if g["result"] or not g["w"] or not g["b"]:
                continue
            item = lookup(pack,player_key(g["white"],g.get("wf"),g["w"]),
                          player_key(g["black"],g.get("bf"),g["b"]))
            if item:
                g["p"],g["method"] = item
    event["asOf"] = pack["asOf"]
    try:
        event["projection"] = project(event["format"],event["rounds"],pack)
    except ValueError:
        event["projection"] = None


def round_robin(ratings, games, matchup):
    """One game per pair. Unpublished colors are equally likely. Split tied firsts."""
    rng = np.random.default_rng(42)
    points = {name: np.zeros(RUNS) for name in ratings}
    pairs = {frozenset((g["white"], g["black"])): g for g in games}
    if len(pairs) != len(games):
        return
    names = list(ratings)
    for i, a in enumerate(names):
        for b in names[:i]:
            g = pairs.get(frozenset((a, b)))
            if g:
                w, k = g["white"], g["black"]
                p = g["p"]
            else:
                w, k = a, b
                p = (np.array(matchup(a,b)) + matchup(b,a)[::-1]) / 2
            if g and g["result"]:
                value = {"white": 1, "draw": .5, "black": 0}[g["result"]]
            else:
                value = rng.choice([0, .5, 1], RUNS, p=p)
            points[w] += value
            points[k] += 1 - value
    scores = np.stack(list(points.values()))
    leaders = scores == scores.max(axis=0)
    win = (leaders / leaders.sum(axis=0)).mean(axis=1)
    return [dict(name=name, mean=float(points[name].mean()), win=float(win[i]))
            for i, name in enumerate(names)]


def project(fmt, rounds, pack=None):
    """Only project supported individual formats with consecutive, fully rated draws."""
    rr = re.fullmatch(r"(\d+)[ -]player round[- ]robin", fmt, re.I)
    swiss = re.fullmatch(r"(\d+)[ -]rounds? swiss", fmt, re.I)
    if not (rr or swiss):
        return
    games, ratings, identities = [], {}, {}
    for number, r in enumerate(rounds, 1):
        if r["number"] != number or not r["boards"] or r.get("partial"):
            return
        field = []
        for g in r["boards"]:
            if not g["w"] or not g["b"]:
                return
            field.extend((g["white"], g["black"]))
            ratings.update({g["white"]: g["w"], g["black"]: g["b"]})
            for side,color in (("white","w"),("black","b")):
                fid = g.get(color+"f")
                if fid and identities.get(g[side]) not in (None, fid):
                    return
                identities[g[side]] = fid
            games.append(dict(g, round_no=number, game_id=g["id"], probs=g["p"],
                              stage=g.get("method","Elo"), opening=None))
        if len(set(field)) != len(field) or set(field) != set(ratings) or len(field) != 2*len(rounds[0]["boards"]):
            return
    valid_ids = [fid for fid in identities.values() if fid]
    if len(set(valid_ids)) != len(valid_ids):
        return
    keys = {name:player_key(name,identities[name],rating) for name,rating in ratings.items()}
    methods = set()
    def matchup(a,b):
        item = lookup(pack,keys[a],keys[b]) if pack else None
        if a != b:
            methods.add(item[1] if item else "Elo")
        return item[0] if item else elo(ratings[a],ratings[b])

    n = len(ratings)
    if rr and 2 <= n <= 40 and n == int(rr[1]):
        players = round_robin(ratings, games, matchup)
        method = "Single round-robin · Unknown colors averaged · Ties for first split equally"
    elif swiss and len(rounds) <= int(swiss[1]) <= min(12, n-1) and n <= 140:
        matrix = np.array([[matchup(a, b) for b in ratings] for a in ratings])
        result = simulate(games, tuple(ratings), matrix, RUNS, int(swiss[1]), {}, ratings=ratings)
        players = [dict(name=p["name"], mean=p["mean"], win=p["win"]) for p in result["players"]]
        method = "Estimated Swiss draws · Broadcast field only · Tie-breaks BHC1, BH, SB"
    else:
        return
    if players:
        coverage = Counter()
        for a in keys.values():
            for b in keys.values():
                if a != b:
                    entry = lookup(pack,a,b) if pack else None
                    coverage[entry[1] if entry else "Elo"] += 1
        return dict(method=method, sources=sorted(methods), coverage=dict(coverage),
                    runs=RUNS, rounds=n-1 if rr else int(swiss[1]),
                    players=sorted(players, key=lambda p: (-p["win"], -p["mean"])))


def candidates(payload):
    found = {}
    for item in payload.get("active", []) + payload.get("upcoming", []):
        tour, r = item.get("tour") or {}, item.get("round") or {}
        if not all(re.fullmatch("[A-Za-z0-9]{8}", x.get("id", "")) for x in (tour, r)):
            continue
        fmt = (tour.get("info") or {}).get("format") or ""
        if "engine" in fmt.lower() or r.get("finished"):
            continue
        found.setdefault(tour["id"], dict(id=tour["id"], title=tour["name"], format=fmt,
                        rid=r["id"], name=r.get("name", ""), start=r.get("startsAt")))
    return list(found.values())


class BroadcastSession(requests.Session):
    """Pace public round checks and honor Lichess cooldowns across the whole batch."""
    def __init__(self):
        super().__init__()
        self.retries = 1
        self.deadline = time.monotonic() + 380
        self.headers["User-Agent"] = "BlunderBuffer/1.0 (+https://github.com/haarshadd/Blunder-Buffer)"

    def get(self, url, **kwargs):
        delay = 8
        while time.monotonic() + delay < self.deadline:
            time.sleep(delay)
            response = super().get(url, **kwargs)
            if response.status_code != 429:
                return response
            retry = response.headers.get("Retry-After", "")
            delay = max(65, int(retry) if retry.isdecimal() else 0)
            if not self.retries or time.monotonic() + delay >= self.deadline:
                return response
            print("Pausing Lichess requests for", delay, "seconds")
            self.retries -= 1
        raise requests.Timeout("Broadcast batch deadline reached")


def fetch(session, key, rid):
    response = session.get("https://lichess.org/api/broadcast/-/-/" + rid, timeout=8)
    response.raise_for_status()
    doc = response.json()
    if doc["tour"]["id"] != key or doc["round"]["id"] != rid:
        raise ValueError("Wrong broadcast round")
    return doc["games"]


def snapshot(session, event, old):
    key = event["id"]
    rounds = []
    for prior in old.get("rounds", [])[-30:]:
        if prior["rid"] == event["rid"]:
            continue
        if any(not b["result"] for b in prior["boards"]):
            rows = fetch(session, key, prior["rid"])
            updated = boards(rows, prior["boards"])
            if not updated:
                raise ValueError("Missing prior round")
            prior = dict(prior, boards=updated, partial=len(updated) != len(rows))
        rounds.append(prior)
    rows = fetch(session, key, event["rid"])
    previous = next((r["boards"] for r in old.get("rounds", []) if r["rid"] == event["rid"]), [])
    current = boards(rows, previous)
    if current:
        num = re.fullmatch(r"Round\s+(\d+)", event["name"], re.I)
        rounds.append(dict(rid=event["rid"], name=event["name"], number=int(num[1]) if num else None,
                           boards=current, partial=len(current) != len(rows)))
    result = dict(event, rounds=rounds, ready=bool(current),
                  updated=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    if rounds and current:
        try:
            result["projection"] = project(event["format"], rounds)
        except ValueError:
            # An unsupported Swiss draw must never suppress individual board forecasts.
            result["projection"] = None
    return result


def queue(events, previous, now):
    """Reserve every third check for the oldest attempt, even under rate limits."""
    def age(event):
        last = previous.get(event["id"], {})
        return (last.get("attempted") or last.get("updated") or "", event.get("start") or 0)

    def priority(event):
        start = event.get("start") or 0
        ready = previous.get(event["id"], {}).get("ready")
        return (0 if ready or start <= now else 1 if start <= now + 86400000 else 2, age(event))

    remaining = list(events)
    for i in range(len(remaining)):
        event = min(remaining, key=age if i % 3 == 1 else priority)
        remaining.remove(event)
        yield event


def collect(schedule, previous, exclude=(), limit=None):
    events = [e for e in schedule.get("broadcasts", []) if e["id"] not in exclude]
    result = {}
    with BroadcastSession() as session:
        for i, event in enumerate(queue(events, previous, time.time()*1000)):
            key = event["id"]
            old = previous.get(key, {})
            cached = dict(old, **event)
            cached.setdefault("rounds", [])
            cached["ready"] = bool(old.get("ready") and old["rid"] == event["rid"])
            if not cached["ready"]:
                cached.pop("projection", None)
            if schedule.get("stale") or time.monotonic() >= session.deadline or (limit and i >= limit):
                result[key] = dict(cached, deferred=True, stale=True)
                continue
            try:
                result[key] = snapshot(session, event, old)
            except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                print("Broadcast unavailable", key, str(exc)[:120])
                if getattr(getattr(exc, "response", None), "status_code", None) == 429:
                    session.deadline = 0
                result[key] = dict(cached, stale=True, deferred=False,
                                   attempted=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    return result
