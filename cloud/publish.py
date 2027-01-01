"""Scheduled Pages build, using public schedules and precomputed forecasts only."""
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import requests

from live import official
from live.schedule import upcoming
from live.tournament import simulate
from workers.adapters import chessmanager
from workers.adapters.lichess_broadcast import LichessBroadcastAdapter

SITE=Path("_site")
TOUR="Jl3qfdOm"


def write(file, value):
    (SITE/file).write_text(json.dumps(value,allow_nan=False,separators=(",",":")),encoding="utf8")


def fetch_event():
    adapter=LichessBroadcastAdapter(TOUR)
    try:
        rounds=adapter.schedule()
        games=[]
        for i,r in enumerate(rounds,1):
            if not (r.get("ongoing") or r.get("finished") or r.get("startedAt")
                    or (r.get("startsAt") or float("inf"))<=time.time()*1000):
                continue
            events=adapter.fetch_events(i)
            if not events:
                raise ValueError(f"Round {i} has no usable boards")
            games.extend(dict(game_id=e.event_id,white=e.white,black=e.black,
                              white_rating=e.white_rating,black_rating=e.black_rating,
                              result=e.result,round_no=i,stage=None,opening=e.eco,probs=None)
                         for e in events if e.status!="cancelled")
        last=max(g["round_no"] for g in games)
        link=adapter.tour.get("info",{}).get("standings","")
        with tempfile.TemporaryDirectory() as tmp:
            db=Path(tmp)/"public-scores.db"
            try:
                chessmanager.sync(db,TOUR,"open",link,last)
            except (requests.RequestException,ValueError):
                print("Official round sheets incomplete")
            info=official.reconcile(db,TOUR,"open",games)
        if not info["byes"] and last>=5:
            raise ValueError("Incomplete official bye coverage")
        return dict(games=games,info=info,title=adapter.tour["name"],
                    format=adapter.tour["info"]["format"],rounds=len(rounds),
                    updated=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    finally:
        adapter.close()


def matrix_for(names,forecasts):
    matrix=np.zeros((len(names),len(names),3))
    for i,w in enumerate(names):
        for j,b in enumerate(names):
            if i!=j:
                white,draw=forecasts[w][b]
                matrix[i,j]=[1-white-draw,draw,white]
    return matrix


def publish():
    SITE.mkdir(exist_ok=True)
    (SITE/"index.html").write_text(Path("live/dashboard.html").read_text(encoding="utf8").replace(
        "const hosted=false","const hosted=true"),encoding="utf8")
    source=json.loads(Path(f"cloud/{TOUR}.json").read_text(encoding="utf8"))
    schedule=upcoming()
    cache=Path("cloud/public.json")
    fallback=json.loads(cache.read_text(encoding="utf8")) if cache.exists() else None
    previous=None
    try:
        response=requests.get("https://haarshadd.github.io/Blunder-Buffer/schedule.json",timeout=10)
        if response.ok:
            previous=response.json()
            if not fallback or previous["event"]["updated"]>fallback["event"]["updated"]:
                fallback=previous
    except (requests.RequestException,ValueError,KeyError):
        pass
    try:
        event=fetch_event()
    except (requests.RequestException,ValueError) as exc:
        if not fallback:
            raise
        print("Using last public standings:",type(exc).__name__)
        event=fallback["event"]
        event["info"]["warnings"].append("Broadcast unavailable. Showing the last saved forecast.")
    if schedule.get("stale") and fallback:
        schedule=fallback["schedule"]
        schedule["stale"]=True
    if not cache.exists():
        cache.write_text(json.dumps(dict(event=event,schedule=schedule),ensure_ascii=False),encoding="utf8")
    event["info"]["warnings"]=list(dict.fromkeys(event["info"]["warnings"]))
    write("schedule.json",dict(event=event,schedule=schedule))
    info=event["info"]
    games=event["games"]
    ratings={}
    for g in games:
        for c in ("white","black"):
            ratings[g[c]]=g[c+"_rating"] or ratings.get(g[c],0)
    for _,name,_ in info["byes"]:
        ratings.setdefault(name,0)
    names=tuple(ratings)
    matrix=matrix_for(names,source["whiteAndDraw"])
    last=max(g["round_no"] for g in games)
    def render(tag, rounds):
        prefix=TOUR+"-open-"+tag
        def save(samples,players):
            (SITE/(prefix+".bin")).write_bytes(samples.tobytes())
        result=simulate(games,names,matrix,10000,rounds,{},info=info,ratings=ratings,export=save)
        result.update(order=names,title=event["title"],format=event["format"],available=event["rounds"],
                      swiss=True,updated=event["updated"],model="T0",asOf=source["asOf"])
        write(prefix+".json",result)
    render("final",event["rounds"])
    if last!=event["rounds"]:
        render("round",last)
    write("feed.json",dict(events=[dict(id=TOUR,section="open",title=event["title"])],
                            schedule=schedule,updated=event["updated"],
                            generated=datetime.now(timezone.utc).isoformat(timespec="seconds")))


if __name__=="__main__":
    publish()
