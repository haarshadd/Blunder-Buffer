"""Scheduled Pages build, using public schedules and precomputed forecasts only."""
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import requests

from live import official, pairings
from live.schedule import upcoming
from live.tournament import simulate
from workers.adapters import chessmanager
from workers.adapters.lichess_broadcast import LichessBroadcastAdapter

SITE=Path("_site")
TOUR="Jl3qfdOm"


def write(file, value):
    (SITE/file).write_text(json.dumps(value,allow_nan=False,separators=(",",":")),encoding="utf8")


def request_with_retry(fetch):
    for attempt in range(2):
        try:
            return fetch()
        except requests.RequestException as exc:
            code=exc.response.status_code if exc.response is not None else None
            print("Public feed request failed",code,str(exc)[:200])
            if attempt or (code and code<500 and code!=429):
                raise
            time.sleep(65 if code==429 else 4)


def fetch_event(previous):
    adapter=LichessBroadcastAdapter(TOUR)
    adapter.session.headers["User-Agent"]="BlunderBuffer/1.0 (+https://github.com/haarshadd/Blunder-Buffer)"
    try:
        rounds=request_with_retry(adapter.schedule)
        games=[]
        cached=previous["games"] if previous else []
        fixed=0
        started=max((i for i,r in enumerate(rounds,1) if r.get("ongoing") or r.get("finished")
                     or r.get("startedAt") or (r.get("startsAt") or float("inf"))<=time.time()*1000),default=0)
        for i,r in enumerate(rounds,1):
            if i>started and (i!=started+1 or not r.get("id")):
                continue
            known=[g.copy() for g in cached if g["round_no"]==i]
            if r.get("finished") and known and all(g["result"] for g in known):
                games.extend(known)
                fixed=i
                continue
            try:
                events=request_with_retry(lambda:adapter.fetch_events(i))
                confirmed={g["game_id"]:g["result"] for g in known}
                current=[dict(game_id=e.event_id,white=e.white,black=e.black,
                              white_rating=e.white_rating,black_rating=e.black_rating,
                              result=e.result or confirmed.get(e.event_id),round_no=i,
                              stage=None,opening=e.eco,probs=None)
                         for e in events if e.status!="cancelled"]
                games.extend(current or known)
            except requests.RequestException:
                games.extend(known)
                print("Checking organizer results for round",i)
        last=max(started,max((g["round_no"] for g in games),default=0))
        link=adapter.tour.get("info",{}).get("standings","")
        if not games:
            raise ValueError("No boards")
        if fixed==last:
            info=dict(previous["info"],warnings=[])
        else:
            with tempfile.TemporaryDirectory() as tmp:
                db=Path(tmp)/"public-scores.db"
                try:
                    chessmanager.sync(db,TOUR,"open",link,last,start=fixed+1)
                    info=official.reconcile(db,TOUR,"open",games)
                    if previous:
                        info["byes"].extend(b for b in previous["info"]["byes"] if b[0]<=fixed)
                except (requests.RequestException,ValueError) as exc:
                    print("Official round sheets incomplete",str(exc)[:180])
                    if not previous:
                        raise
                    info=dict(previous["info"],warnings=["Using cached bye awards."])
        if max(g["round_no"] for g in games)<last:
            raise ValueError("Waiting for the next round draw")
        print("Verified schedule",len(rounds),"rounds, through",last,"with",len(games),"boards")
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
        event=fetch_event(fallback["event"] if fallback else None)
    except (requests.RequestException,ValueError) as exc:
        if not fallback:
            raise
        print("Using last public standings:",str(exc)[:200])
        event=fallback["event"]
        event["info"]["warnings"].append("Broadcast unavailable. Showing the last saved forecast.")
    if schedule.get("stale") and fallback:
        schedule=fallback["schedule"]
        schedule["stale"]=True
    if not cache.exists():
        cache.write_text(json.dumps(dict(event=event,schedule=schedule),ensure_ascii=False),encoding="utf8")
    event["info"]["warnings"]=list(dict.fromkeys(event["info"]["warnings"]))
    paired=pairings.collect(schedule,(previous or {}).get("paired",{}),exclude={TOUR},limit=10)
    for key,entry in paired.items():
        file=Path("cloud/forecasts")/(key+".json")
        if file.is_file():
            pack=json.loads(file.read_text(encoding="utf8"))
            pairings.apply_pack(entry,pack)
    print("Checked broadcasts",sum(not e.get("stale") for e in paired.values()),"of",len(paired),"published draws",sum(e["ready"] for e in paired.values()))
    write("schedule.json",dict(event=event,schedule=schedule,paired=paired))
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
    write("feed.json",dict(cached=any("saved forecast" in w for w in info["warnings"]),events=[dict(id=TOUR,section="open",title=event["title"])],
                            schedule=schedule,paired=paired,updated=event["updated"],
                            generated=datetime.now(timezone.utc).isoformat(timespec="seconds")))


if __name__=="__main__":
    publish()
