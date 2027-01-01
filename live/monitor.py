"""Own the Lichess worker for the lifetime of the local dashboard process."""
import json
import logging
import sqlite3
import threading
import time
from contextlib import closing
from datetime import datetime,timezone

import requests

from workers.adapters import chessmanager


def due_rounds(rounds, imported, previous, now):
    """Follow published rounds, including the transition from ongoing to finished."""
    due=[]
    for i,r in enumerate(rounds,1):
        started = r.get("ongoing") or r.get("finished") or r.get("startedAt")
        if not started and (r.get("startsAt") or float("inf"))>now*1000:
            continue
        if i not in imported or not r.get("finished") or i in previous:
            due.append(i)
    return due


class Monitor(threading.Thread):
    def __init__(self,db,tournament,section="open",interval=60):
        super().__init__(daemon=True)
        self.db,self.tournament,self.section=db,tournament,section
        self.interval=max(interval,60)
        self.shutdown=threading.Event()
        self.state={"message":"Connecting","last":None,"seconds":self.interval}
        self.imported=set()
        self.previous=set()
        self.synced=0
        self.through=0

    def poll(self,worker):
        adapter=worker.adapter
        rounds=adapter.schedule()
        now=time.time()
        due=due_rounds(rounds,self.imported,self.previous,now)
        last=max(due,default=self.through)
        warning=""
        link=(adapter.tour.get("info") or {}).get("standings","")
        if last and "chessmanager.com" in link and (now-self.synced>=300 or last>self.through):
            try:
                chessmanager.sync(self.db,self.tournament,self.section,link,last)
                with closing(sqlite3.connect(self.db)) as con:
                    sheets=con.execute("""SELECT number,payload FROM tournament_official
                        WHERE tournament=? AND section=? AND number>0""",
                        (self.tournament,self.section)).fetchall()
                worker.official_results={
                    (n,chessmanager.name_key(g["white"]),chessmanager.name_key(g["black"])):g["result"]
                    for n,payload in sheets for g in json.loads(payload) if g["black"] and g["result"]
                }
                self.synced=now
            except (ValueError,requests.RequestException,sqlite3.Error) as error:
                logging.warning("Standings unavailable: %s",error)
                warning="Standings unavailable · using cached sheets"
        for i in due:
            if self.shutdown.is_set():
                return
            result=worker.poll_round(i)
            if result["events"]:
                self.imported.add(i)
        # Poll the first future draw without advancing the organizer standings cutoff.
        future=next((i for i,r in enumerate(rounds,1)
                     if not (r.get("finished") or r.get("startedAt") or r.get("ongoing"))
                     and (r.get("startsAt") or float("inf"))>now*1000),None)
        if future and not self.shutdown.is_set():
            if worker.poll_round(future)["events"]:
                self.imported.add(future)
        self.previous={i for i in due if not rounds[i-1].get("finished")}
        self.through=last
        self.state=dict(message=warning or ("Monitoring" if self.previous else "Watching schedule"),
                        last=datetime.now(timezone.utc).isoformat(timespec="seconds"),seconds=self.interval)

    def run(self):
        try:
            from live.config import TournamentConfig
            from workers.realtime_chess import RealtimeChessWorker,build_adapter
            config=TournamentConfig(self.tournament,section=self.section,source="lichess_broadcast")
            worker=RealtimeChessWorker(config,build_adapter(config),self.db)
        except Exception:
            logging.exception("Worker startup failed")
            self.state["message"]="Worker startup failed · check server log"
            return
        try:
            while not self.shutdown.is_set():
                delay=self.interval
                try:
                    self.poll(worker)
                except Exception as exc:
                    logging.exception("Broadcast poll failed")
                    self.state["message"]="Sync failed · retrying"
                    if isinstance(exc,requests.HTTPError) and exc.response is not None:
                        if exc.response.status_code==429:
                            delay=max(120,delay)
                self.shutdown.wait(delay)
        finally:
            worker.adapter.close()
