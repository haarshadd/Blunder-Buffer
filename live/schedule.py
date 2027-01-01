"""Upcoming tournaments and next rounds from the public Lichess broadcast index."""
import re
import threading
import time
from datetime import datetime, timezone

import requests

from live.pairings import candidates

URL = "https://lichess.org/api/broadcast/top"
_lock = threading.Lock()
_cache = None
_retry = 0


def normalize(payload, now):
    events = {}
    for category in ("upcoming","active"):
        for item in payload.get(category,[]):
            tour = item.get("tour") or {}
            board = item.get("round") or {}
            info = tour.get("info") or {}
            key = tour.get("id","")
            if not re.fullmatch("[a-zA-Z0-9]{8}", key):
                continue
            dates = tour.get("dates") or []
            first = dates[0] if dates else tour.get("startsAt")
            new = bool(first and first>now) or category=="upcoming"
            start = (first if new else board.get("startsAt")) or board.get("startsAt")
            if not start or start<=now or board.get("finished") or board.get("ongoing"):
                continue
            events.setdefault(key,dict(id=key, title=tour["name"], start=start,
                kind="Tournament" if new else "Next round", round=board.get("name",""),
                format=info.get("format",""), location=info.get("location",""),
                speed=info.get("fideTC",""), url="https://lichess.org/broadcast/"+key))
    return sorted(events.values(),key=lambda e:e["start"])


def upcoming():
    global _cache, _retry
    with _lock:
        now=time.time()
        if now>=_retry:
            try:
                response=requests.get(URL,timeout=12)
                response.raise_for_status()
                payload=response.json()
                _cache=dict(items=normalize(payload,now*1000),broadcasts=candidates(payload),
                            updated=datetime.now(timezone.utc).isoformat(timespec="seconds"))
                _retry=now+300
            except (requests.RequestException,ValueError,KeyError):
                _retry=now+60
                _cache=dict(_cache or {"items":[]},stale=True)
        return _cache
