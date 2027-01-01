"""Local only. Export rounded public matchup forecasts. No weights or ledger rows."""
import argparse
from datetime import datetime,timezone
import re

import requests
import json
from pathlib import Path
from core.registry import active_model
from live.features_live import DB_PATH
from live.tournament import load_games, matchup_matrix


def export(db,key):
    games=load_games(db,key,"open")
    ratings={}
    for g in games:
        for c in ("white","black"):
            ratings[g[c]]=g[c+"_rating"] or ratings.get(g[c],0)
    names=tuple(ratings)
    now=datetime.now(timezone.utc)
    _,path=active_model(db,"pregame")
    matrix=matchup_matrix(str(db),names,tuple(ratings.values()),now.date().isoformat(),str(path))
    rows={}
    for i,w in enumerate(names):
        rows[w]={}
        for j,b in enumerate(names):
            if i!=j:
                black,draw,white=matrix[i,j]
                rows[w][b]=[round(float(white),4),round(float(draw),4)]
    payload=dict(tournament=key,asOf=now.isoformat(timespec="seconds"),whiteAndDraw=rows)
    dest=Path("cloud")/(key+".json")
    dest.write_text(json.dumps(payload,ensure_ascii=False,indent=1)+"\n",encoding="utf8")
    print(len(names),"players,",len(names)*(len(names)-1),"matchup forecasts")


def export_round(db, rid, directory=Path("cloud/forecasts")):
    from live.hybrid import make_pack
    from live.pairings import boards, candidates

    if not re.fullmatch("[A-Za-z0-9]{8}", rid):
        raise ValueError("Expected an eight-character Lichess round ID")
    response=requests.get("https://lichess.org/api/broadcast/-/-/"+rid,timeout=20)
    response.raise_for_status()
    doc=response.json()
    events=candidates({"active":[doc]})
    if not events or events[0]["rid"] != rid:
        raise ValueError("Missing or unsupported round")
    event=events[0]
    games=boards(doc["games"],[])
    if not games or not any(not g["result"] for g in games):
        raise ValueError("No open pairings")
    event["rounds"]=[dict(boards=games)]
    pack,audit=make_pack(db,event)
    if not pack["forecasts"]:
        raise ValueError("No matchups eligible for trained predictions")
    directory.mkdir(exist_ok=True,parents=True)
    file=directory/(event["id"]+".json")
    file.write_text(json.dumps(pack,ensure_ascii=False,allow_nan=False,sort_keys=True,
                               separators=(",",":"))+"\n",encoding="utf8")
    print(event["title"],file)
    print("Local history audit",audit)
    return pack


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--round-id",help="Export a public hybrid forecast for this Lichess draw")
    args=parser.parse_args()
    if args.round_id:
        export_round(DB_PATH,args.round_id)
    else:
        export(DB_PATH,"Jl3qfdOm")
