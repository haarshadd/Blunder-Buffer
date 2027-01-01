"""Local only. Export rounded public matchup forecasts. No weights or ledger rows."""
from datetime import datetime,timezone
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


if __name__=="__main__":
    export(DB_PATH,"Jl3qfdOm")
