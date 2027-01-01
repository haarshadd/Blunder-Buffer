"""Merge verified pairings by round and color, keeping scenarios out of the ledger."""
import json
import sqlite3
from contextlib import closing
from workers.adapters.chessmanager import name_key


def reconcile(db,tournament,section,games):
    info = dict(byes=[],rules=[],source=None,completed=0,points={},warnings=[],extra=0)
    with closing(sqlite3.connect(db)) as con:
        if not con.execute("SELECT 1 FROM sqlite_master WHERE name='tournament_official'").fetchone():
            return info
        records = con.execute("""SELECT number,source,payload FROM tournament_official
            WHERE tournament=? AND section=? ORDER BY number""",(tournament,section)).fetchall()
    names = {}
    for g in games:
        for side in ("white","black"):
            name=g[side]
            key=name_key(name)
            if names.setdefault(key,name)!=name:
                info["warnings"].append("Name collision. Official cross-reference disabled.")
                return info
    def player(raw):
        return names.setdefault(name_key(raw),raw)
    existing={(g["round_no"],g["white"],g["black"]):g for g in games}
    paired={(g["round_no"],g[c]) for g in games for c in ("white","black")}
    for n,url,payload in records:
        data=json.loads(payload)
        info["source"]=url
        if n==0:
            info.update(rules=data["rules"],completed=data["completed"],
                        points={player(k):v for k,v in data["points"].items()})
            continue
        for board in data:
            w=player(board["white"])
            if board["black"] is None:
                if (n,w) in paired or board["bye"] is None:
                    info["warnings"].append(f"Unverified bye for {w} in round {n}")
                else:
                    info["byes"].append((n,w,board["bye"]))
                continue
            b=player(board["black"])
            g=existing.get((n,w,b))
            if g is None:
                if (n,w) in paired or (n,b) in paired:
                    info["warnings"].append(f"Pairing disagreement in round {n} for {w}")
                    continue
                g=dict(games[0],white=w,black=b,round_no=n,probs=None,stage=None,
                       white_fide_id=None,black_fide_id=None,
                       game_id=f"official:{tournament}:{section}:{n}:{w}:{b}",
                       opening=None,result=None,white_rating=board["white_rating"],
                       black_rating=board["black_rating"])
                games.append(g)
                info["extra"]+=1
            if board["result"]:
                if g["result"] and g["result"]!=board["result"]:
                    info["warnings"].append(f"Using official result for {w} in round {n}")
                g["result"]=board["result"]
                g["forfeit"]=board["forfeit"]
    games.sort(key=lambda g:g["round_no"])
    return info
