"""Public ChessManager round sheets linked by Lichess, with cached snapshots."""
from contextlib import closing
from datetime import datetime, timezone
import json
import re
import sqlite3
import unicodedata

from bs4 import BeautifulSoup
import requests


def name_key(name):
    folded = unicodedata.normalize("NFKD", name.casefold().replace("ł", "l"))
    return "".join(c for c in folded if c.isalnum())


def parse_round(html, number):
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.select("table"):
        headers = [h.get_text(strip=True) for h in table.select("th")]
        if f"Round {number}" not in headers or "White Pieces" not in headers:
            continue
        wi, bi, ri = [headers.index(k) for k in ("White Pieces", "Black Pieces", f"Round {number}")]
        boards = []
        seen = set()
        for row in table.select("tr"):
            cells = [td.get_text(strip=True) for td in row.select("td")]
            if not cells:
                continue
            if len(cells) != len(headers):
                raise ValueError("Unrecognized ChessManager board layout")
            def player(i):
                return re.sub(r"\s*\(\d+\)$", "", cells[i]).strip()
            white, black = player(wi), player(bi)
            score = "".join(cells[ri].split()).replace("½","0.5")
            for name in (white,black):
                if name == "No Opponent":
                    continue
                if not name or name in seen:
                    raise ValueError("Ambiguous player in round sheet")
                seen.add(name)
            game = dict(white=white,black=black,number=number,result=None)
            if black == "No Opponent":
                game.update(black=None,bye={"1":1.0,"0.5":0.5,"0":0.0}.get(score))
            else:
                game["result"] = {"1:0":"white","0:1":"black","0.5:0.5":"draw",
                                  "+:-":"white","-:+":"black"}.get(score)
                game["forfeit"] = score in ("+:-","-:+")
                for field,i in (("white",wi),("black",bi)):
                    game[field+"_rating"] = int(cells[i+1]) if cells[i+1].isdigit() else 0
            boards.append(game)
        if boards:
            return boards
    raise ValueError(f"Round {number} is not published on ChessManager")


def parse_results(html):
    soup = BeautifulSoup(html,"html.parser")
    for table in soup.select("table"):
        h = [c.get_text(strip=True) for c in table.select("th")]
        if "Pts" not in h or "Surname, Name" not in h:
            continue
        points = {}
        for row in table.select("tr"):
            fields = [x.get_text(strip=True) for x in row.select("td")]
            if fields:
                points[fields[h.index("Surname, Name")]] = float(fields[h.index("Pts")])
        if points:
            return points, h[h.index("Pts")+1:]
    raise ValueError("No published standings found")


def sync(db, tournament, section, link, through, *, start=1):
    match = re.search(r"chessmanager\.com/[^/]+/tournaments/(\d+)",link or "")
    if not match:
        return
    base = "https://www.chessmanager.com/en-us/tournaments/"+match[1]
    with closing(sqlite3.connect(db,timeout=30)) as con, requests.Session() as session:
        con.execute("""CREATE TABLE IF NOT EXISTS tournament_official(
            tournament TEXT, section TEXT, number INTEGER, source TEXT,
            payload TEXT, fetched TEXT, PRIMARY KEY(tournament,section,number))""")
        def store(number,payload):
            with con:
                con.execute("INSERT OR REPLACE INTO tournament_official VALUES(?,?,?,?,?,?)",
                            (tournament,section,number,base,json.dumps(payload),
                             datetime.now(timezone.utc).isoformat(timespec="seconds")))
        response = session.get(base+"/results",timeout=15)
        response.raise_for_status()
        completed = re.search(r"/results/(\d+)",response.url)
        if completed:
            points,rules = parse_results(response.content)
            store(0,dict(points=points,rules=rules,completed=int(completed[1])))
        for number in range(start,through+1):
            if number < through and completed and number <= int(completed[1]) and con.execute("""
                SELECT 1 FROM tournament_official WHERE tournament=? AND section=? AND number=?
                AND fetched > ? AND source=? AND NOT EXISTS (SELECT 1 FROM json_each(payload) WHERE json_extract(value,'$.black') IS NOT NULL AND json_extract(value,'$.result') IS NULL)""",(tournament,section,number,
                datetime.now(timezone.utc).date().isoformat(),base)).fetchone():
                continue
            response = session.get(f"{base}/rounds/{number}",timeout=15)
            response.raise_for_status()
            store(number,parse_round(response.content,number))
