import numpy as np
import pytest

from live.tournament import simulate, load_games, tournaments
from live.events import ChessGameEvent
from live.tournament_store import record_round
from core import ledger

NAMES = ("A","B","C","D")
MATRIX = np.full((4,4,3),1/3)


def game(key,w,b,result=None):
    return dict(game_id=key, white=w, black=b, result=result, round_no=1,
                probs=[0,0,1], stage="T1", opening="C20")


def test_simulation_locks_and_fixed_outcomes():
    games = [game("1","A","B","black"),game("2","C","D")]
    base = simulate(games,NAMES,MATRIX,1000,1,{})
    scenario = simulate(games,NAMES,MATRIX,1000,1,{"2":"draw"})
    players = {p["name"]:p for p in scenario["players"]}
    assert players["B"]["win"]==1 and players["B"]["points"]==1
    assert players["C"]["mean"]==.5 and players["C"]["points"]==0
    assert next(p for p in base["players"] if p["name"]=="C")["mean"]==1
    assert games[1]["result"] is None
    with pytest.raises(ValueError):
        simulate(games,NAMES,MATRIX,10,1,{"1":"white"})


def test_swiss_scoring_and_reproducibility():
    games = [game("1","A","B"),game("2","C","D")]
    result = simulate(games,NAMES,MATRIX,500,3,{})
    assert result==simulate(games,NAMES,MATRIX,500,3,{})
    for field,expected in [("win",1),("podium",3),("mean",6)]:
        assert sum(p[field] for p in result["players"])==pytest.approx(expected)


def test_standings_include_already_finished_and_prefer_t1(tmp_path):
    db=tmp_path/"t.db"
    ledger.init_ledger(db)
    event=ChessGameEvent("t","open",1,"A","B")
    other=ChessGameEvent("t","open",1,"C","D",result="draw")
    record_round(db,[event,other],{"name":"Example"},1)
    record_round(db,[other.with_updates(result=None)],{"name":"Example"},1)
    for stage in ("T0","T1"):
        key=event.event_id+(":t1:C20" if stage=="T1" else "")
        ledger.log_prediction(db,key,"chess",stage,["black","draw","white"],[.3,.3,.4],
                              snapshot=dict(game_id=event.event_id,stage=stage,date="2026-01-01"))
    rows=load_games(db,"t","open")
    assert tournaments(db)[0]["title"]=="Example"
    assert len(rows)==2 and rows[0]["stage"]=="T1" and rows[1]["result"]=="draw"
