"""Identity, temporal isolation, blending, and public pack contract."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3

import numpy as np
import pytest

from core import ledger
from live import fide, hybrid, pairings as p
from live.features_live import pair_features
from live.events import ChessGameEvent
from live.tournament_store import record_round
from live.tournament import load_games


def test_identity_headers_and_bad_values():
    for bad in ("0",0,"?",-1,False,"123ABC",None):
        assert fide.normalize(bad) is None
    assert fide.pgn_ids('[WhiteFideID "00123"]\r\n[BlackFideId "456"]\r\n\r\n1. e4') == ("123","456")
    assert fide.pgn_ids('[WhiteFideId "123"]\n[BlackFideId "123"]') == (None,None)
    assert fide.pgn_ids('[WhiteFideId "321"]\n[WhiteFideId "123"]\n\n[BlackFideId "7"]') == (None,None)


def test_history_matches_both_colors_once_and_excludes_future(tmp_path):
    db = tmp_path/"games.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE chess_games(id PRIMARY KEY,pgn,opening)")
        con.execute("CREATE TABLE baseline_features(game_id,date,white,black,white_elo,black_elo,target_result)")
        for i,(w,b,day,y) in enumerate([(11,22,1,1),(22,11,2,-1),(33,44,3,0),(11,22,4,-1),(11,22,5,None)]):
            con.execute("INSERT INTO chess_games VALUES (?,?,?)", (i,f'[WhiteFideId "{w}"]\n[BlackFideId "{b}"]',"C60"))
            con.execute("INSERT INTO baseline_features VALUES (?,?,?,?,?,?,?)",
                        (i,f"2026-01-0{day}","Same,S","Alias",2200,2100,y))
    rows = fide.history(db,[11,22],"2026-01-04")
    assert len(rows) == 2
    assert pair_features("11","22","2026-01-04",2200,2100,rows)["white_historical_wins"] == 2
    assert not fide.history(db,[1,2],"2026-01-06")
    assert not fide.history(db,[11],"2026-01-04",eco="A00")
    assert len(fide.history(db,[11],"2026-01-06",eco="C60")) == 3


def test_resolved_live_samples_do_not_double_count_opening_updates(tmp_path):
    db = tmp_path/"ledger.db"
    ledger.init_ledger(db)
    record_round(db,[ChessGameEvent("test","open",1,"A","B",white_fide_id="11",black_fide_id="22")],{},1)
    assert load_games(db,"test","open")[0]["white_fide_id"] == "11"
    for stage in ("T0","T1"):
        sample = dict(game_id="game",date="2026-01-01",stage=stage,white_fide_id="11",
                      black_fide_id="22",features=dict(white_elo=2100,black_elo=2200),
                      eco="C60" if stage=="T1" else None)
        ledger.log_prediction(db,stage,"chess","v",["black","draw","white"],[.3,.3,.4],snapshot=sample)
        assert not fide.history(db,[11],"2026-01-02",sample["eco"])
        ledger.resolve_prediction(db,stage,"v","black")
    assert not fide.history(db,[11],"2026-01-01")
    assert fide.history(db,[11],"2026-01-02") == [("2026-01-01","11","22",2100,2200,-1)]
    assert len(fide.history(db,[22],"2026-01-02",eco="C60")) == 1


@pytest.mark.parametrize("a,b,w",[(20,20,1),(5,19,.5),(20,19,.5),(0,20,.25),(3,786,.25),(4,19,0),(0,0,0)])
def test_policy_is_symmetric(a,b,w):
    assert hybrid.model_weight(a,b)==hybrid.model_weight(b,a)==w
    assert hybrid.blend([0.,1.,0.],[1.,0.,0.],w)==[1-w,w,0.]


def fixture():
    games = [dict(id=str(i),players=[dict(name=str(j),fideId=j,rating=2200) for j in (i,i+1)])
             for i in (1,3)]
    return dict(id="abcd1234",ready=True,start=1800000000000,format="4-player round-robin",
                rounds=[dict(number=1,boards=p.boards(games,[]))])


def test_pack_rejects_wrong_tour_rating_identity_and_late_scores(monkeypatch):
    event = fixture()
    rows = event["rounds"][0]["boards"]
    prior = rows[0]["p"]
    monkeypatch.setattr(hybrid,"active_model",lambda *_:("model","local"))
    monkeypatch.setattr(fide,"history",lambda *_:[])
    monkeypatch.setattr(hybrid,"score_rows",lambda *_:(np.tile([0.,0.,1.],(4,4,1)),[20,20,5,5]))
    pack,audit = hybrid.make_pack("temp",event,datetime(2026,1,1,tzinfo=timezone.utc))
    assert audit["methods"] == {"T0":2,"Hybrid":10}
    p.apply_pack(event,dict(pack,tournament="other"))
    assert rows[0]["p"] == prior
    p.apply_pack(event,dict(pack,asOf="2030-01-01T00:00:00+00:00"))
    assert rows[0]["p"] == prior
    rows[0]["wf"]="9"
    p.apply_pack(event,pack)
    assert rows[0]["p"] == prior
    rows[0].update(wf="1",w=2222)
    p.apply_pack(event,pack)
    assert rows[0]["p"] == prior
    rows[0].update(w=2200)
    rows[1].update(result="draw",p=None)
    p.apply_pack(event,pack)
    assert rows[0]["p"] == [0,0,1] and rows[0]["method"]=="T0"
    assert rows[1]["p"] is None
    assert event["projection"]["sources"] == ["Hybrid"]
    assert event["projection"]["coverage"] == {"T0":2,"Hybrid":10}
    event["format"]="3-round Swiss"
    p.apply_pack(event,pack)
    assert set(event["projection"]["sources"]) == {"Hybrid","T0"}


def test_gambit_public_pack_contains_only_rounded_forecasts():
    pack = json.loads(Path("cloud/forecasts/NqXtQaTv.json").read_text())
    assert set(pack) == {"tournament","asOf","forecasts"} and pack["tournament"]=="NqXtQaTv"
    methods = Counter()
    for w,opponents in pack["forecasts"].items():
        assert re.fullmatch(r"\d+@\d+",w)
        for b,entry in opponents.items():
            assert re.fullmatch(r"\d+@\d+",b) and w!=b
            pw,pd,method = entry
            assert pw==round(pw,5) and pd==round(pd,5)
            probs,_ = p.lookup(pack,w,b)
            assert sum(probs)==pytest.approx(1) and min(probs)>=0
            methods[method]+=1
    assert methods == {"T0":12, "Hybrid":68}

def test_worker_records_fide_blend_and_resolves_once(tmp_path,monkeypatch):
    from live import staged_predict as stage
    from live.config import TournamentConfig
    from workers.realtime_chess import RealtimeChessWorker

    db = tmp_path/"live.db"
    event = ChessGameEvent("test","open",1,"Smith, P","Smith, Peter",source="lichess_broadcast",
                           white_fide_id="123",black_fide_id="456",white_rating=2300,black_rating=2310)
    worker = RealtimeChessWorker(TournamentConfig("test"),None,db)
    rows = [("2020-01-01","123","456",2200,2210,1)]*5
    monkeypatch.setattr(fide,"history",lambda db, ids, day, eco=None: rows)
    probs = {"black":0.1,"draw":0.2,"white":0.7}
    monkeypatch.setattr(stage,"baseline_and_momentum",lambda *a,**kw:(probs,probs,{}))
    monkeypatch.setattr(stage,"predict_pregame",lambda *a,**kw:probs)
    monkeypatch.setattr(stage,"predict_opening_meta",lambda *a,**kw:probs)
    def opening(*args, **kw):
        assert kw["familiarity"] == (1.,0.)
        return probs
    monkeypatch.setattr(stage,"predict_eco",opening)
    worker.reconcile(event)
    worker.reconcile(event.with_updates(eco="B12"))
    worker.reconcile(event.with_updates(result="white"))
    worker.reconcile(event.with_updates(result="white"))
    with sqlite3.connect(db) as con:
        rows = con.execute("""SELECT inputs,predicted_probs,actual_outcome FROM live_samples
              JOIN predictions_ledger USING(event_id,model_version_id) ORDER BY stage""").fetchall()
    assert len(rows)==2 and all(r[2]=="white" for r in rows)
    data = json.loads(rows[0][0])
    assert data["method"]=="Hybrid" and data["white_fide_id"]=="123"
    assert data["features"]["white_historical_wins"] == 5
    assert json.loads(rows[0][1]) == pytest.approx(hybrid.blend([.1,.2,.7],p.elo(2300,2310),.5))
    assert json.loads(rows[1][0])["method"] == "T1"
