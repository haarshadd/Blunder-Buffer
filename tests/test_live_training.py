import shutil
import sqlite3

from core import ledger, registry
from live.features_live import build_pregame_features
from train_meta import run_retrain_loop


def test_context_cutoff(tmp_path):
    db = tmp_path / "context.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE baseline_features(game_id,date,white,black,white_elo,black_elo,target_result)")
        con.executemany("INSERT INTO baseline_features VALUES(?,?,?,?,?,?,?)",[
            (1,"2026-04-01","X","B",2300,2400,0),
            (2,"2026-04-08","A","X",2100,2300,-1),
            (3,"2026-04-09","A","X",2100,2300,-1),
            (4,"2026-04-10","A","B",2200,2500,1)])
    from datetime import datetime
    f = build_pregame_features("A","B","2026-05-01",db,white_rating=2600,
                               scheduled_time=datetime(2026,4,10))
    assert f["elo_diff"]==200
    assert f["tilt_diff"]==2 and f["fatigue_diff"]==2
    assert f["rest_diff"]==-8 and f["black_draw_rate_10"]==1


def test_challenger_roundtrip(tmp_path,monkeypatch):
    db = tmp_path / "training.db"
    ledger.init_ledger(db)
    version, artifact = registry.active_model(db,"opening")
    monkeypatch.setattr(registry,"__file__",str(tmp_path/"core"/"registry.py"))
    root = tmp_path/"saved_models"
    root.mkdir()
    shutil.copyfile(artifact,root/artifact.name)
    with sqlite3.connect(db) as con:
        con.execute("""CREATE TABLE baseline_features(game_id,date,white,black,target_result,
                    elo_diff,has_elo)""")
        for i in range(6):
            con.execute("INSERT INTO baseline_features VALUES(?,?,?,?,?,?,?)",
                        (str(i),f"2019-01-0{i+1}","A","B",i%3-1,20,1))
        for table,prefix in [("baseline","base"),("momentum","momentum"),("eco","eco")]:
            con.execute(f"""CREATE TABLE oof_predictions_{table} AS SELECT game_id,
                        .3 AS {prefix}_oof_prob_black,.4 AS {prefix}_oof_prob_draw,
                        .3 AS {prefix}_oof_prob_white FROM baseline_features""")
    for i,day in enumerate(["2020-01-01","2021-01-01"]):
        key = f"game{i}:t1:C00"
        snapshot = dict(game_id=f"game{i}",stage="T1",date=day,
                        features=dict(elo_diff=20,has_elo=1,rest_diff=0,fatigue_diff=0,
                                      tilt_diff=0,black_draw_rate_10=0),
                        experts={k:dict(black=.3,draw=.4,white=.3) for k in ("base","eco","momentum")})
        ledger.log_prediction(db,key,"chess",version,["black","draw","white"],[.3,.4,.3],
                              snapshot=snapshot)
        ledger.resolve_prediction(db,key,version,"draw")
        with sqlite3.connect(db) as con:
            con.execute("UPDATE predictions_ledger SET resolved_at=? WHERE event_id=?",(day,key))
    import pytest
    with pytest.raises(ValueError,match="100 resolved"):
        run_retrain_loop("2021-01-01",db_path=db,epochs=1)
    # Exercise saving, registry promotion and retrieval with permissive test gates.
    success,_ = run_retrain_loop("2021-01-01",db_path=db,epochs=1,min_holdout=1,
                                 min_improvement=-100,regress_tolerance=100)
    assert success
    new_version,new_path = registry.active_model(db,"opening")
    assert new_version!=version and new_path.is_file()
    assert registry.get_champion(db,"chess","opening")["metrics"]["regression_anchors"]
