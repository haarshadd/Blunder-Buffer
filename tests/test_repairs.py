import math
import sqlite3
import pytest

from core import registry,ledger
from core.repair_ledger import repair
from core.orchestrator import evaluate_and_promote


def test_repair_scope_and_idempotence(tmp_path):
    db=tmp_path/"test.db"
    registry.init_registry(db)
    ledger.init_ledger(db)
    registry.register_model(db,"meta_wide_deep_v3_test","chess","meta",{}, {})
    registry.promote_model(db,"meta_wide_deep_v3_test","chess","meta")
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE baseline_features(game_id,date,target_result)")
        con.execute("INSERT INTO baseline_features VALUES('g','2017-01-01',1)")
    for version in ("baseline_v2","live"):
        ledger.log_prediction(db,"g","chess",version,["black","draw","white"],[.2,.3,.5],"2017-01-01")
    result=repair(db)
    assert result["updated"]==result["demoted"]==1
    assert registry.get_champion(db,"chess","meta") is None
    assert repair(db)["updated"]==0
    assert len(ledger.get_unresolved(result["backup"]))==2
    assert len(ledger.get_unresolved(db))==1
    sample=ledger.get_historical_anchor_sample(db,1,"2018-01-01")[0]
    assert sample["surprise_score"]==pytest.approx(math.log(2))
    assert sample["actual_outcome"]=="white"


@pytest.mark.parametrize("anchors",[{},{"a":float("nan")},{"a":1.1}])
def test_missing_or_worse_anchors_block_promotion(tmp_path,anchors):
    db=tmp_path/"test.db"
    registry.init_registry(db)
    good={"fresh_holdout_log_loss":1.0,"regression_anchors":{"a":1.0}}
    candidate={"fresh_holdout_log_loss":0.9,"regression_anchors":anchors}
    assert not evaluate_and_promote(db,"chess","meta","v",{},candidate,good)[0]
    assert registry.get_champion(db,"chess","meta") is None
