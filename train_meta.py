"""
Production Training Pipeline - train_meta.py

Connects the PyTorch Wide & Deep architecture to the Experience Replay Buffer 
and triggers the Champion/Challenger Orchestrator.
"""

import argparse
import json
import pickle
from contextlib import closing
from uuid import uuid4
import sqlite3
import pandas as pd
import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss

from core import ledger, registry
from live.pregame import WideAndDeepContext
from live.train_pregame_meta import context
from core.replay_buffer import build_training_batch
from core.orchestrator import evaluate_and_promote

DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "data", "omni_pundit.db"))

LABELS = ["black", "draw", "white"]


def fetch_features_for_batch(batch_events, db_path=None, *, stage="T1"):
    """Use immutable live inputs when available. Never manufacture an ECO for T0."""
    ids = list(dict.fromkeys(row["event_id"] for row in batch_events))
    if not ids:
        return pd.DataFrame()
    with closing(sqlite3.connect(db_path or DB_PATH)) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        requested = json.dumps(ids)
        live = []
        if "live_samples" in tables:
            for key, payload, outcome in conn.execute("""
                SELECT event_id,inputs,actual_outcome FROM live_samples
                JOIN predictions_ledger USING(event_id,model_version_id)
                WHERE resolved_at IS NOT NULL AND event_id IN (SELECT value FROM json_each(?))
            """, (requested,)):
                data = json.loads(payload)
                row = dict(data["features"],game_id=key,target_result=LABELS.index(outcome))
                for name, probs in data["experts"].items():
                    row.update({f"{name}_oof_prob_{k}":probs[k] for k in LABELS})
                live.append(row)
        if len(live)==len(ids) or "oof_predictions_baseline" not in tables:
            return pd.DataFrame(live)
        # The historical DB may predate persisted psychological features.
        columns = {r[1] for r in conn.execute("PRAGMA table_info(baseline_features)")}
        if "w_rest" in columns:
            extra = """, b.w_rest-b.b_rest AS rest_diff,b.w_fatigue-b.b_fatigue AS fatigue_diff,
                         b.w_tilt-b.b_tilt AS tilt_diff,b.black_draw_rate_10"""
        else:
            extra = ""
        experts = ["baseline","momentum"]
        if stage=="T1":
            experts.insert(1,"eco")
        joins = " ".join(f"JOIN oof_predictions_{name} USING(game_id)" for name in experts)
        probs = ",".join(f"{'base' if name=='baseline' else name}_oof_prob_{k}"
                         for name in experts for k in LABELS)
        historical = pd.read_sql(f"""
            SELECT b.game_id,b.target_result,b.elo_diff,b.has_elo,{probs} {extra}
            FROM baseline_features b {joins}
            WHERE b.game_id IN (SELECT value FROM json_each(?))
        """,conn,params=[requested])
        if not extra and not historical.empty:
            games = pd.read_sql("""
                SELECT game_id,date,white,black,target_result FROM baseline_features
                ORDER BY date,game_id
            """,conn,parse_dates=["date"])
            cols = ["game_id","rest_diff","fatigue_diff","tilt_diff","black_draw_rate_10"]
            historical = historical.merge(context(games)[cols],on="game_id")
    historical["target_result"] += 1
    return pd.concat([historical.dropna(),pd.DataFrame(live)],ignore_index=True)


def score(artifact, frame):
    wide,deep = artifact["wide_cols"],artifact["deep_cols"]
    model = WideAndDeepContext(len(deep),len(wide))
    model.load_state_dict(artifact["model_state_dict"])
    model.eval()
    x = artifact["wide_scaler"].transform(frame[wide].values)
    with torch.no_grad():
        logits = model(torch.FloatTensor(x),torch.FloatTensor(frame[deep].values))
        probs = torch.softmax(logits,dim=1).numpy()
    return float(log_loss(frame.target_result,probs,labels=[0,1,2]))


def run_retrain_loop(holdout_start, layer="opening", db_path=None, epochs=150,
                     min_improvement=0.002, regress_tolerance=0.005, min_holdout=100):
    db_path = db_path or DB_PATH
    ledger.init_ledger(db_path)
    version, path = registry.active_model(db_path,layer)
    stage = "T0" if layer=="pregame" else "T1"
    with closing(sqlite3.connect(db_path)) as conn:
        holdout = [{"event_id":r[0]} for r in conn.execute("""
            SELECT event_id FROM live_samples JOIN predictions_ledger USING(event_id,model_version_id)
            WHERE model_version_id=? AND stage=? AND game_date>=? AND predicted_at>=? AND resolved_at IS NOT NULL
        """,(version,stage,holdout_start,holdout_start))]
        if len(holdout) < max(1,min_holdout):
            raise ValueError(f"Need {min_holdout} resolved champion games in the live holdout, got {len(holdout)}")
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required = {"baseline_features","oof_predictions_baseline","oof_predictions_momentum"}
        if stage=="T1":
            required.add("oof_predictions_eco")
        if required - tables:
            raise ValueError(f"Missing historical training tables: {sorted(required-tables)}")
        opening_join = "JOIN oof_predictions_eco USING(game_id)" if stage=="T1" else ""
        # Fixed historical regression set and a disjoint historical replay slice.
        anchor_ids = [r[0] for r in conn.execute(f"""
            SELECT game_id FROM baseline_features JOIN oof_predictions_baseline USING(game_id)
            JOIN oof_predictions_momentum USING(game_id) {opening_join}
            WHERE date < ? ORDER BY date,game_id LIMIT 4000
        """,(holdout_start,))]
    batch = build_training_batch(db_path,"chess",version,15000,"","",
                                 live_before=holdout_start)
    if not batch or len(anchor_ids)<2:
        raise ValueError("Need resolved pre-holdout live games and historical anchors")
    split = min(1000,len(anchor_ids)//2)
    anchor = set(anchor_ids[:split])
    combined = fetch_features_for_batch(batch+[{"event_id":x} for x in anchor_ids],
                                        db_path,stage=stage)
    train = combined[~combined.game_id.isin(anchor)]
    regression = combined[combined.game_id.isin(anchor)]
    fresh = fetch_features_for_batch(holdout,db_path,stage=stage)
    if len(fresh)!=len(holdout) or regression.empty or train.empty:
        raise ValueError("Incomplete holdout, training batch or regression set")
    if set(combined.game_id) & set(fresh.game_id):
        raise ValueError("Training and holdout overlap")
    with path.open("rb") as handle:
        incumbent = pickle.load(handle)
    wide,deep = incumbent["wide_cols"],incumbent["deep_cols"]
    scaler = StandardScaler().fit(train[wide].values)
    dataset = TensorDataset(torch.FloatTensor(scaler.transform(train[wide].values)),
                            torch.FloatTensor(train[deep].values),torch.LongTensor(train.target_result.values))
    loader = DataLoader(dataset,batch_size=512,shuffle=True)
    model = WideAndDeepContext(len(deep),len(wide))
    optimizer = optim.Adam(model.parameters(),lr=0.001,weight_decay=1e-4)
    for _ in range(epochs):
        for x,d,y in loader:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x,d),y)
            loss.backward()
            optimizer.step()
    candidate = dict(model_state_dict=model.state_dict(),wide_scaler=scaler,
                     wide_cols=wide,deep_cols=deep)
    def metrics(artifact):
        return {"fresh_holdout_log_loss":score(artifact,fresh),
                "regression_anchors":{"history":score(artifact,regression)}}
    champion_metrics = metrics(incumbent)
    challenger_metrics = metrics(candidate)
    challenger = f"{layer}_{uuid4().hex}"
    with path.with_name(challenger+".pkl").open("xb") as handle:
        pickle.dump(candidate,handle)
    # Reload and score exactly what the worker will serve before changing the registry.
    with registry.model_path(challenger).open("rb") as handle:
        restored = pickle.load(handle)
    if not np.isclose(score(restored,fresh),challenger_metrics["fresh_holdout_log_loss"]):
        raise ValueError("Saved model failed round-trip evaluation")
    return evaluate_and_promote(
        db_path,"chess",layer,challenger,
        {"before":holdout_start,"incumbent":version,"training_count":len(train),
         "holdout_count":len(fresh),"incumbent_metrics":champion_metrics},
        challenger_metrics,champion_metrics,min_improvement,regress_tolerance)


if __name__=="__main__":
    from datetime import date
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout-start",type=date.fromisoformat,required=True)
    parser.add_argument("--layer",choices=["pregame","opening"],default="opening")
    parser.add_argument("--db-path",default=DB_PATH)
    args = parser.parse_args()
    run_retrain_loop(args.holdout_start.isoformat(),args.layer,args.db_path)
