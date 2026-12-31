"""Two-stage prediction API.

T0: pregame prediction before the game starts.
T1: opening-conditioned update once an ECO code is actually observed.

The two predictions are intentionally separate ledger events/models so a late
ECO observation can never overwrite or contaminate the T0 forecast.
"""
from __future__ import annotations

import argparse
import json
import os

from core import ledger, registry
from live.features_live import baseline_and_momentum, build_pregame_features
from live.eco import predict_eco
from live.pregame import predict as predict_pregame
from live.opening_update import predict_opening_meta

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DB_PATH = os.path.join(ROOT, "data", "omni_pundit.db")


def _key(s):
    return str(s).replace(" ", "").strip().lower()

def _forecast(white, black, as_of_date, event_id, db_path, model_version_id,
              eco, white_rating, black_rating, scheduled_time):
    cutoff = scheduled_time.date().isoformat() if scheduled_time else str(as_of_date)[:10]
    stage = "T1" if eco else "T0"
    game_id = event_id or f"{cutoff}-{_key(white)}-{_key(black)}"
    key = f"{game_id}:t1:{eco}" if eco else game_id
    version, path = registry.active_model(db_path, "opening" if eco else "pregame")
    version = model_version_id or version
    f = build_pregame_features(white, black, cutoff, db_path, white_rating=white_rating,
                               black_rating=black_rating, scheduled_time=scheduled_time)
    base, mom, _ = baseline_and_momentum(white, black, cutoff, db_path, f)
    experts = {"base":base}
    if eco:
        experts["eco"] = predict_eco(white, black, eco, cutoff, db_path=db_path)
    experts["momentum"] = mom
    labels = ["black","draw","white"]
    deep = [expert[k] for expert in experts.values() for k in labels]
    predict = predict_opening_meta if eco else predict_pregame
    probs = predict(f, deep, path=path)
    snapshot = dict(game_id=game_id, stage=stage, white=white, black=black, date=cutoff,
                    features=f, experts=experts, eco=eco)
    ledger.init_ledger(db_path)
    ledger.log_prediction(db_path, key, "chess", version, labels,
                          [probs[k] for k in labels], snapshot=snapshot)
    result = dict(event_id=key, stage=stage, white=white, black=black,
                  probabilities=probs, base=base, momentum=mom)
    if eco:
        result.update(stage="T1-ECO-META",eco=eco,eco_expert=experts["eco"])
    return result


def stage0(white, black, as_of_date, model_version_id=None, db_path=DB_PATH, event_id=None,
           *, white_rating=None, black_rating=None, scheduled_time=None):
    return _forecast(white, black, as_of_date, event_id, db_path, model_version_id,
                     None, white_rating, black_rating, scheduled_time)


def stage1(white, black, eco, as_of_date, event_id, model_version_id=None, db_path=DB_PATH,
           *, white_rating=None, black_rating=None, scheduled_time=None):
    if not eco:
        raise ValueError("T1 requires ECO")
    return _forecast(white, black, as_of_date, event_id, db_path, model_version_id,
                     eco, white_rating, black_rating, scheduled_time)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--white", required=True)
    p.add_argument("--black", required=True)
    p.add_argument("--date", required=True, help="ISO timestamp/date used as information cutoff")
    p.add_argument("--eco")
    args = p.parse_args()
    result = stage0(args.white, args.black, args.date)
    print(json.dumps(result, indent=2))
    if args.eco:
        print(json.dumps(stage1(args.white, args.black, args.eco, args.date, result["event_id"]), indent=2))
