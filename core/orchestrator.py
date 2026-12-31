"""
Retrain Orchestrator - core/orchestrator.py

The gatekeeper for model promotion. Implements the Champion/Challenger 
pattern to strictly prevent catastrophic forgetting.

It evaluates a Challenger's metrics against the live Champion.
Promotion Rules:
  1. The Challenger must beat the Champion on a genuinely fresh holdout window.
  2. The Challenger must NOT regress on fixed historical anchor windows.
"""

import math
from core import registry

def evaluate_and_promote(db_path, sport, layer, challenger_id, training_window, challenger_metrics, champion_metrics=None, min_improvement=0.002, regress_tolerance=0.005):
    """
    Evaluates a new model and decides whether to promote it to Champion.
    
    Expected metrics dictionary format:
    {
        'fresh_holdout_log_loss': 0.8420,
        'regression_anchors': {
            '2018_slice_log_loss': 0.8801,
            '2021_slice_log_loss': 0.8750,
            '2024_slice_log_loss': 0.8500
        }
    }
    """
    # 1. Register the Challenger regardless of whether it wins or loses
    # This maintains the immutable audit trail of all experiments.
    if not registry.register_model(
        db_path=db_path,
        model_version_id=challenger_id,
        sport=sport,
        layer=layer,
        training_window=training_window,
        metrics_json=challenger_metrics
    ):
        return False, "BLOCKED: Challenger version already registered"

    # 2. Fetch the current Champion
    champion = registry.get_champion(db_path, sport, layer)
    
    serving = layer in ("pregame", "opening")
    expected = champion["model_version_id"] if champion else None
    if serving:
        current, _ = registry.active_model(db_path, layer)
        if current != training_window.get("incumbent"):
            return False, "BLOCKED: Stale or missing incumbent"
    if champion_metrics is None:
        return False, "BLOCKED: Incumbent must be scored on the same holdout"

    # RULE 1: Must improve on the fresh holdout set
    chal_holdout = challenger_metrics.get('fresh_holdout_log_loss')
    champ_holdout = champion_metrics.get('fresh_holdout_log_loss')

    if not all(isinstance(x,(int,float)) and math.isfinite(x) and x>=0
               for x in (chal_holdout,champ_holdout)):
        reason = "BLOCKED: Missing 'fresh_holdout_log_loss' in metrics dictionaries."
        print(reason)
        return False, reason
    
    improvement = champ_holdout - chal_holdout

    if improvement < min_improvement:
        reason = (
            f"BLOCKED: Improvement below noise margin "
            f"(Chal: {chal_holdout:.4f}, Champ: {champ_holdout:.4f}, "
            f"improvement: {improvement:.4f}, required: {min_improvement:.4f})"
        )
        print(reason)
        return False, reason

    # RULE 2: Must not silently forget historical patterns (Catastrophic Forgetting Shield)
    chal_anchors = challenger_metrics.get('regression_anchors', {})
    champ_anchors = champion_metrics.get('regression_anchors', {})
    
    if not champ_anchors or set(champ_anchors) != set(chal_anchors):
        return False, "BLOCKED: Missing or unmatched regression anchors"
    for key, baseline in champ_anchors.items():
        candidate = chal_anchors[key]
        if not all(isinstance(x,(int,float)) and math.isfinite(x) and x>=0
                   for x in (baseline,candidate)):
            return False, f"BLOCKED: Invalid anchor {key}"
        if candidate > baseline + regress_tolerance:
            return False, f"BLOCKED: Regression on {key}"

    # 4. If all tests pass, execute the promotion
    print(f"[{layer}] EVALUATION PASSED! Promoting {challenger_id} to Champion.")
    registry.promote_model(db_path, challenger_id, sport, layer, expected=expected)
    
    return True, "Promoted successfully."