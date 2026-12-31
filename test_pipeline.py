# test_pipeline.py (in root folder)
from core.replay_buffer import build_training_batch
from core.registry import init_registry
from core.orchestrator import evaluate_and_promote
from core.ledger import init_ledger, log_prediction, resolve_prediction


def test_system(tmp_path):
    DB_PATH = tmp_path / "pipeline.db"
    init_ledger(DB_PATH)
    log_prediction(DB_PATH,"game","chess","baseline_v2",["black","draw","white"],[.2,.3,.5])
    resolve_prediction(DB_PATH,"game","baseline_v2","black")
    init_registry(DB_PATH)

    print("--- 1. Testing Scoped Replay Buffer ---")
    batch = build_training_batch(
        db_path=DB_PATH,
        sport='chess',
        model_version_id='baseline_v2', # Strictly scoping to Baseline errors
        total_size=10000,
        since_iso='2025-01-01',          
        historical_cutoff_iso='2018-01-01' 
    )

    assert [row["event_id"] for row in batch] == ["game"]

    print("--- 2. Testing Orchestrator Noise Margin ---")
    # Simulating a challenger that improves, but only by 0.0001 (noise limit)
    champ_metrics = {'fresh_holdout_log_loss': 0.8420}
    chal_metrics = {'fresh_holdout_log_loss': 0.8419} 
    
    success, reason = evaluate_and_promote(
        db_path=DB_PATH,
        sport='chess',
        layer='meta',
        challenger_id='meta_wide_deep_v3_test',
        training_window={"start": "2026-01-01", "end": "2026-07-01"},
        challenger_metrics=chal_metrics,
        champion_metrics=champ_metrics,
        min_improvement=0.002  # Requires at least a 0.002 jump to promote
    )
    assert success is False
    assert "Improvement below noise margin" in reason
