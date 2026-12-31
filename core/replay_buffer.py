"""
Experience Replay Sampler - core/replay_buffer.py

Implements a dynamic sampling strategy over the predictions_ledger. 
Yields a mixed batch of data for retraining to mathematically prevent 
catastrophic forgetting and ensure stable calibration.

Mixes 3 slices:
  1. Prioritized: Top-K highest surprise scores (confident mistakes).
  2. Recent Random: Uniform sample of recent predictions (maintains calibration).
  3. Historical Anchor: Uniform sample from deep history (prevents forgetting).
"""

from core import ledger
import random
import sqlite3
from contextlib import closing

def build_training_batch(db_path, sport, model_version_id, total_size, since_iso, historical_cutoff_iso, ratios=None, *, live_before=None):
    """
    Constructs a training batch based on the defined ratio logic.
    
    :param total_size: The total number of rows you want in the training batch.
    :param since_iso: The timestamp defining "recent" data (e.g., since last retrain).
    :param historical_cutoff_iso: The timestamp defining "deep history".
    :param ratios: Dictionary containing the sampling mix.
    """
    if ratios is None:
        ratios = {
            'prioritized': 0.4,
            'recent_random': 0.4,
            'historical_anchor': 0.2
        }
        
    # Calculate target sizes for each slice
    size_prio = int(total_size * ratios['prioritized'])
    size_recent = int(total_size * ratios['recent_random'])
    size_hist = total_size - size_prio - size_recent # Absorb rounding remainder

    if live_before is not None:
        # Both the game and its result must predate the evaluation window.
        with closing(sqlite3.connect(db_path)) as conn:
            conn.row_factory = sqlite3.Row
            pool = [dict(r) for r in conn.execute("""
                SELECT l.* FROM predictions_ledger l JOIN live_samples USING(event_id,model_version_id)
                WHERE sport=? AND model_version_id=? AND game_date<? AND resolved_at<?
                ORDER BY surprise_score DESC
            """,(sport,model_version_id,live_before,live_before))]
        batch = pool[:size_prio]
        remainder = pool[size_prio:]
        batch.extend(random.sample(remainder,min(len(remainder),size_recent)))
        random.shuffle(batch)
        return batch

    # Fetch slices directly from the ledger using the read helpers
    prioritized_slice = ledger.get_top_surprise(
        db_path=db_path, 
        k=size_prio, 
        since_iso=since_iso, 
        sport=sport,
        model_version_id=model_version_id  # Optional: could be used to filter by specific model version
    )
    
    # Draw anchors first and oversample the random slice so duplicate IDs
    # do not silently shrink the requested mix when enough examples exist.
    selected = {r["event_id"]:r for r in prioritized_slice}
    def add_unique(rows, limit):
        added = 0
        for row in rows:
            if added >= limit:
                break
            if row["event_id"] not in selected:
                selected[row["event_id"]] = row
                added += 1

    if size_hist:
        add_unique(ledger.get_historical_anchor_sample(
            db_path, size_hist+len(selected), historical_cutoff_iso, sport, model_version_id
        ), size_hist)
    if size_recent:
        add_unique(ledger.get_random_sample(
            db_path, size_recent+len(selected), since_iso, sport, model_version_id
        ), size_recent)
    unique_batch = selected.values()

    # Shuffle the final batch so the model doesn't learn in contiguous blocks 
    # of "all mistakes" followed by "all old games".
    final_list = list(unique_batch)
    random.shuffle(final_list)
    
    return final_list