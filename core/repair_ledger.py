"""Repair only matched historical backfills, preserving the original database."""
import argparse
import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "data" / "omni_pundit.db"


def repair(db=DEFAULT):
    db = Path(db).resolve(strict=True)
    with closing(sqlite3.connect(db, timeout=30)) as con:
        con.create_function("loss", 1, lambda p: -math.log(max(1e-9, float(p))))
        con.execute("BEGIN IMMEDIATE")
        con.execute("""
            CREATE TEMP TABLE repairs AS
            SELECT l.id, b.date AS played,
                   CASE target_result WHEN -1 THEN 'black' WHEN 0 THEN 'draw' WHEN 1 THEN 'white' END AS outcome,
                   loss(json_extract(predicted_probs,'$[' || (target_result+1) || ']')) AS score
            FROM predictions_ledger l JOIN baseline_features b ON l.event_id=b.game_id
            WHERE l.sport='chess' AND l.model_version_id IN ('baseline_v2','eco_v3','momentum_v3')
              AND l.predicted_at=b.date AND date(b.date)=b.date AND b.target_result IN (-1,0,1)
              AND json(class_labels)='["black","draw","white"]'
              AND (l.resolved_at IS NOT b.date OR l.actual_outcome IS NULL OR l.surprise_score IS NULL)
        """)
        count = con.execute("SELECT count(*) FROM repairs").fetchone()[0]
        test = con.execute("""SELECT count(*) FROM model_registry WHERE model_version_id='meta_wide_deep_v3_test'
                            AND sport='chess' AND layer='meta' AND is_champion=1""").fetchone()[0]
        if not count and not test:
            return {"updated":0,"demoted":0}
        conflict = con.execute("""SELECT count(*) FROM repairs JOIN predictions_ledger USING(id)
                                  WHERE actual_outcome IS NOT NULL AND actual_outcome!=outcome""").fetchone()[0]
        if conflict:
            raise ValueError(f"{conflict} historical results disagree with their labels")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        backup = db.with_name(f"{db.stem}.before-repair-{stamp}.db")
        with closing(sqlite3.connect(db)) as src, closing(sqlite3.connect(backup)) as dest:
            src.backup(dest)
            if dest.execute("PRAGMA quick_check").fetchone()!=("ok",):
                raise ValueError("Backup verification failed")
        con.execute("""
            UPDATE predictions_ledger AS l SET resolved_at=r.played, actual_outcome=r.outcome,
                surprise_score=coalesce(l.surprise_score,r.score)
            FROM repairs r WHERE l.id=r.id
        """)
        con.execute("""UPDATE model_registry SET is_champion=0 WHERE model_version_id='meta_wide_deep_v3_test'
                       AND layer='meta' AND sport='chess' AND is_champion=1""")
        con.commit()
        return {"updated":count,"demoted":test,"backup":str(backup)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path",default=DEFAULT)
    print(json.dumps(repair(parser.parse_args().db_path)))
