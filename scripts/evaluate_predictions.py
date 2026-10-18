"""Evaluate saved fraud scores for a batch, without training or estimating ROI.

Input: record_id,y_true,y_score. Higher scores mean greater fraud suspicion.
AP groups equal scores at the same threshold; top-k uses a fixed ID-based tie key.
Only Python's standard library is required.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Prediction:
    record_id: str
    y_true: int
    y_score: float


def validate(rows: list[Prediction]) -> None:
    if not rows:
        raise ValueError("Prediction file must contain at least one record.")
    seen = set()
    for row in rows:
        if not isinstance(row.record_id, str) or not row.record_id.strip():
            raise ValueError("Every record needs a nonempty record_id.")
        if row.record_id in seen:
            raise ValueError(f"Duplicate record_id: {row.record_id!r}")
        seen.add(row.record_id)
        if row.y_true not in (0, 1):
            raise ValueError(f"Label must be 0 or 1 for {row.record_id!r}.")
        if not math.isfinite(row.y_score):
            raise ValueError(f"Score must be finite for {row.record_id!r}.")


def read_predictions(path: Path) -> list[Prediction]:
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"record_id", "y_true", "y_score"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Required CSV columns: record_id,y_true,y_score")
        for line, record in enumerate(reader, start=2):
            try:
                label = record["y_true"].strip()
                if label not in ("0", "1"):
                    raise ValueError("y_true must be 0 or 1")
                rows.append(Prediction(
                    record["record_id"].strip(), int(label), float(record["y_score"])
                ))
            except (ValueError, AttributeError, TypeError) as error:
                raise ValueError(f"Invalid CSV record at line {line}: {error}") from error
    validate(rows)
    return rows


def evaluate(rows: list[Prediction], max_alerts: int, tie_seed: int = 2026) -> dict:
    validate(rows)
    n = len(rows)
    if isinstance(max_alerts, bool) or not isinstance(max_alerts, int) or not 0 <= max_alerts <= n:
        raise ValueError(f"max_alerts must be an integer between 0 and {n}.")

    def tie_key(row: Prediction) -> tuple:
        encoded = json.dumps([tie_seed, row.record_id], ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(encoded).digest(), row.record_id

    ranked = sorted(rows, key=lambda row: (-row.y_score, *tie_key(row)))
    positives = sum(row.y_true for row in ranked)
    negatives = n - positives

    # Non-interpolated AP: sum(delta_recall * precision) over score thresholds.
    cumulative_tp = cumulative_count = 0
    ap_terms = []
    for _, group in groupby(ranked, key=lambda row: row.y_score):
        group_count = group_tp = 0
        for row in group:
            group_count += 1
            group_tp += row.y_true
        cumulative_count += group_count
        cumulative_tp += group_tp
        if positives:
            ap_terms.append((group_tp / positives) * (cumulative_tp / cumulative_count))

    selected = ranked[:max_alerts]
    tp = sum(row.y_true for row in selected)
    fp = max_alerts - tp
    fn = positives - tp
    tn = negatives - fp
    boundary_tie = 0 < max_alerts < n and ranked[max_alerts - 1].y_score == ranked[max_alerts].y_score
    cohort = sorted((row.record_id, row.y_true) for row in rows)
    fingerprint = hashlib.sha256(
        json.dumps(cohort, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    notes = ["Batch top-k evaluation; not a realtime threshold or financial return."]
    if positives < 30:
        notes.append("Fewer than 30 fraud labels: results are exploratory, with high uncertainty.")
    if boundary_tie:
        notes.append("Equal scores straddle the alert boundary; selection uses the fixed tie key.")
    return {
        "schema_version": 1,
        "cohort_sha256": fingerprint,
        "records": n,
        "fraud_records": positives,
        "fraud_rate": positives / n,
        "average_precision": math.fsum(ap_terms) if positives else None,
        "alerts": max_alerts,
        "alert_rate": max_alerts / n,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "recall": tp / positives if positives else None,
        "precision": tp / max_alerts if max_alerts else None,
        "false_positive_rate": fp / negatives if negatives else None,
        "tie_seed": tie_seed,
        "tie_method": "sha256(JSON([seed,record_id])) ascending, then record_id",
        "boundary_has_equal_scores": boundary_tie,
        "selected_record_ids": [row.record_id for row in selected],
        "notes": notes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--max-alerts", type=int, required=True,
                        help="Fixed number of records to flag; choose before evaluating test.")
    parser.add_argument("--tie-seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, help="Optional JSON report path.")
    args = parser.parse_args()
    try:
        report = evaluate(read_predictions(args.predictions), args.max_alerts, args.tie_seed)
        report["input_sha256"] = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
        rendered = json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
