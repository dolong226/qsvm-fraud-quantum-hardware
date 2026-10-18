"""Collect finished Quafu tasks of a run and turn them into single-qubit expectations.

Reads runs/quafu/<run>/tasks.jsonl, writes:
  results.jsonl      one line per finished task (status, counts, openqasm the chip ran)
  expectations.csv   record_id, part, Class, X_k, Y_k, Z_k for every sample with all 3 bases done

The bit-order task (rx(pi) on the first chain qubit) decides which character of the
returned bitstring is classical bit 0; expectations wait until it has finished.

  venv-quafu/Scripts/python scripts/quafu_fetch.py --run p5-pilot
  venv-quafu/Scripts/python scripts/quafu_fetch.py --run p5-pilot --watch 300
"""

from datetime import datetime, timezone
import argparse
import json
import time

import pandas as pd
from quafu import Task, User
from quafu.exceptions.quafu_error import ServerError

from quafu_circuit import BASES, ROOT

FINAL = {"Completed", "Canceled", "Failed"}


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def fetch(task, run_dir):
    tasks = read_jsonl(run_dir / "tasks.jsonl")
    results_path = run_dir / "results.jsonl"
    finished = {r["task_id"] for r in read_jsonl(results_path)}
    status = {}
    with results_path.open("a", encoding="utf-8") as out:
        for t in tasks:
            if t["task_id"] in finished:
                status["Completed"] = status.get("Completed", 0) + 1
                continue
            res = task.retrieve(t["task_id"])
            status[res.task_status] = status.get(res.task_status, 0) + 1
            if res.task_status in FINAL:
                out.write(json.dumps({
                    **t, "status": res.task_status, "counts": dict(res.counts),
                    "openqasm": res.transpiled_openqasm,
                    "fetched": datetime.now(timezone.utc).isoformat(),
                }) + "\n")
    return len(tasks), status


def cbit0_position(results):
    """Index in the bitstring of classical bit 0, from the bit-order task."""
    for r in results:
        if r["record_id"] == "bit_order" and r["status"] == "Completed":
            top = max(r["counts"], key=r["counts"].get)
            if top.count("1") != 1:
                raise ValueError(f"bit-order task gave {top}, expected a single 1")
            return top.index("1"), len(top)
    return None


def expectations(run_dir):
    results = [r for r in read_jsonl(run_dir / "results.jsonl") if r["status"] == "Completed"]
    order = cbit0_position(results)
    if order is None:
        return None
    pos0, width = order
    # cbit k sits at pos0 + k when bit 0 is leftmost, at pos0 - k when it is rightmost
    step = 1 if pos0 == 0 else -1
    by_sample = {}
    for r in results:
        if r["record_id"] == "bit_order":
            continue
        shots = sum(r["counts"].values())
        values = []
        for k in range(width):
            ones = sum(c for bits, c in r["counts"].items() if bits[pos0 + step * k] == "1")
            values.append(1 - 2 * ones / shots)
        by_sample.setdefault(r["record_id"], {})[r["basis"]] = values
    samples = pd.read_csv(run_dir / "samples.csv")[["record_id", "part", "Class"]]
    rows = []
    for record_id, bases in by_sample.items():
        if set(bases) != set(BASES):
            continue
        row = {"record_id": record_id}
        for b in BASES:
            row.update({f"{b}_{k}": v for k, v in enumerate(bases[b])})
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    out = samples.merge(pd.DataFrame(rows), on="record_id")
    out.to_csv(run_dir / "expectations.csv", index=False)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--watch", type=int, default=0, help="poll every N seconds until all tasks finish")
    args = p.parse_args()
    run_dir = ROOT / "runs/quafu" / args.run
    backend_name = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["backend"]
    while True:
        try:
            total, status = fetch(Task(), run_dir)
            queue = User().get_available_backends(print_info=False)[backend_name].task_in_queue
        except ServerError as error:
            if not args.watch:
                raise
            print(f"{datetime.now():%H:%M:%S} {error}; retrying", flush=True)
            time.sleep(args.watch)
            continue
        print(f"{datetime.now():%H:%M:%S} {total} tasks: {status}; {backend_name} queue {queue}", flush=True)
        done = sum(v for k, v in status.items() if k in FINAL)
        if not args.watch or done == total:
            break
        time.sleep(args.watch)
    exp = expectations(run_dir)
    if exp is None:
        print("bit-order task not finished yet; no expectations")
    else:
        print(f"expectations.csv: {len(exp)} samples")


if __name__ == "__main__":
    main()
