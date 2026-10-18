"""Send encoded ULB samples to a Quafu chip, three circuits (X, Y, Z bases) per sample.

Everything for one run lives in runs/quafu/<run>/:
  config.json   chip, calibration time, qubit chain, encoding, shots
  samples.csv   record_id, Class and the 30 angles of every sample sent
  tasks.jsonl   one line per submitted circuit (record_id, basis, task_id)

Re-running the same command resumes: circuits already in tasks.jsonl are skipped.

Pilot on ScQ-P5 (1 fraud + 1 legitimate train row, plus the bit-order check):
  venv-quafu/Scripts/python scripts/quafu_submit.py --run p5-pilot --fraud 1 --legit 1 --bit-order
Baihua, once the account has access:
  ... --backend Baihua --qubits 10
"""

from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import time

import pandas as pd
from quafu import Task, User

from quafu_circuit import (
    BASES, ROOT, angles, best_chain, bit_order_circuit, build_circuit, fit_encoding,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--split", default="time_split", choices=["time_split", "random_split"])
    p.add_argument("--part", default="train", choices=["train", "valid", "test"])
    p.add_argument("--fraud", type=int, default=0, help="fraud rows to sample")
    p.add_argument("--legit", type=int, default=0, help="legitimate rows to sample")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="ScQ-P5")
    p.add_argument("--qubits", type=int, default=5, help="chain length, must divide 30")
    p.add_argument("--shots", type=int, default=1000)
    p.add_argument("--bit-order", action="store_true", help="also send the bit-order check circuit")
    p.add_argument("--dry-run", action="store_true", help="build circuits and print one, send nothing")
    return p.parse_args()


def setup_run(args, run_dir):
    config_path = run_dir / "config.json"
    if config_path.exists():
        return json.loads(config_path.read_text(encoding="utf-8"))
    user = User()
    backend = user.get_available_backends(print_info=False)[args.backend]
    if backend.status != "Online":
        raise SystemExit(f"{args.backend} is {backend.status}")
    chip = backend.get_chip_info(user)
    full = chip["full_info"]
    names, fidelity = best_chain(full, args.qubits)
    index = {name: int(i) for i, name in chip["mapping"].items()}
    data_dir = ROOT / "data/mlg-ulb/modeling" / args.split
    config = {
        "backend": args.backend,
        "system_id": backend.system_id,
        "n_physical": backend.qubit_num,
        "calibration_time": full["calibration_time"],
        "chain_names": names,
        "chain": [index[n] for n in names],
        "chain_fidelity_product": fidelity,
        "shots": args.shots,
        "split": args.split,
        "encoding": fit_encoding(data_dir / "train.csv"),
        "created": datetime.now(timezone.utc).isoformat(),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "chip_info.json").write_text(json.dumps(chip, default=str, indent=1), encoding="utf-8")
    config_path.write_text(json.dumps(config, indent=1), encoding="utf-8")
    return config


def pick_samples(args, config, run_dir):
    data_dir = ROOT / "data/mlg-ulb/modeling" / args.split
    df = pd.read_csv(data_dir / f"{args.part}.csv")
    df.insert(0, "record_id", pd.read_csv(data_dir / f"{args.part}_ids.csv")["record_id"])
    picked = pd.concat([
        df[df["Class"] == 1].sample(args.fraud, random_state=args.seed),
        df[df["Class"] == 0].sample(args.legit, random_state=args.seed),
    ])
    theta = pd.DataFrame(angles(picked, config["encoding"]), columns=[f"theta_{i}" for i in range(30)])
    out = pd.concat([picked[["record_id", "Class"]].reset_index(drop=True), theta], axis=1)
    out.insert(1, "part", args.part)
    path = run_dir / "samples.csv"
    if path.exists():
        old = pd.read_csv(path)
        out = pd.concat([old, out[~out["record_id"].isin(old["record_id"])]], ignore_index=True)
    out.to_csv(path, index=False)
    return out


def main():
    args = parse_args()
    run_dir = ROOT / "runs/quafu" / args.run
    config = setup_run(args, run_dir)
    samples = pick_samples(args, config, run_dir)
    chain, n_phys = config["chain"], config["n_physical"]

    jobs = []
    if args.bit_order:
        jobs.append(("bit_order", "Z", bit_order_circuit(chain, n_phys)))
    theta_cols = [f"theta_{i}" for i in range(30)]
    for row in samples.itertuples(index=False):
        theta = [getattr(row, c) for c in theta_cols]
        for basis in BASES:
            jobs.append((int(row.record_id), basis, build_circuit(theta, basis, chain, n_phys)))

    log_path = run_dir / "tasks.jsonl"
    done = set()
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done.add((rec["record_id"], rec["basis"]))
    jobs = [j for j in jobs if (j[0], j[1]) not in done]
    print(f"{args.backend}: chain {config['chain_names']} (fidelity product {config['chain_fidelity_product']:.3f}), "
          f"calibration {config['calibration_time']}; {len(jobs)} circuits to send")

    if args.dry_run:
        if jobs:
            jobs[-1][2].to_openqasm()
            print(jobs[-1][2].openqasm)
        return

    task = Task()
    task.config(backend=args.backend, shots=config["shots"], compile=False)
    # pyquafu 0.4.5 splits the server's JSON gate list on commas, leaving '[ "cx"' etc.
    task.backend._valid_gates = [g.strip(' []"\'').lower() for g in task.backend.get_valid_gates()]
    with log_path.open("a", encoding="utf-8") as log:
        for record_id, basis, qc in jobs:
            res = task.send(qc, name=f"{args.run}-{record_id}-{basis}", group=args.run, wait=False)
            log.write(json.dumps({
                "record_id": record_id, "basis": basis, "task_id": res.taskid,
                "status": res.task_status, "sent": datetime.now(timezone.utc).isoformat(),
            }) + "\n")
            log.flush()
            print(record_id, basis, res.taskid, res.task_status)
            time.sleep(0.5)


if __name__ == "__main__":
    main()
