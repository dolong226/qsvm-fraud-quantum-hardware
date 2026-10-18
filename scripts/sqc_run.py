"""Run encoded samples on a Quafu chip through SQCLab (quarkstudio), e.g. Baihua (156 qubits).

Circuits are written directly on physical qubits in the chip's native gates (RY, RZ, RX, CZ)
and sent with compile=False, so the qubit chain and the gate sequence are exactly ours.
The chain is a path in the chip's coupling graph chosen by beam search on the calibrated
CZ and single-qubit fidelities. Shots must be a multiple of 1024; SQCLab allows 1000
tasks per day per account.

Everything for one run lives in runs/sqc/<run>/ (config.json, chip_info.json, samples.csv,
tasks.jsonl, results.jsonl). Re-running submits only what is missing; --fetch collects.

Pilot, 30 qubits, one feature per qubit, 60 train rows:
  venv-quafu/Scripts/python scripts/sqc_run.py --run baihua30-pilot --qubits 30 --layers ry \
      --order auc --ry-equator --weight-power 2 --samples runs/samples/pilot60_v2.csv --bit-order --readout-cal 30
  venv-quafu/Scripts/python scripts/sqc_run.py --run baihua30-pilot --fetch
"""

from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import quark

from encoding import BASES, FEATURES, ROOT, angles, default_layers, fit_encoding, gate_ops
from quantum_kernel_team import QuantumKernel


def token():
    return Path(os.path.expanduser("~/.quafu/sqc_token")).read_text(encoding="utf-8").strip()


def best_chain(info, length, beam=400, missing_cz=0.97):
    """Path of `length` qubits maximising the product of CZ and single-qubit fidelities.
    Only calibrated qubits are used; a coupler without a calibrated CZ fidelity (Dongling
    publishes few) is assumed to have `missing_cz`."""
    qf = {q["index"]: q["fidelity"] for q in info["qubits_info"].values() if q["fidelity"] > 0}
    adj = {}
    for c in info["couplers_info"].values():
        a, b = c["qubits_index"]
        if a in qf and b in qf:
            w = -math.log(c["fidelity"] if c["fidelity"] > 0 else missing_cz)
            adj.setdefault(a, {})[b] = w
            adj.setdefault(b, {})[a] = w
    paths = [(-math.log(qf[s]), [s]) for s in adj]
    for _ in range(length - 1):
        grown = []
        for cost, path in paths:
            for nxt, w in adj[path[-1]].items():
                if nxt not in path:
                    grown.append((cost + w - math.log(qf[nxt]), path + [nxt]))
        grown.sort(key=lambda item: item[0])
        paths = grown[:beam]
        if not paths:
            raise ValueError(f"no path of {length} qubits")
    cost, path = paths[0]
    return path, math.exp(-cost)


def qasm(ops_list, chain, n_physical, n_measured):
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n_physical}];", f"creg c[{n_measured}];"]
    for op in ops_list:
        if op[0] == "cz":
            lines.append(f"cz q[{chain[op[1]]}],q[{chain[op[2]]}];")
        elif op[0] == "x":                                 # X is not a native gate: RX(pi)
            lines.append(f"rx({math.pi!r}) q[{chain[op[1]]}];")
        else:
            lines.append(f"{op[0]}({op[2]!r}) q[{chain[op[1]]}];")
    lines += [f"measure q[{chain[k]}] -> c[{k}];" for k in range(n_measured)]
    return "\n".join(lines) + "\n"


def setup(args, run_dir, task):
    path = run_dir / "config.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    info = task.backend(args.chip)
    layers = ([layer.split("-") for layer in args.layers.split("|")] if args.layers
              else default_layers(len(FEATURES) // args.qubits))
    chain, fid = best_chain(info, args.qubits)
    rows, cols = info["size"]
    config = {
        "platform": "SQCLab", "chip": args.chip, "n_physical": rows * cols, "chain": chain,
        "chain_fidelity_product": fid, "calibration_time": info["calibration_time"],
        "layers": layers, "entangle": not args.no_cz, "shots": args.shots, "split": args.split,
        "encoding": fit_encoding(ROOT / "data/mlg-ulb/modeling" / args.split / "train.csv", args.angle_scale,
                                 args.order, args.qubits, layers, args.ry_equator, args.weight_power),
        "created": datetime.now(timezone.utc).isoformat(),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "chip_info.json").write_text(json.dumps(info, default=str, indent=1), encoding="utf-8")
    path.write_text(json.dumps(config, indent=1), encoding="utf-8")
    return config


def encode(args, config, run_dir):
    path = run_dir / "samples.csv"
    if path.exists():
        return pd.read_csv(path)
    data_dir = ROOT / "data/mlg-ulb/modeling" / args.split
    wanted = pd.read_csv(ROOT / args.samples)
    frames = []
    for part in sorted(wanted["part"].unique()):
        df = pd.read_csv(data_dir / f"{part}.csv")
        df.insert(0, "record_id", pd.read_csv(data_dir / f"{part}_ids.csv")["record_id"])
        frames.append(df.assign(part=part))
    picked = wanted[["record_id", "part", "Class", "weight"]].merge(
        pd.concat(frames).drop(columns="Class"), on=["record_id", "part"], validate="1:1")
    theta = pd.DataFrame(angles(picked, config["encoding"]), columns=[f"theta_{i}" for i in range(len(FEATURES))])
    out = pd.concat([picked[["record_id", "part", "Class", "weight"]].reset_index(drop=True), theta], axis=1)
    out.to_csv(path, index=False)
    return out


def circuits(args, config, samples):
    chain, n = config["chain"], len(config["chain"])
    out = {}
    if args.bit_order:
        out["bit_order|Z"] = qasm([("x", 0)], chain, config["n_physical"], n)
    cols = [f"theta_{i}" for i in range(len(FEATURES))]
    for i, row in enumerate(samples.sample(frac=1, random_state=42).itertuples(index=False)):
        if args.readout_cal and i % args.readout_cal == 0:
            out[f"cal0_{i}|Z"] = qasm([], chain, config["n_physical"], n)
            out[f"cal1_{i}|Z"] = qasm([("x", k) for k in range(n)], chain, config["n_physical"], n)
        theta = [getattr(row, c) for c in cols]
        for basis in BASES:
            if config["entangle"] and config["layers"] in ([["ry", "rz"]], [["ry"]]):
                qk = QuantumKernel(n).locked_design(theta).add_basis(basis)   # team framework (lead's template)
                out[f"{row.record_id}|{basis}"] = qk.to_qasm(chain=chain, n_physical=config["n_physical"])
            else:
                ops = gate_ops(theta, n, basis, config["layers"], config["entangle"])
                out[f"{row.record_id}|{basis}"] = qasm(ops, chain, config["n_physical"], n)
    return out


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l] if path.exists() else []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--fetch", action="store_true", help="collect finished results instead of submitting")
    p.add_argument("--chip", default="Baihua")
    p.add_argument("--qubits", type=int, default=30)
    p.add_argument("--layers", help="e.g. 'ry' or 'ry-rz'; default: RY RZ pairs")
    p.add_argument("--no-cz", action="store_true")
    p.add_argument("--angle-scale", type=float, default=2.0)
    p.add_argument("--order", choices=["auc"])
    p.add_argument("--ry-equator", action="store_true")
    p.add_argument("--weight-power", type=float)
    p.add_argument("--split", default="time_split")
    p.add_argument("--samples")
    p.add_argument("--shots", type=int, default=4096)
    p.add_argument("--bit-order", action="store_true")
    p.add_argument("--readout-cal", type=int, default=0)
    p.add_argument("--max-tasks", type=int, default=900, help="stop submitting after this many in this call")
    args = p.parse_args()
    if args.shots % 1024:
        raise SystemExit("shots must be a multiple of 1024")

    run_dir = ROOT / "runs/sqc" / args.run
    task = quark.Task(token())
    if args.fetch:
        done = {r["key"] for r in read_jsonl(run_dir / "results.jsonl")}
        status = {}
        with (run_dir / "results.jsonl").open("a", encoding="utf-8") as out:
            for t in read_jsonl(run_dir / "tasks.jsonl"):
                if t["key"] in done:
                    status["Finished"] = status.get("Finished", 0) + 1
                    continue
                st = task.status(t["tid"])
                status[st] = status.get(st, 0) + 1
                if st in ("Finished", "Failed"):
                    res = task.result(t["tid"])
                    out.write(json.dumps({**t, "status": st, "result": res}, default=str) + "\n")
        print(datetime.now().strftime("%H:%M:%S"), status, "| queue", task.status())
        return

    config = setup(args, run_dir, task)
    samples = encode(args, config, run_dir)
    jobs = circuits(args, config, samples)
    log = run_dir / "tasks.jsonl"
    sent = {t["key"] for t in read_jsonl(log)}
    todo = [k for k in jobs if k not in sent][:args.max_tasks]
    print(f"{args.chip}: chain {config['chain']} (fidelity product {config['chain_fidelity_product']:.3f}), "
          f"{len(jobs)} circuits, sending {len(todo)}", flush=True)
    with log.open("a", encoding="utf-8") as f:
        for key in todo:
            tid = task.run({"chip": args.chip, "name": f"{args.run}-{key}", "circuit": jobs[key],
                            "shots": args.shots, "compile": False})
            if not isinstance(tid, int):
                raise SystemExit(f"{key}: submission refused: {tid}")
            f.write(json.dumps({"key": key, "tid": tid, "sent": datetime.now(timezone.utc).isoformat()}) + "\n")
            f.flush()
    print(f"sent {len(todo)} tasks", flush=True)


if __name__ == "__main__":
    main()
