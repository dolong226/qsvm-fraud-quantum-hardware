"""Run the encoded ULB samples on a Quantum Inspire chip (Tuna-17 by default) and collect results.

Quantum Inspire takes at most 5 circuits per batch job and 5 batch jobs in the queue per
user, so this script keeps the queue full: it submits batches, polls them, saves the
counts of finished ones, and submits the next. Stop it any time; running the same command
again resumes (unfinished batches are kept in jobs/*.qpy, finished circuits in results.jsonl).

Everything for one run lives in runs/qi/<run>/:
  config.json        chip, qubit chain, encoding, shots
  samples.csv        record_id, part, Class, weight and the 30 angles of every sample
  results.jsonl      one line per finished circuit (record_id, basis, counts)
  expectations.csv   record_id, part, Class, weight, X_k, Y_k, Z_k (raw, no readout correction)

With --readout-cal N, circuits cal0_i / cal1_i (all qubits in |0>, all in |1>) are sent
before every N-th sample, so readout errors can be corrected and drift followed over the run.

Pilot (1 fraud + 1 legitimate train row, plus the bit-order check):
  venv-qi/Scripts/python scripts/qi_run.py --run tuna17-pilot --fraud 1 --legit 1 --bit-order
Main run on the shared sample file:
  venv-qi/Scripts/python scripts/qi_run.py --run tuna17-main --samples runs/samples/time_split_seed42.csv \
      --bit-order --readout-cal 50
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import argparse
import asyncio
import json
import time
import warnings

import numpy as np
import pandas as pd
from compute_api_client import ApiClient, BatchJobsApi, BatchJobStatus, JobsApi
from compute_api_client.exceptions import ApiException
from qi2_shared.client import config as qi_config
from qiskit import QuantumCircuit, transpile
from qiskit_quantuminspire.qi_jobs import QIJob
from qiskit_quantuminspire.qi_provider import QIProvider

from encoding import BASES, FEATURES, ROOT, angles, default_layers, fit_encoding, gate_ops
from quantum_kernel_team import QuantumKernel

warnings.filterwarnings("ignore", message="Ignoring unknown native gate")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--backend", default="Tuna-17")
    p.add_argument("--qubits", type=int, default=10, help="chain length, must divide 30")
    p.add_argument("--layers", help="rotation layers, e.g. 'ry-rz' or 'ry-rz|ry'; default: RY RZ pairs")
    p.add_argument("--no-cz", action="store_true", help="no CZ between layers (product-state ablation)")
    p.add_argument("--angle-scale", type=float, default=1.0, help="theta = 2*arctan(z / angle_scale)")
    p.add_argument("--order", choices=["auc"], help="auc: strongest train features in the RY slots")
    p.add_argument("--ry-equator", action="store_true", help="RY angles pi/2 + arctan(z/s), median on the equator")
    p.add_argument("--weight-power", type=float, help="feature weights w_j = max(0.1, (strength_j / max) ** p)")
    p.add_argument("--chain", help="comma-separated physical qubits; default: first simple path found")
    p.add_argument("--split", default="time_split", choices=["time_split", "random_split"])
    p.add_argument("--samples", help="CSV from make_eval_samples.py (record_id, part, Class, weight)")
    p.add_argument("--fraud", type=int, default=0, help="pilot: fraud train rows to sample")
    p.add_argument("--legit", type=int, default=0, help="pilot: legitimate train rows to sample")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shots", type=int, default=4096)
    p.add_argument("--bit-order", action="store_true", help="also run the bit-order check circuit")
    p.add_argument("--readout-cal", type=int, default=0,
                   help="insert all-|0> and all-|1> readout calibration circuits every N samples")
    p.add_argument("--poll", type=int, default=20, help="seconds between status checks")
    p.add_argument("--submit-for", type=float,
                   help="hours: after this, submit no new batches, wait for the ones in the queue, then stop "
                        "(0 = only collect the batches already in the queue)")
    p.add_argument("--reverse", action="store_true",
                   help="submit the circuits in reverse order (a second account measuring the same samples "
                        "from the other end)")
    return p.parse_args()


def find_chain(edges, length):
    adj = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    def extend(path):
        if len(path) == length:
            return path
        for nxt in sorted(adj[path[-1]]):
            if nxt not in path:
                found = extend(path + [nxt])
                if found:
                    return found
        return None

    for start in sorted(adj):
        found = extend([start])
        if found:
            return found
    raise ValueError(f"no simple path of {length} qubits")


def setup_run(args, run_dir, backend):
    config_path = run_dir / "config.json"
    if config_path.exists():
        return json.loads(config_path.read_text(encoding="utf-8"))
    edges = sorted({tuple(sorted(e)) for e in backend.coupling_map.get_edges()})
    chain = [int(q) for q in args.chain.split(",")] if args.chain else find_chain(edges, args.qubits)
    layers = ([layer.split("-") for layer in args.layers.split("|")] if args.layers
              else default_layers(len(FEATURES) // len(chain)))
    if any(tuple(sorted(e)) not in edges for e in zip(chain, chain[1:])):
        raise ValueError(f"chain {chain} is not a path on {args.backend}")
    config = {
        "backend": args.backend,
        "n_physical": backend.num_qubits,
        "coupling": edges,
        "chain": chain,
        "layers": layers,
        "entangle": not args.no_cz,
        "shots": args.shots,
        "split": args.split,
        "encoding": fit_encoding(ROOT / "data/mlg-ulb/modeling" / args.split / "train.csv",
                                 args.angle_scale, args.order, len(chain), layers, args.ry_equator,
                                 args.weight_power),
        "created": datetime.now(timezone.utc).isoformat(),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=1), encoding="utf-8")
    return config


def pick_samples(args, config, run_dir):
    """samples.csv of the run; a --samples file with new rows extends it (same encoding)."""
    path = run_dir / "samples.csv"
    if path.exists():
        old = pd.read_csv(path)
        if not args.samples:
            return old
        wanted = pd.read_csv(ROOT / args.samples)
        new = wanted[~wanted["record_id"].isin(old["record_id"])]
        if new.empty:
            return old
        added = encode_rows(new, args.split, config)
        out = pd.concat([old, added], ignore_index=True)
        out.to_csv(path, index=False)
        print(f"extended samples.csv by {len(added)} rows", flush=True)
        return out
    if args.samples:
        out = encode_rows(pd.read_csv(ROOT / args.samples), args.split, config)
    else:
        train = read_parts(args.split, ["train"])
        picked = pd.concat([
            train[train["Class"] == 1].sample(args.fraud, random_state=args.seed),
            train[train["Class"] == 0].sample(args.legit, random_state=args.seed),
        ]).assign(weight=1.0)
        out = encode_rows(picked[["record_id", "part", "Class", "weight"]], args.split, config)
    out.to_csv(path, index=False)
    return out


def read_parts(split, parts):
    data_dir = ROOT / "data/mlg-ulb/modeling" / split
    frames = []
    for part in parts:
        df = pd.read_csv(data_dir / f"{part}.csv")
        df.insert(0, "record_id", pd.read_csv(data_dir / f"{part}_ids.csv")["record_id"])
        frames.append(df.assign(part=part))
    return pd.concat(frames, ignore_index=True)


def encode_rows(wanted, split, config):
    """wanted: record_id, part, Class, weight -> same columns plus the 30 angles."""
    data = read_parts(split, sorted(wanted["part"].unique()))
    picked = wanted[["record_id", "part", "Class", "weight"]].merge(
        data.drop(columns="Class"), on=["record_id", "part"], validate="1:1")
    theta = pd.DataFrame(angles(picked, config["encoding"]), columns=[f"theta_{i}" for i in range(30)])
    return pd.concat([picked[["record_id", "part", "Class", "weight"]].reset_index(drop=True), theta], axis=1)


def logical_circuit(ops, n, name):
    qc = QuantumCircuit(n, n, name=name)
    for op in ops:
        if op[0] == "cz":
            qc.cz(op[1], op[2])
        else:
            getattr(qc, op[0])(op[2], op[1])
    qc.measure(range(n), range(n))
    return qc


def all_circuits(args, config, samples):
    n = len(config["chain"])
    circuits = {}
    if args.bit_order:
        qc = QuantumCircuit(n, n, name="bit_order|Z")
        qc.x(0)
        qc.measure(range(n), range(n))
        circuits["bit_order|Z"] = qc
    theta_cols = [f"theta_{i}" for i in range(30)]
    # random order, so chip drift over the run cannot line up with the class or the part
    shuffled = samples.sample(frac=1, random_state=args.seed)
    for i, row in enumerate(shuffled.itertuples(index=False)):
        if args.readout_cal and i % args.readout_cal == 0:
            for state in (0, 1):
                key = f"cal{state}_{i}|Z"
                qc = QuantumCircuit(n, n, name=key)
                if state:
                    qc.x(range(n))
                qc.measure(range(n), range(n))
                circuits[key] = qc
        theta = [getattr(row, c) for c in theta_cols]
        for basis in BASES:
            key = f"{row.record_id}|{basis}"
            circuits[key] = data_circuit(theta, n, basis, config, key)
    return circuits


def brickwork_inputs(theta, config):
    """Inputs of the lead's brickwork ZZ from the encoded angles: x = c * (pi/2 + arctan(u/s)), where
    arctan(u/s) = theta - pi/2 on RY-equator slots and theta / 2 elsewhere (scripts/lead_brickwork.py)."""
    slots = set(config["encoding"].get("ry_equator_slots") or [])
    t = np.array([theta[i] - np.pi / 2 if i in slots else theta[i] / 2 for i in range(len(theta))])
    return config["bandwidth"] * (np.pi / 2 + t)


def data_circuit(theta, n, basis, config, key):
    """The locked family comes from the team framework (quantum_kernel_team.QuantumKernel, the lead's
    template), exported as OpenQASM; older exploratory designs keep encoding.gate_ops.
    config["design"] == "brickwork_zz" (16 qubits, config["bandwidth"] = c) runs the lead's brickwork."""
    layers, entangle = config.get("layers"), config.get("entangle", True)
    if config.get("design") == "brickwork_zz":
        qk = QuantumKernel(n).brickwork_zz(brickwork_inputs(theta, config)).add_basis(basis)
        qc = QuantumCircuit.from_qasm_str(qk.to_qasm())
        qc.name = key
        return qc
    if entangle and layers in ([["ry", "rz"]], [["ry"]]):
        qc = QuantumCircuit.from_qasm_str(QuantumKernel(n).locked_design(theta).add_basis(basis).to_qasm())
        qc.name = key
        return qc
    return logical_circuit(gate_ops(theta, n, basis, layers, entangle), n, key)


def to_chip(qc, backend, chain):
    out = transpile(qc, backend=backend, initial_layout=chain, optimization_level=0, seed_transpiler=0)
    ops = qc.count_ops()
    want = ops.get("cz", 0) + ops.get("cx", 0)                 # each CX becomes one CZ on the chip
    if out.count_ops().get("cz", 0) != want:
        raise RuntimeError(f"{qc.name}: transpiler changed the CZ count, chain is not respected")
    return out


def read_results(path):
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {r["key"]: r for r in rows}


def collect(job, path, results_path):
    result = job.result(wait_for_results=False)
    with results_path.open("a", encoding="utf-8") as out:
        for exp in result.results:
            key = exp.header["name"] if isinstance(exp.header, dict) else exp.header.name
            ok = exp.success and exp.shots
            counts = result.get_counts(key) if ok else {}
            record_id, basis = key.split("|")
            out.write(json.dumps({
                "key": key, "record_id": record_id, "basis": basis, "ok": bool(ok),
                "counts": counts, "batch_job_id": job.batch_job_id,
                "fetched": datetime.now(timezone.utc).isoformat(),
            }) + "\n")
    path.unlink()


def expectations(run_dir, samples, n):
    """<P_k> = 1 - 2 P(bit k = 1). Qiskit bitstrings put classical bit 0 on the right."""
    results = {k: r for k, r in read_results(run_dir / "results.jsonl").items() if r["ok"]}
    check = results.get("bit_order|Z")
    if check:
        top = max(check["counts"], key=check["counts"].get)
        if top != "0" * (n - 1) + "1":
            raise RuntimeError(f"bit-order check gave {top}, expected cbit 0 on the right")
    rows = []
    for s in samples.itertuples(index=False):
        row = {"record_id": s.record_id, "part": s.part, "Class": s.Class, "weight": s.weight}
        for basis in BASES:
            r = results.get(f"{s.record_id}|{basis}")
            if r is None:
                break
            shots = sum(r["counts"].values())
            for k in range(n):
                ones = sum(c for bits, c in r["counts"].items() if bits[-1 - k] == "1")
                row[f"{basis}_{k}"] = 1 - 2 * ones / shots
        else:
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(run_dir / "expectations.csv", index=False)
    return out


def main():
    args = parse_args()
    run_dir = ROOT / "runs/qi" / args.run
    provider = QIProvider()
    backend = provider.get_backend(args.backend)
    config = setup_run(args, run_dir, backend)
    samples = pick_samples(args, config, run_dir)
    circuits = all_circuits(args, config, samples)
    if args.reverse:
        first = {k: v for k, v in circuits.items() if k == "bit_order|Z"}
        circuits = first | dict(reversed([(k, v) for k, v in circuits.items() if k not in first]))
    clear_stuck_batches()
    jobs_dir = run_dir / "jobs"
    jobs_dir.mkdir(exist_ok=True)
    results_path = run_dir / "results.jsonl"
    limits = backend.get_backend_type()
    per_batch, queue_limit = limits.max_jobs_per_batch_job, limits.batchjobs_per_queue_limit
    print(f"{args.backend} ({backend.status.value}): chain {config['chain']}, {len(circuits)} circuits, "
          f"{per_batch} per batch, {queue_limit} batches in queue", flush=True)

    pending = {p: QIJob.deserialize(provider, p) for p in sorted(jobs_dir.glob("*.qpy"))}
    stop_at = None if args.submit_for is None else time.time() + 3600 * args.submit_for
    while True:
        submit = stop_at is None or time.time() < stop_at
        try:
            todo = poll_and_submit(pending, circuits, backend, config, jobs_dir, results_path,
                                   per_batch, queue_limit, submit)
        except (OSError, RuntimeError, ApiException, asyncio.TimeoutError) as error:
            # network hiccups and API errors: keep what is saved, try again next round
            print(f"{datetime.now():%H:%M:%S} {type(error).__name__}: {error}; retrying", flush=True)
            time.sleep(args.poll)
            continue
        if not pending and (not todo or not submit):
            break
        time.sleep(args.poll)
    if todo:
        print(f"{datetime.now():%H:%M:%S} stopped submitting (--submit-for); {len(todo)} circuits not sent, "
              "every batch in the queue was collected", flush=True)

    exp = expectations(run_dir, samples, len(config["chain"]))
    print(f"expectations.csv: {len(exp)} samples")


def clear_stuck_batches(min_age=timedelta(minutes=10)):
    """A run killed between creating a batch job and enqueueing it leaves an empty PLANNED batch, and the
    server counts it toward the 5-batch queue limit (three of them cut this account to 2 batches on 19/10).
    Enqueue the empty ones so the server closes them; only report ones that hold circuits."""
    async def run():
        async with ApiClient(qi_config()) as api:
            batches = BatchJobsApi(api)
            page = await batches.read_batch_jobs_batch_jobs_get(status=BatchJobStatus.PLANNED, size=100)
            for b in page.items:
                if datetime.now(timezone.utc) - b.created_on < min_age:
                    continue   # may be a batch another run is creating right now
                if (await JobsApi(api).read_jobs_jobs_get(batch_job_id=b.id, size=1)).items:
                    print(f"planned batch {b.id} holds circuits and was never queued; check it on the website",
                          flush=True)
                    continue
                await batches.enqueue_batch_job_batch_jobs_id_enqueue_patch(b.id)
                print(f"empty planned batch {b.id} (created {b.created_on:%d/%m %H:%M} UTC) queued so the "
                      "server closes it", flush=True)
    try:
        asyncio.run(run())
    except (OSError, ApiException, asyncio.TimeoutError) as error:
        print(f"could not check for stuck batches: {type(error).__name__}", flush=True)


def poll_and_submit(pending, circuits, backend, config, jobs_dir, results_path, per_batch, queue_limit, submit=True):
    """Collect finished batches, top the queue up (unless submit is False), return the circuits not yet submitted."""
    for path, job in list(pending.items()):
        if job.done():
            collect(job, path, results_path)
            del pending[path]
    done = read_results(results_path)
    in_flight = {d.circuit.name for job in pending.values() for d in job.circuits_run_data}
    todo = [k for k in circuits if k not in done and k not in in_flight]
    while submit and todo and len(pending) < queue_limit:
        batch, todo = todo[:per_batch], todo[per_batch:]
        job = backend.run([to_chip(circuits[k], backend, config["chain"]) for k in batch], shots=config["shots"])
        path = jobs_dir / f"{job.batch_job_id}.qpy"
        job.serialize(path)
        pending[path] = job
    failed = sum(1 for r in done.values() if not r["ok"])
    print(f"{datetime.now():%H:%M:%S} done {len(done)}/{len(circuits)} (failed {failed}), "
          f"batches in queue {len(pending)}", flush=True)
    return todo


if __name__ == "__main__":
    main()
