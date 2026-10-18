from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "data/mlg-ulb/candidates"
OUT = ROOT / "data/mlg-ulb/subsets"
CONFIG = ROOT / "configs/pilot.json"


def main():
    sampling = json.loads(CONFIG.read_text(encoding="utf-8"))["sampling"]
    seeds = sampling["seeds"]
    sizes = sorted(sampling["train_sizes"])
    fraud_fraction = sampling["fraud_fraction"]
    assert sampling["replacement"] is False

    X = pd.read_csv(CAND / "train_X.csv")
    y = pd.read_csv(CAND / "train_y.csv")
    meta = pd.read_csv(CAND / "train_metadata.csv")
    assert len(X) == len(y) == len(meta)

    # Positional indices of each class in train (rows stay aligned across X, y, metadata).
    pos_fraud = np.flatnonzero(y["Class"].to_numpy() == 1)
    pos_legit = np.flatnonzero(y["Class"].to_numpy() == 0)

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": "data/mlg-ulb/candidates/train_*.csv",
        "rule": "per seed, one random permutation of each class (numpy default_rng(seed)); "
                "size n takes the first n*fraud_fraction fraud and n*(1-fraud_fraction) legit rows, "
                "so smaller sizes are nested inside larger ones; rows kept in train order",
        "replacement": False,
        "fraud_fraction": fraud_fraction,
        "train_rows": len(X),
        "train_fraud": int(len(pos_fraud)),
        "subsets": [],
    }

    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm_fraud = rng.permutation(pos_fraud)
        perm_legit = rng.permutation(pos_legit)
        for n in sizes:
            n_fraud = int(round(n * fraud_fraction))
            n_legit = n - n_fraud
            name = f"pilot_{n}_seed{seed}"
            if n_fraud > len(pos_fraud) or n_legit > len(pos_legit):
                manifest["subsets"].append({"name": name, "skipped": "not enough rows in a class"})
                continue
            pos = np.sort(np.concatenate([perm_fraud[:n_fraud], perm_legit[:n_legit]]))
            folder = OUT / name
            folder.mkdir(exist_ok=True)
            X.iloc[pos].to_csv(folder / "X.csv", index=False)
            y.iloc[pos].to_csv(folder / "y.csv", index=False)
            sub_meta = meta.iloc[pos]
            sub_meta.to_csv(folder / "metadata.csv", index=False)
            sub_meta[["record_id"]].to_csv(folder / "ids.csv", index=False)

            ids = sub_meta["record_id"].to_numpy()
            assert len(set(ids)) == n and int(y.iloc[pos]["Class"].sum()) == n_fraud
            manifest["subsets"].append({
                "name": name,
                "seed": seed,
                "rows": n,
                "fraud": n_fraud,
                "legit": n_legit,
                "ids_sha256": hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest(),
            })

    # Nesting check: smaller size is containfiled in larger size for the same seed.
    for seed in seeds:
        sets = [set(pd.read_csv(OUT / f"pilot_{n}_seed{seed}/ids.csv")["record_id"]) for n in sizes
                if (OUT / f"pilot_{n}_seed{seed}/ids.csv").exists()]
        for small, large in zip(sets, sets[1:]):
            assert small <= large

    (OUT / "subset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for s in manifest["subsets"]:
        print(s)


if __name__ == "__main__":
    main()
