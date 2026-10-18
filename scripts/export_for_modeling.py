"""Export train/valid/test CSV and fitted Time/Amount scalers for the modeling team.

Two versions with the same file names, one folder each:
  data/mlg-ulb/modeling/time_split/    chronological 60/20/20 (from data/mlg-ulb/splits)
  data/mlg-ulb/modeling/random_split/  random 60/20/20, stratified on Class

The CSV files keep the raw ULB columns (Time, V1-V28, Amount, Class): no scaling,
no SMOTE. The modeling code applies both. Scalers are fit on that version's train only.

Usage of a scaler (pass a DataFrame so the column names are checked):
    scaler = joblib.load("rob_scaler.joblib")
    df[["Time", "Amount"]] = scaler.transform(df[["Time", "Amount"]])
"""

from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/mlg-ulb/creditcard_with_id.csv"
SPLITS = ROOT / "data/mlg-ulb/splits"
OUTPUT = ROOT / "data/mlg-ulb/modeling"
FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
COLUMNS = [*FEATURES, "Class"]
SCALED = ["Time", "Amount"]
NAMES = {"train": "train", "validation": "valid", "test": "test"}
SEED = 42


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def time_split():
    parts = {}
    for split in NAMES:
        df = pd.read_csv(SPLITS / f"{split}.csv")
        ids = pd.read_csv(SPLITS / f"{split}_ids.csv")["record_id"]
        if not df["record_id"].equals(ids):
            raise ValueError(f"{split}: record_id differs from {split}_ids.csv")
        parts[split] = df
    return parts


def random_split(sizes):
    """Stratified random split with the same row counts as the time split."""
    df = pd.read_csv(SOURCE)
    rest, test = train_test_split(
        df, test_size=sizes["test"], stratify=df["Class"], random_state=SEED
    )
    train, valid = train_test_split(
        rest, test_size=sizes["validation"], stratify=rest["Class"], random_state=SEED
    )
    return {"train": train, "validation": valid, "test": test}


def repeated_rows(part, train, columns):
    """Rows of `part` whose values on `columns` also occur in train; returns (rows, fraud)."""
    keys = pd.MultiIndex.from_frame(train[columns].drop_duplicates())
    hit = pd.MultiIndex.from_frame(part[columns]).isin(keys)
    return int(hit.sum()), int(part.loc[hit, "Class"].sum())


def export(name, parts, description, total_rows):
    out = OUTPUT / name
    out.mkdir(parents=True, exist_ok=True)

    ids = [set(part["record_id"]) for part in parts.values()]
    if any(ids[i] & ids[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError(f"{name}: overlapping record IDs")
    if len(set.union(*ids)) != total_rows:
        raise ValueError(f"{name}: splits do not cover the source")

    files = {}
    for split, part in parts.items():
        if list(part.columns) != ["record_id", *COLUMNS]:
            raise ValueError(f"{name}/{split}: unexpected columns")
        values = part[COLUMNS].to_numpy(dtype=float)
        if not np.isfinite(values).all() or not part["Class"].isin([0, 1]).all():
            raise ValueError(f"{name}/{split}: non-finite value or invalid Class")
        path, id_path = out / f"{NAMES[split]}.csv", out / f"{NAMES[split]}_ids.csv"
        part[COLUMNS].to_csv(path, index=False)
        part[["record_id"]].to_csv(id_path, index=False)
        back = pd.read_csv(path)
        if list(back.columns) != COLUMNS or not np.array_equal(back.to_numpy(dtype=float), values):
            raise ValueError(f"{path}: content changed after writing")
        fraud = int(part["Class"].sum())
        files[path.name] = {
            "rows": len(part), "legitimate": len(part) - fraud, "fraud": fraud,
            "fraud_fraction": fraud / len(part),
            "time_min": float(part["Time"].min()), "time_max": float(part["Time"].max()),
            "sha256": sha256(path), "ids_file": id_path.name, "ids_sha256": sha256(id_path),
        }

    train = parts["train"]
    # Each scaler handles Time and Amount together, in that order. Scalers work column
    # by column, so this equals two separate fits. Fit on a DataFrame so the column
    # names are stored and a wrong column order is rejected at transform time.
    scalers = {"rob_scaler": RobustScaler(), "std_scaler": StandardScaler()}
    info = {}
    for key, scaler in scalers.items():
        scaler.fit(train[SCALED])
        path = out / f"{key}.joblib"
        joblib.dump(scaler, path)
        loaded = joblib.load(path)
        if list(loaded.feature_names_in_) != SCALED or not np.array_equal(
            loaded.transform(train[SCALED]), scaler.transform(train[SCALED])
        ):
            raise ValueError(f"{path}: reloaded scaler differs")
        center = scaler.center_ if key == "rob_scaler" else scaler.mean_
        info[key] = {
            "class": f"sklearn.preprocessing.{type(scaler).__name__}",
            "formula": "(x - center) / scale",
            "center": dict(zip(SCALED, center.tolist())),
            "scale": dict(zip(SCALED, scaler.scale_.tolist())),
            "sha256": sha256(path),
        }

    # Rows outside train that repeat a train row exactly. Not removed, only counted.
    repeats = {}
    for split in ("validation", "test"):
        with_time = repeated_rows(parts[split], train, FEATURES)
        without_time = repeated_rows(parts[split], train, FEATURES[1:])
        repeats[f"{NAMES[split]}.csv"] = {
            "same_30_features_as_a_train_row": {"rows": with_time[0], "fraud": with_time[1]},
            "same_V1_to_V28_and_Amount_as_a_train_row": {
                "rows": without_time[0], "fraud": without_time[1]
            },
        }

    manifest = {
        "version": name,
        "split": description,
        "columns": COLUMNS,
        "feature_columns": FEATURES,
        "csv_scaled": False,
        "csv_smote": False,
        "files": files,
        "scalers": {
            "input_columns_in_order": SCALED,
            "fit_on": "train.csv of this folder only",
            **info,
            "sklearn_version": sklearn.__version__,
            "joblib_version": joblib.__version__,
        },
        "rows_repeating_a_train_row": repeats,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main():
    by_time = time_split()
    sizes = {split: len(part) for split, part in by_time.items()}
    total = sum(sizes.values())
    by_random = random_split(sizes)
    if {split: len(part) for split, part in by_random.items()} != sizes:
        raise ValueError("random split sizes differ from the time split")

    results = [
        export("time_split", by_time,
               "chronological 60/20/20: sorted by Time then record_id, rows sharing a Time "
               "kept together (scripts/split_by_time.py)", total),
        export("random_split", by_random,
               f"random 60/20/20 with sklearn train_test_split, stratify=Class, "
               f"random_state={SEED}; row counts equal to time_split", total),
    ]
    for manifest in results:
        print(json.dumps({k: manifest[k] for k in ("version", "files", "scalers",
                                                   "rows_repeating_a_train_row")}, indent=2))


if __name__ == "__main__":
    main()
