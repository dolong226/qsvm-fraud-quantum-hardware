"""Fix the rows that go to the quantum chips, so quantum and classical runs use the same ones.

Every class of a part is put in one random order (seed); a subset is always a prefix of
that order, so small subsets sit inside the large ones (learning curves reuse chip data)
and the rank column says where a row sits.

v1 (first runs): train 128 fraud + 384 legitimate, valid 57 fraud + 443 legitimate.
v2 (default):
  train  all 360 fraud + 1080 legitimate rows of train.csv. The 512 v1 train rows are the
         first 128 / 384 of these orders, so they are inside v2.
  test   all 75 fraud + 1500 legitimate rows of test.csv; a legitimate row gets weight
         (legitimate rows in test.csv) / 1500, so weighted metrics estimate the full test set.
  valid  not sampled: designs are compared noiselessly on the whole valid.csv.

Output: runs/samples/<split>_seed<seed>[_v2].csv with record_id, part, Class, rank, weight.

  python scripts/make_eval_samples.py            # v2
  python scripts/make_eval_samples.py --v1
"""

from pathlib import Path
import argparse

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def read_part(split, part):
    data_dir = ROOT / "data/mlg-ulb/modeling" / split
    df = pd.read_csv(data_dir / f"{part}.csv", usecols=["Class"])
    df.insert(0, "record_id", pd.read_csv(data_dir / f"{part}_ids.csv")["record_id"])
    return df


def ordered(df, label, seed):
    rows = df[df["Class"] == label].sample(frac=1, random_state=seed)
    return rows.assign(rank=range(len(rows)))


def take(df, part, seed, fraud, legit):
    """First `fraud` / `legit` rows of each class order; None takes the whole class."""
    f, l = ordered(df, 1, seed), ordered(df, 0, seed)
    f = f if fraud is None else f.head(fraud)
    l_all = len(l)
    l = l if legit is None else l.head(legit)
    return pd.concat([f.assign(weight=1.0), l.assign(weight=l_all / len(l))]).assign(part=part)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="time_split", choices=["time_split", "random_split"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--v1", action="store_true")
    p.add_argument("--train-legit", type=int, default=1080, help="v2: legitimate train rows (2160 for the locked run)")
    args = p.parse_args()

    train = read_part(args.split, "train")
    if args.v1:
        parts = [take(train, "train", args.seed, 128, 384).assign(weight=1.0),
                 take(read_part(args.split, "valid"), "valid", args.seed, None, 443)]
        name = f"{args.split}_seed{args.seed}.csv"
    else:
        parts = [take(train, "train", args.seed, None, args.train_legit).assign(weight=1.0),
                 take(read_part(args.split, "test"), "test", args.seed, None, 1500)]
        suffix = "" if args.train_legit == 1080 else f"_legit{args.train_legit}"
        name = f"{args.split}_seed{args.seed}_v2{suffix}.csv"
    out = pd.concat(parts, ignore_index=True)[["record_id", "part", "Class", "rank", "weight"]]

    path = ROOT / "runs/samples" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    summary = out.groupby(["part", "Class"]).agg(rows=("record_id", "size"), weight=("weight", "sum"))
    print(path.relative_to(ROOT))
    print(summary.to_string())
    print(f"circuits at 3 per row: {3 * len(out)}")


if __name__ == "__main__":
    main()
