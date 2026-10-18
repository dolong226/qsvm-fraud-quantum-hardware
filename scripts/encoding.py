"""Feature encoding and gate sequence shared by every chip (no quantum SDK needed).

Encoding (fit on train of one split only, no clipping):
  z     = (x - median) / IQR                      robust scaling, all 30 columns
  theta = 2 * arctan(z)                           smooth map to (-pi, pi), keeps the tails ordered

Circuit on a linear chain of n qubits. Every qubit gets p = 30 / n consecutive features
(qubit k gets features p*k .. p*k+p-1 in FEATURES order). They are loaded two at a time,
RY then RZ, and every such layer is followed by CZ on the chain edges (even edges, then odd):
  n = 10, p = 3:  RY RZ | CZ | RY | CZ                    18 CZ
  n = 5,  p = 6:  RY RZ | CZ | RY RZ | CZ | RY RZ | CZ    12 CZ
then a basis change (X: RY(-pi/2), Y: RX(pi/2)) and measurement of the n qubits.

One sample needs three circuits (bases X, Y, Z). The projected kernel uses the
single-qubit expectations <X>, <Y>, <Z> of every qubit.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
BASES = ("X", "Y", "Z")


def feature_order(train, n_qubits, layers):
    """Put the features that separate the classes best (train AUC far from 0.5) in the RY
    slots: <Z> of a qubit sees its RY angles directly, RZ angles only reach <X>, <Y>,
    which the chip damps more (T2)."""
    strength = feature_strength(train)
    ranked = sorted(FEATURES, key=strength.get, reverse=True)
    slots = [g for layer in layers for g in layer]               # gates of one qubit, in order
    per_qubit = len(slots)
    ry_slots = [k * per_qubit + j for k in range(n_qubits) for j, g in enumerate(slots) if g == "ry"]
    other = [i for i in range(len(FEATURES)) if i not in ry_slots]
    order = [None] * len(FEATURES)
    for slot, feature in zip(ry_slots + other, ranked):
        order[slot] = feature
    return order


def feature_strength(train):
    """|AUC - 0.5| of each feature alone on the train rows: how well it separates the classes."""
    from sklearn.metrics import roc_auc_score

    return {f: abs(roc_auc_score(train["Class"], train[f]) - 0.5) for f in FEATURES}


def fit_encoding(train_csv, angle_scale=1.0, order=None, n_qubits=None, layers=None, ry_equator=False,
                 weight_power=None, weight_floor=0.1):
    """order: None keeps FEATURES order; "auc" ranks features into RY slots (feature_order).
    ry_equator: RY angles become pi/2 + arctan(z / s), in (0, pi), so the median sits on the
    equator where the following RZ angle is fully visible (needs n_qubits and layers).
    weight_power p: z_j is multiplied by w_j = max(floor, (strength_j / max strength) ** p),
    so weak features move their qubit less and count less in the kernel; all 30 stay in."""
    cols = FEATURES + (["Class"] if order == "auc" or weight_power else [])
    train = pd.read_csv(train_csv, usecols=cols)
    features = feature_order(train, n_qubits, layers) if order == "auc" else FEATURES
    q1, med, q3 = (train[features].quantile(q) for q in (0.25, 0.5, 0.75))
    enc = {
        "features": features,
        "center": med.tolist(),
        "scale": (q3 - q1).tolist(),
        "angle_scale": angle_scale,
        "formula": "theta = 2*arctan((x - center) / scale / angle_scale)",
        "fit_on": str(Path(train_csv).resolve().relative_to(ROOT)),
    }
    if weight_power:
        strength = feature_strength(train)
        top = max(strength.values())
        enc["weights"] = [max(weight_floor, (strength[f] / top) ** weight_power) for f in features]
        enc["formula"] += f"; z_j multiplied by w_j = max({weight_floor}, (|AUC_j - 0.5| / max) ** {weight_power})"
    if ry_equator:
        slots = [g for layer in layers for g in layer]
        enc["ry_equator_slots"] = [k * len(slots) + j for k in range(n_qubits) for j, g in enumerate(slots) if g == "ry"]
        enc["formula"] += "; RY slots: theta = pi/2 + arctan((x - center) / scale / angle_scale)"
    return enc


def angles(df, encoding):
    x = df[encoding["features"]].to_numpy(dtype=float)
    z = (x - np.array(encoding["center"])) / np.array(encoding["scale"])
    z = z * np.array(encoding.get("weights", 1.0))
    theta = 2 * np.arctan(z / encoding.get("angle_scale", 1.0))
    slots = encoding.get("ry_equator_slots")
    if slots:
        theta[:, slots] = np.pi / 2 + theta[:, slots] / 2
    return theta


def default_layers(per_qubit):
    """RY RZ pairs, the layout of the first hardware runs: 3 -> [[ry, rz], [ry]]."""
    gates = (["ry", "rz"] * per_qubit)[:per_qubit]
    return [gates[i:i + 2] for i in range(0, per_qubit, 2)]


def gate_ops(theta, n, basis, layers=None, entangle=True):
    """Gates on logical qubits 0..n-1 of the chain: ("ry"|"rz"|"rx", k, angle) or ("cz", a, b).

    layers: rotation names per layer, e.g. [["ry", "rz"], ["ry"]]; each layer is followed
    by CZ on the chain edges when entangle is true. The layers of one qubit must take
    exactly its 30 / n features.
    """
    if len(theta) != len(FEATURES) or len(FEATURES) % n:
        raise ValueError(f"expected {len(FEATURES)} angles and a chain length dividing it")
    per_qubit = len(FEATURES) // n
    layers = layers or default_layers(per_qubit)
    if sum(len(layer) for layer in layers) != per_qubit:
        raise ValueError(f"layers {layers} do not take {per_qubit} features per qubit")
    edges = [(k, k + 1) for k in range(n - 1)]
    cz_order = edges[0::2] + edges[1::2]
    ops = []
    start = 0
    for layer in layers:
        for k in range(n):
            for j, gate in enumerate(layer):
                ops.append((gate, k, float(theta[per_qubit * k + start + j])))
        start += len(layer)
        if entangle:
            ops.extend(("cz", a, b) for a, b in cz_order)
    for k in range(n):
        if basis == "X":
            ops.append(("ry", k, -np.pi / 2))
        elif basis == "Y":
            ops.append(("rx", k, np.pi / 2))
    return ops
