"""Figures for reports/paper/paper.tex, drawn from the data in runs/ (nothing is typed in by hand).

  fig_chip_vs_ideal.pdf  Tuna-17, locked design, train rows measured so far (all train runs): chip
                         (readout-corrected) vs the closed form, one panel per observable type, with r and slope
  fig_chip_vs_ideal_valid.pdf  the same for the 500 valid rows measured on the chip
  fig_tuna_chain.pdf     Tuna-17 coupling graph from the run's config.json, the 15-qubit chain highlighted
  fig_results.pdf        AP on valid.csv of every model in runs/summary_v3.md
  fig_shots.pdf          phase 1 of economic_plan: CV and valid AP against shots (runs/shot_budget_s0-2.csv),
                         drawn only when that file exists

  venv-quafu/Scripts/python scripts/paper_figures.py
"""

import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from encoding import ROOT, angles, fit_encoding
from eval_chip_trained import SPEC, merged_rows
from classical_baseline import read_part
from kernel_lab import SPECS, analytic_one_layer
from shot_budget import BLOCKS

OUT = ROOT / "reports/paper/figures"
# p2-tam: partial copy of p2 sent when the chip went offline (19/10); after p2, so the final p2 copy wins where both exist
TRAIN_RUNS = ["runs/qi/tuna17-locked-train-w2", "runs/qi/tuna17-locked-train-w2-redo100",
              "runs/qi/tuna17-locked-train-w2-p2", "runs/qi/tuna17-locked-train-w2-p2-tam",
              "runs/qi/tuna17-locked-train-w2-p2r"]
VALID_RUNS = ["runs/qi/tuna17-locked-valid500-w2"]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "savefig.bbox": "tight", "savefig.dpi": 200})


def chip_vs_ideal(runs=TRAIN_RUNS, part="train", fname="fig_chip_vs_ideal"):
    sp = SPECS[SPEC]
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling/time_split/train.csv", sp["scale"], sp["order"], sp["n"],
                       sp["layers"], sp["equator"], sp["weight_power"])
    x, rows, planned = merged_rows(runs, read_part("time_split", part), sp["n"], corrected=True)
    ideal = analytic_one_layer(angles(rows, enc), sp)
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.6), constrained_layout=True)
    stats = {}
    for ax, (name, sl) in zip(axes.ravel(), BLOCKS.items()):
        h, i = x[:, sl].ravel(), ideal[:, sl].ravel()
        r, slope = np.corrcoef(h, i)[0, 1], (h @ i) / (i @ i)
        stats[name] = (r, slope)
        ax.hexbin(i, h, gridsize=40, extent=(-1, 1, -1, 1), bins="log", cmap="viridis", mincnt=1)
        ax.plot([-1, 1], [-1, 1], color="white", lw=0.8, ls="--")
        obs = f"{name}_k" if len(name) == 1 else f"{name[0]}_k {name[1]}_{{k+1}}"
        ax.set_title(f"$\\langle {obs}\\rangle$   r = {r:.3f}, slope = {slope:.2f}")
        ax.set_xlim(-1, 1), ax.set_ylim(-1, 1), ax.set_aspect("equal")
    for ax in axes[1]:
        ax.set_xlabel("closed form (ideal)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Tuna-17 (readout-corrected)")
    fig.suptitle(f"Tuna-17, locked design: {len(rows)} {part} rows x 87 observables (4,096 shots per circuit)", y=1.0)
    fig.savefig(OUT / f"{fname}.pdf")
    plt.close(fig)
    (OUT / f"{fname}.json").write_text(json.dumps({"rows": len(rows), "planned_rows": len(planned),
                                                 "r_slope": stats}, indent=1), encoding="utf-8")
    print(f"chip vs ideal, {part}: {len(rows)} rows;", {k: tuple(round(v, 3) for v in s) for k, s in stats.items()})


def tuna_chain():
    cfg = json.loads((TRAIN_RUN / "config.json").read_text(encoding="utf-8"))
    g = nx.Graph()
    g.add_nodes_from(range(cfg["n_physical"]))
    g.add_edges_from(map(tuple, cfg["coupling"]))
    chain = cfg["chain"]
    on_chain = {frozenset(e) for e in zip(chain, chain[1:])}
    pos = nx.kamada_kawai_layout(g)
    for _ in range(200):                                   # push apart nodes that the layout put on top of each other
        for a in g.nodes:
            for b in g.nodes:
                d = pos[a] - pos[b]
                dist = np.linalg.norm(d)
                if a != b and dist < 0.22:
                    pos[a] = pos[a] + 0.01 * (d / (dist + 1e-9))
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    other = [e for e in g.edges if frozenset(e) not in on_chain]
    nx.draw_networkx_edges(g, pos, edgelist=other, edge_color="#bbbbbb", width=1.2, style="dashed", ax=ax)
    nx.draw_networkx_edges(g, pos, edgelist=[tuple(e) for e in on_chain], edge_color="#1f77b4", width=3, ax=ax)
    colors = ["#1f77b4" if q in chain else "#dddddd" for q in g.nodes]
    nx.draw_networkx_nodes(g, pos, node_color=colors, node_size=420, edgecolors="black", linewidths=0.6, ax=ax)
    nx.draw_networkx_labels(g, pos, labels={q: str(q) for q in g.nodes}, font_size=8, font_color="black", ax=ax)
    for k, q in enumerate(chain):
        x, y = pos[q]
        ax.annotate(f"k={k}", (x, y), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=6,
                    color="#1f77b4")
    ax.set_axis_off()
    ax.set_title("Tuna-17: 17 qubits, 24 couplers; logical qubit k on the blue chain")
    fig.savefig(OUT / "fig_tuna_chain.pdf")
    plt.close(fig)


def results():
    rows = []
    for line in (ROOT / "runs/summary_v3.md").read_text(encoding="utf-8").splitlines()[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 6 or "single" in cells[0]:
            continue
        m = re.match(r"([\d.]+) ± ([\d.]+)", cells[4])
        rows.append({"model": cells[0], "chip": cells[2], "seeds": int(cells[3]),
                     "ap": float(m.group(1)), "sd": float(m.group(2))})
    df = pd.DataFrame(rows).drop_duplicates("model").sort_values("ap")
    colors = ["#2ca02c" if c == "-" else ("#d62728" if "locked design" in m else ("#1f77b4" if c == "yes" else "#9467bd"))
              for m, c in zip(df.model, df.chip)]
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.barh(range(len(df)), df.ap, xerr=df.sd, color=colors, capsize=2)
    ax.set_yticks(range(len(df)), [f"{m} ({s} seeds)" for m, s in zip(df.model, df.seeds)], fontsize=7)
    ax.set_xlim(0.4, 0.8)
    ax.set_xlabel("average precision on valid.csv (56,957 rows, 57 fraud), mean ± sd over seeds")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#d62728", label="locked design (ours)"),
                       Patch(color="#1f77b4", label="quantum, runs on chip (projected)"),
                       Patch(color="#9467bd", label="quantum, fidelity kernel (one circuit per pair)"),
                       Patch(color="#2ca02c", label="classical")], fontsize=7, loc="lower right")
    fig.savefig(OUT / "fig_results.pdf")
    plt.close(fig)


def shots():
    path = ROOT / "runs/shot_budget_s0-2.csv"
    if not path.exists():
        print("shot_budget_s0-2.csv not there yet: fig_shots skipped")
        return
    df = pd.read_csv(path)
    folds = [c for c in df if c.startswith("cv_ap_fold")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=False)
    for subset, style in (("XYZ", "o-"), ("XY", "s--"), ("Z", "^:")):
        d = df[(df.subset == subset) & (df.shots > 0)]
        g = d.groupby("shots")
        cv = g.apply(lambda x: x[folds].to_numpy().mean())
        va = g.valid_ap.mean()
        label = {"XYZ": "XYZ (3 circuits)", "XY": "XY (2 circuits)", "Z": "Z only (1 circuit, classical products)"}[subset]
        axes[0].plot(cv.index, cv.values, style, label=label, ms=4)
        axes[1].plot(va.index, va.values, style, label=label, ms=4)
        n0 = df[(df.subset == subset) & (df.shots == 0)]
        axes[0].axhline(n0[folds].to_numpy().mean(), color=axes[0].lines[-1].get_color(), lw=0.6, alpha=0.6)
        axes[1].axhline(n0.valid_ap.mean(), color=axes[1].lines[-1].get_color(), lw=0.6, alpha=0.6)
    for ax, t in zip(axes, ("time-forward CV AP on train (selection)", "AP on valid.csv (confirmation)")):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("shots per circuit")
        ax.set_title(t)
    axes[0].set_ylabel("AP (thin lines: noiseless)")
    axes[1].legend(fontsize=7)
    fig.savefig(OUT / "fig_shots.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    chip_vs_ideal()
    chip_vs_ideal(VALID_RUNS, "valid", "fig_chip_vs_ideal_valid")
    tuna_chain()
    results()
    shots()
