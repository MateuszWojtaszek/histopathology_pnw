#!/usr/bin/env python3
"""Szybki podgląd wyników AL na CAMELYON17 ze wszystkich seedów (bez GPU, bez torcha).

    python3 camelyon17_report.py --mode full
    python3 camelyon17_report.py --mode full --outputs /lustre/.../outputs --plot

Czyta (nic nie zmienia): outputs/al_random_c17/<mode>/seed*/round_*/result.json,
seed*/final_test.json (test per seed, tworzy je camelyon17_train.py) i oracle_self_consistency.json.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd


def find_outputs(arg):
    for c in [arg, os.environ.get("PNW_OUTPUTS_DIR"), Path.cwd() / "outputs"]:
        if c and Path(c).exists():
            return Path(c)
    raise SystemExit("Nie znaleziono katalogu outputs. Podaj --outputs.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--mode", default="full", choices=("smoke", "full"))
    ap.add_argument("--method", default="random", choices=("random", "coreset", "typiclust", "kmeans"), help="który selektor pokazać")
    ap.add_argument("--outputs", default=None)
    ap.add_argument("--plot", action="store_true", help="zapisz report_curve.png")
    a = ap.parse_args()

    root = find_outputs(a.outputs) / f"al_{a.method}_c17" / a.mode
    pd.set_option("display.width", 200)
    rows, tests = [], []
    for sd in sorted(root.glob("seed*")):
        if not sd.name.removeprefix("seed").isdigit():
            continue
        seed = int(sd.name.removeprefix("seed"))
        for p in sorted(sd.glob("round_*/result.json")):
            r = json.loads(p.read_text())
            r.pop("labeled", None)
            rows.append(dict(seed=seed, **r))
        f = sd / "final_test.json"
        if f.exists():
            tests.append(json.loads(f.read_text()))
    if not rows:
        raise SystemExit(f"Brak wyników w {root}")
    res = pd.DataFrame(rows).sort_values(["seed", "n_labeled"])
    sc_path = root / "oracle_self_consistency.json"
    sc = json.loads(sc_path.read_text()) if sc_path.exists() else {}
    target = sc.get("target_pq")

    print(f"wyniki: {root}\nseedy: {sorted(int(x) for x in res['seed'].unique())} | rund na seed: "
          f"{res.groupby('seed').size().to_dict()}")
    if sc:
        print(f"samozgodność wyroczni: val PQ {sc['val']['pq']:.4f}, test PQ {sc['test']['pq']:.4f}; poprzeczka {target:.4f}")

    print("\nVAL: PQ względem wyroczni, po rundach (kolumny = seedy)")
    pv = res.pivot(index="n_labeled", columns="seed", values="val_pq")
    pv["średnia"] = pv.mean(axis=1)
    pv["odch."] = pv.drop(columns="średnia").std(axis=1)
    print(pv.round(4).to_string())

    print("\nnajlepsza runda każdego seeda (wg val PQ):")
    bcols = [c for c in ("seed", "n_labeled", "val_pq", "val_aji", "round_time_s") if c in res]
    best = res.loc[res.groupby("seed")["val_pq"].idxmax()][bcols]
    print(best.round(4).to_string(index=False))
    if target is not None:
        hit = res[res["val_pq"] >= target].groupby("seed")["n_labeled"].min()
        print("\nliczba kafli potrzebna do poprzeczki:", hit.to_dict() if len(hit) else "żaden seed nie osiągnął")
    if "round_time_s" in res and res["round_time_s"].notna().any():
        print(f"\nczas: średnio {res['round_time_s'].mean() / 60:.0f} min na rundę, "
              f"łącznie {res['round_time_s'].sum() / 3600:.1f} h (suma po seedach)")

    if tests:
        td = pd.DataFrame(tests).sort_values("seed")
        cols = [c for c in ("seed", "best_n_labeled", "best_val_pq", "test_pq", "test_sq", "test_dq", "test_aji",
                            "monuseg_pq_vs_gt", "monuseg_oracle_pq_vs_gt") if c in td]
        print("\nTEST (najlepsza runda każdego seeda):")
        print(td[cols].round(4).to_string(index=False))
        num = td[[c for c in cols if c not in ("seed", "best_n_labeled")]].agg(["mean", "std"]).T
        print("\nTEST: średnia i odchylenie po seedach:")
        print(num.round(4).to_string())
    else:
        print("\nBrak final_test.json. Policz test dla wszystkich seedów (GPU):\n"
              "  uv run python -m histopathology_pnw.al.camelyon17_train --mode full --eval-only --max-val 7 --max-test 14")

    if a.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4.5))
        for seed, g in res.groupby("seed"):
            ax.plot(g["n_labeled"], g["val_pq"], "o-", alpha=0.5, lw=1, label=f"seed {seed}")
        m = res.groupby("n_labeled")["val_pq"].agg(["mean", "std"]).reset_index()
        ax.plot(m["n_labeled"], m["mean"], "k-", lw=2.5, label="średnia")
        ax.fill_between(m["n_labeled"], m["mean"] - m["std"].fillna(0), m["mean"] + m["std"].fillna(0), color="gray", alpha=0.2)
        if sc:
            ax.axhline(sc["val"]["pq"], color="k", ls="--", lw=1, label="samozgodność wyroczni")
            ax.axhline(target, color="gray", ls=":", label="poprzeczka")
        ax.set_xlabel("liczba oznaczonych kafli")
        ax.set_ylabel("val PQ względem wyroczni")
        ax.legend()
        fig.tight_layout()
        fig.savefig(root / "report_curve.png", dpi=120)
        print("zapisano:", root / "report_curve.png")


if __name__ == "__main__":
    main()
