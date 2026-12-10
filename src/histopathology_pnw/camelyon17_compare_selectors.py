#!/usr/bin/env python3
"""Porównanie selektorów AL na CAMELYON17 (losowy vs Core-set): postęp uczenia i zgodność z wyrocznią. Bez GPU.

    python3 camelyon17_compare_selectors.py --mode full --plot
    python3 camelyon17_compare_selectors.py --mode full --methods random coreset --outputs /sciezka/outputs

Czyta: outputs/al_<metoda>_c17/<mode>/seed*/round_*/result.json, seed*/final_test.json, oracle_self_consistency.json.
Ten sam seed => ten sam zbiór początkowy w obu metodach, więc różnice liczymy sparowanie (po seedach).
PQ jest względem MASEK WYROCZNI (zgodność z wyrocznią), nie względem GT.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def find_outputs(arg):
    for c in [arg, os.environ.get("PNW_OUTPUTS_DIR"), Path.cwd() / "outputs"]:
        if c and Path(c).exists():
            return Path(c)
    raise SystemExit("Nie znaleziono katalogu outputs. Podaj --outputs.")


def load(root: Path):
    rows, tests = [], []
    for sd in sorted(root.glob("seed*")):
        if not sd.name.removeprefix("seed").isdigit():
            continue
        seed = int(sd.name.removeprefix("seed"))
        for p in sorted(sd.glob("round_*/result.json")):
            r = json.loads(p.read_text())
            r.pop("labeled", None)
            r.pop("selected", None)
            rows.append(dict(seed=seed, **r))
        f = sd / "final_test.json"
        if f.exists():
            tests.append(json.loads(f.read_text()))
    return (pd.DataFrame(rows).sort_values(["seed", "n_labeled"]) if rows else pd.DataFrame()), pd.DataFrame(tests)


def aulc(g: pd.DataFrame, lo: int, hi: int) -> float:
    # pole pod krzywą PQ(n) na wspólnym zakresie n, podzielone przez szerokość zakresu (średni PQ po n)
    g = g[(g["n_labeled"] >= lo) & (g["n_labeled"] <= hi)].sort_values("n_labeled")
    if len(g) < 2:
        return float("nan")
    x, y = g["n_labeled"].to_numpy(float), g["val_pq"].to_numpy(float)
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2) / max(hi - lo, 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--mode", default="full", choices=("smoke", "full"))
    ap.add_argument("--methods", nargs="+", default=["random", "coreset", "typiclust", "kmeans"],
                    help="brakujące metody są pomijane")
    ap.add_argument("--baseline", default="random")
    ap.add_argument("--outputs", default=None)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()

    out = find_outputs(a.outputs)
    pd.set_option("display.width", 200)
    data, tests, sc = {}, {}, {}
    for m in a.methods:
        root = out / f"al_{m}_c17" / a.mode
        res, te = load(root)
        if res.empty:
            print(f"UWAGA: brak wyników dla '{m}' w {root}")
            continue
        data[m], tests[m] = res, te
        p = root / "oracle_self_consistency.json"
        if p.exists():
            sc[m] = json.loads(p.read_text())
    if len(data) < 1:
        raise SystemExit("Brak wyników do porównania.")
    print("metody:", {m: sorted(int(s) for s in d["seed"].unique()) for m, d in data.items()})
    target = next((v.get("target_pq") for v in sc.values() if v.get("target_pq") is not None), None)
    selfc = next((v["val"]["pq"] for v in sc.values() if "val" in v), None)
    if selfc:
        print(f"samozgodność wyroczni (val PQ): {selfc:.4f}; poprzeczka: {target:.4f}")

    # wspólny zakres n
    common = sorted(set.intersection(*[set(d["n_labeled"]) for d in data.values()]))
    if not common:
        raise SystemExit("Metody nie mają wspólnych wartości n_labeled (różne --initial/--step?).")
    lo, hi = common[0], common[-1]

    print("\nVAL: średni PQ względem wyroczni po rundach (± odchylenie po seedach)")
    tab = pd.DataFrame(index=common)
    for m, d in data.items():
        g = d[d["n_labeled"].isin(common)].groupby("n_labeled")["val_pq"].agg(["mean", "std", "count"])
        tab[f"{m}"] = g["mean"].round(4).astype(str) + " ± " + g["std"].fillna(0).round(4).astype(str) + " (" + g["count"].astype(str) + ")"
    print(tab.to_string())

    print(f"\nAULC (średni PQ na zakresie n = {lo}..{hi}), po seedach:")
    for m, d in data.items():
        v = [aulc(g, lo, hi) for _, g in d.groupby("seed")]
        print(f"  {m:10s} {np.nanmean(v):.4f} ± {np.nanstd(v, ddof=1) if len(v) > 1 else 0:.4f}   (seedy: {len(v)})")

    if a.baseline in data and len(data) > 1:
        print(f"\nRÓŻNICA względem '{a.baseline}' (sparowana po seedach i n; dodatnia = lepszy od baseline):")
        base = data[a.baseline].set_index(["seed", "n_labeled"])["val_pq"]
        for m, d in data.items():
            if m == a.baseline:
                continue
            x = d.set_index(["seed", "n_labeled"])["val_pq"]
            diff = (x - base).dropna()
            diff = diff[diff.index.get_level_values("n_labeled").isin(common)]
            if diff.empty:
                print(f"  {m}: brak wspólnych par seed/n")
                continue
            by_n = diff.groupby("n_labeled").agg(["mean", "std", "count"]).round(4)
            print(f"\n  {m} - {a.baseline}: średnio {diff.mean():+.4f} (liczba par {len(diff)})")
            print(by_n.to_string())
            per_seed = diff.groupby("seed").mean()
            print(f"  średnia różnica per seed: {per_seed.round(4).to_dict()}")

    if target is not None:
        print("\nliczba kafli do poprzeczki (min po rundach; per seed):")
        for m, d in data.items():
            hit = d[d["val_pq"] >= target].groupby("seed")["n_labeled"].min()
            print(f"  {m:10s}", hit.to_dict() if len(hit) else "żaden seed nie osiągnął")

    print("\nTEST (najlepsza runda każdego seeda, PQ względem wyroczni):")
    for m, te in tests.items():
        if len(te) and "test_pq" in te:
            print(f"  {m:10s} {te['test_pq'].mean():.4f} ± {te['test_pq'].std(ddof=1) if len(te) > 1 else 0:.4f}  (seedy: {len(te)})")
        else:
            print(f"  {m:10s} brak final_test.json (policz: camelyon17_train --selector {m} --eval-only)")

    cov = {m: d.dropna(subset=["coverage_mean"]).groupby("n_labeled")["coverage_mean"].mean()
           for m, d in data.items() if "coverage_mean" in d and d["coverage_mean"].notna().any()}
    if cov:
        print("\nPOKRYCIE PULI w przestrzeni cech (średnia odległość nieoznaczonych do najbliższego oznaczonego; mniej = lepiej):")
        print(pd.DataFrame(cov).round(4).to_string())
    clc = {m: d.dropna(subset=["cluster_cover"]).groupby("n_labeled")["cluster_cover"].mean()
           for m, d in data.items() if "cluster_cover" in d and d["cluster_cover"].notna().any()}
    if clc:
        print("\nUŁAMEK KLASTRÓW z co najmniej jednym oznaczonym kaflem (typiclust, kmeans):")
        print(pd.DataFrame(clc).round(3).to_string())

    if a.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
        for m, d in data.items():
            g = d.groupby("n_labeled")["val_pq"].agg(["mean", "std"]).reset_index()
            ax[0].plot(g["n_labeled"], g["mean"], "o-", label=m)
            ax[0].fill_between(g["n_labeled"], g["mean"] - g["std"].fillna(0), g["mean"] + g["std"].fillna(0), alpha=0.15)
        if selfc:
            ax[0].axhline(selfc, color="k", ls="--", lw=1, label="samozgodność wyroczni")
            ax[0].axhline(target, color="gray", ls=":", label="poprzeczka")
        ax[0].set_xlabel("liczba oznaczonych kafli")
        ax[0].set_ylabel("PQ względem wyroczni (val)")
        ax[0].legend()
        if a.baseline in data:
            base = data[a.baseline].set_index(["seed", "n_labeled"])["val_pq"]
            for m, d in data.items():
                if m == a.baseline:
                    continue
                diff = (d.set_index(["seed", "n_labeled"])["val_pq"] - base).dropna().groupby("n_labeled").agg(["mean", "std"]).reset_index()
                ax[1].plot(diff["n_labeled"], diff["mean"], "o-", label=f"{m} - {a.baseline}")
                ax[1].fill_between(diff["n_labeled"], diff["mean"] - diff["std"].fillna(0), diff["mean"] + diff["std"].fillna(0), alpha=0.15)
            ax[1].axhline(0, color="k", lw=1)
            ax[1].set_xlabel("liczba oznaczonych kafli")
            ax[1].set_ylabel("różnica PQ względem baseline (sparowana)")
            ax[1].legend()
        plt.tight_layout()
        dst = out / "compare_selectors_c17"
        dst.mkdir(parents=True, exist_ok=True)
        fig.savefig(dst / f"{a.mode}_curve.png", dpi=120)
        print("\nzapisano:", dst / f"{a.mode}_curve.png")


if __name__ == "__main__":
    main()
