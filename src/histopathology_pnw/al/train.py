"""Aktywne uczenie studenta Cellpose-SAM na dowolnym zbiorze z datasets/registry.py.

  uv run python -m histopathology_pnw.al.train --dataset monuseg --selector fcm --mode smoke
  uv run python -m histopathology_pnw.al.train --dataset camelyon17 --selector fcm --mode full --seeds 0 1 2
  uv run python -m histopathology_pnw.al.train --dataset folder --data-dir /sciezka --selector coreset

--labels    skąd maski do treningu (domyślnie oracle: symulowany patolog)
--eval-ref  względem czego val/test (domyślnie gt, jeśli zbiór je ma, inaczej oracle)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from cellpose import io as cp_io  # noqa: E402

from histopathology_pnw.al import pool_loop as al  # noqa: E402
from histopathology_pnw.config import Settings  # noqa: E402
from histopathology_pnw.datasets.registry import DATASETS, get_dataset  # noqa: E402
from histopathology_pnw.device import get_device  # noqa: E402
from histopathology_pnw.inference import predict  # noqa: E402
from histopathology_pnw.metrics import evaluate_all, summarize  # noqa: E402
from histopathology_pnw.models.oracle import load_oracle  # noqa: E402
from histopathology_pnw.models.student import load_student  # noqa: E402


def build_config(args, seed: int) -> al.ALConfig:
    if args.mode == "smoke":
        return al.ALConfig(seed=seed, initial=2, step=2, max_labeled=4, n_epochs=1, nimg_per_epoch=2,
                               batch_size=1, stop_at_target=False,
                               gradient_checkpointing=not args.no_checkpointing,
                               prune_checkpoints=args.prune_checkpoints)
    return al.ALConfig(seed=seed, initial=args.initial, step=args.step, max_labeled=args.max_labeled,
                           n_epochs=args.n_epochs, nimg_per_epoch=args.nimg_per_epoch,
                           batch_size=args.batch_size, learning_rate=args.lr,
                           stop_at_target=not args.no_stop,
                           gradient_checkpointing=not args.no_checkpointing,
                           prune_checkpoints=args.prune_checkpoints)


def benchmark(args, read_image, pool, masks, out_root, device) -> None:
    from histopathology_pnw.models.student import build_student_init

    tmp = out_root / "benchmark"
    init = build_student_init(seed=0, out_path=tmp / "student_init.pth")
    sub = pool[: min(len(pool), 8)]
    imgs, labs = [read_image(t) for t in sub], [masks[t] for t in sub]
    times = {}
    for e in (2, 6):
        cfg = build_config(args, 0)
        cfg.n_epochs = e
        (tmp / f"e{e}").mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        al.train_student(init, imgs, labs, tmp / f"e{e}", cfg, device, seed=0)
        times[e] = time.time() - t0
        print(f"{e} epok: {times[e]:.1f} s", flush=True)
    per_epoch = (times[6] - times[2]) / 4
    overhead = max(times[2] - 2 * per_epoch, 0.0)
    cfg = build_config(args, 0)
    n_rounds = len(al.round_sizes(cfg, len(pool)))
    per_round = overhead + per_epoch * cfg.n_epochs
    print(f"\nurządzenie: {device} | epoka: {per_epoch:.1f} s | narzut na rundę: {overhead:.0f} s")
    print(f"szacunek: runda ({cfg.n_epochs} epok x {cfg.nimg_per_epoch} wycinków) ~ {per_round / 60:.0f} min, "
          f"{n_rounds} rund ~ {n_rounds * per_round / 3600:.1f} h (bez ewaluacji na val, jedna seria)")
    print("Skracanie: mniej --nimg-per-epoch, większe --step (mniej rund), --max-labeled, --max-pool, --max-val.")


def plot_curve(results: pd.DataFrame, selfcons: float, target: float, path, ref: str) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    for metric, a in zip(("val_pq", "val_aji"), ax, strict=True):
        for seed, g in results.groupby("seed"):
            a.plot(g["n_labeled"], g[metric], "o-", alpha=0.45, lw=1, label=f"seed {seed}")
        if results["seed"].nunique() > 1:
            m = results.groupby("n_labeled")[metric].agg(["mean", "std"]).reset_index()
            a.plot(m["n_labeled"], m["mean"], "k-", lw=2.5, label="średnia")
            a.fill_between(m["n_labeled"], m["mean"] - m["std"].fillna(0), m["mean"] + m["std"].fillna(0),
                           color="gray", alpha=0.2, label="± odchylenie")
        if metric == "val_pq":
            a.axhline(selfcons, color="k", ls="--", label="sufit odniesienia")
            a.axhline(target, color="gray", ls=":", label="poprzeczka")
        a.set_xlabel("liczba oznaczonych kafli")
        a.set_ylabel(metric.removeprefix("val_").upper() + f" względem {ref} (val)")
        a.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="AL studenta Cellpose-SAM na wybranym zbiorze")
    ap.add_argument("--dataset", choices=tuple(DATASETS), required=True)
    ap.add_argument("--data-dir", default=None, help="dla --dataset folder")
    ap.add_argument("--labels", choices=("oracle", "gt"), default="oracle", help="maski do treningu")
    ap.add_argument("--eval-ref", choices=("oracle", "gt"), default=None, help="odniesienie dla val/test")
    ap.add_argument("--no-stop", action="store_true", help="nie przerywaj po osiągnięciu poprzeczki (pełne krzywe)")
    ap.add_argument("--fcm-dim", type=int, default=16, help="fcm: wymiar po PCA (0 = bez PCA)")
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--selector", choices=al.SELECTORS, default="random",
                    help="random: baseline; coreset: k-center; typiclust: typowy punkt w niepokrytym klastrze; kmeans: najbliższy centrum klastra; fcm: Fuzzy C-Means, miękko niepokryte klastry; fcm_boundary: największa entropia przynależności (cechy enkodera)")
    ap.add_argument("--embed-source", choices=("student", "init"), default="student",
                    help="selektory z cech: cechy studenta z poprzedniej rundy albo z inicjalizacji SAM (stałe)")
    ap.add_argument("--fcm-m", type=float, default=2.0, help="fcm: parametr rozmycia m > 1 (typowo 2)")
    ap.add_argument("--embed-crops", type=int, default=3, help="selektory z cech: siatka n x n wycinków 256 px na kafel")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--per-group", type=int, default=4, help="musi się zgadzać z wycinaniem kafli")
    ap.add_argument("--initial", type=int, default=4)
    ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--max-labeled", type=int, default=None)
    ap.add_argument("--n-epochs", type=int, default=200)
    ap.add_argument("--nimg-per-epoch", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--target-frac", type=float, default=0.95, help="jaki ułamek samozgodności wyroczni ma osiągnąć student")
    ap.add_argument("--target-pq", type=float, default=None, help="ręczna poprzeczka PQ (nadpisuje --target-frac)")
    ap.add_argument("--min-nuclei", type=int, default=10, help="kafle z mniejszą liczbą jąder (w maskach treningowych) wypadają z puli")
    ap.add_argument("--max-pool", type=int, default=None, help="ogranicz pulę do N kafli (losowo, stały seed)")
    ap.add_argument("--max-val", type=int, default=None, help="ogranicz walidację do N kafli")
    ap.add_argument("--max-test", type=int, default=None, help="ogranicz test do N kafli")
    ap.add_argument("--no-checkpointing", action="store_true", help="wyłącz gradient checkpointing (szybciej, więcej VRAM; OK na H100 80 GB)")
    ap.add_argument("--prune-checkpoints", action="store_true", help="zostaw tylko checkpoint najlepszej rundy (oszczędza ok. 1,2 GB na rundę)")
    ap.add_argument("--no-tf32", action="store_true", help="wyłącz TF32 (domyślnie włączone na CUDA, przyspiesza float32)")
    ap.add_argument("--allow-cpu", action="store_true", help="pozwól na CPU w trybie full (domyślnie przerywa)")
    ap.add_argument("--benchmark", action="store_true", help="zmierz tempo treningu i oszacuj czas całego przebiegu, nic nie zapisując")
    ap.add_argument("--eval-only", action="store_true", help="bez treningu: zbierz wyniki wszystkich seedów z dysku i policz test dla każdego seeda")
    ap.add_argument("--force-test", action="store_true", help="policz test od nowa (ignoruj zapisane final_test.json)")
    ap.add_argument("--skip-monuseg", action="store_true", help="pomiń porównanie na MoNuSeg względem GT")
    args = ap.parse_args(argv)

    cp_io.logger_setup()  # logi treningu Cellpose (loss co kilka epok), potrzebne dla camelyon17_monitor.py
    device = get_device()
    if device.type == "cuda" and not args.no_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if device.type != "cuda" and args.mode == "full" and not args.allow_cpu:
        raise SystemExit(f"Wykryto urządzenie '{device.type}', a nie CUDA. Pełny trening na CPU trwa dziesiątki godzin. "
                         "Zamów węzeł z GPU (--gres=gpu:1) albo dodaj --allow-cpu.")
    data = get_dataset(args.dataset, per_group=args.per_group, root=args.data_dir)
    ref = args.eval_ref or data.default_ref
    if "gt" in (ref, args.labels) and not data.has_gt:
        raise SystemExit(f"zbiór {data.name} nie ma GT, użyj --eval-ref oracle / --labels oracle")
    # niestandardowe ustawienia dostają osobny katalog, żeby wyniki się nie mieszały
    variant = ("" if ref == data.default_ref else f"_ref-{ref}") + ("" if args.labels == "oracle" else "_labels-gt")
    out_root = Settings().outputs_dir / f"al_{args.selector}_{data.suffix}{variant}" / args.mode
    out_root.mkdir(parents=True, exist_ok=True)
    print("device:", device, "| selektor:", args.selector, "| tryb:", args.mode, "| wyniki:", out_root, flush=True)

    data.prepare()
    pool_all, val, test = data.ids("train"), data.ids("val"), data.ids("test")
    if args.mode == "smoke":
        pool_all, val, test = pool_all[:6], val[:4], test[:4]
    if not pool_all or not val or not test:
        raise SystemExit(f"Za mało kafli (pula {len(pool_all)}, val {len(val)}, test {len(test)}). "
                         "Sprawdź dane (dla CAMELYON17: datasets/camelyon17_prep.py).")
    print(f"obrazy: pula {len(pool_all)}, val {len(val)}, test {len(test)}", flush=True)

    # 1) wyrocznia "adnotuje" (raz, cache w outputs/oracle_masks/<zbiór>)
    oracle = load_oracle(device)
    cache_root = Settings().outputs_dir / "oracle_masks"
    all_ids = pool_all + val + test

    def build(source: str, ids: list[str]) -> dict:
        if source == "gt":
            return {t: data.read_gt(t) for t in ids}
        return dict(zip(ids, al.oracle_cache_masks(oracle, data, ids, cache_root), strict=True))

    train_masks = build(args.labels, pool_all)
    ref_masks = build(ref, val + test)
    n_nuc = {t: len(np.unique(train_masks[t])) - 1 for t in pool_all}
    pool = [t for t in pool_all if n_nuc[t] >= args.min_nuclei]
    print(f"pula po filtrze (>= {args.min_nuclei} jąder): {len(pool)} / {len(pool_all)}", flush=True)
    if len(pool) < 2:
        raise SystemExit("Za mało obrazów w puli po filtrze. Zmniejsz --min-nuclei albo dodaj dane.")

    sub = np.random.default_rng(0)  # stałe podzbiory, te same przy każdym uruchomieniu
    if args.max_pool and len(pool) > args.max_pool:
        pool = [pool[i] for i in sorted(sub.choice(len(pool), args.max_pool, replace=False))]
    if args.max_val and len(val) > args.max_val:
        val = [val[i] for i in sorted(sub.choice(len(val), args.max_val, replace=False))]
    if args.max_test and len(test) > args.max_test:
        test = [test[i] for i in sorted(sub.choice(len(test), args.max_test, replace=False))]
    print(f"używane: pula {len(pool)}, val {len(val)}, test {len(test)}", flush=True)

    # 1b) benchmark: ile trwa epoka na tym sprzęcie i ile potrwa cały przebieg
    if args.benchmark:
        benchmark(args, data.read_image, pool, train_masks, out_root, device)
        return

    # 2) poprzeczka: dla ref=oracle samozgodność wyroczni, dla ref=gt zgodność wyroczni z GT
    def ceiling(ids: list[str]) -> dict:
        refs = [ref_masks[t] for t in ids]
        if ref == "oracle":
            return al.oracle_self_consistency(oracle, ids, refs, data.read_image)[0]
        orc = al.oracle_cache_masks(oracle, data, ids, cache_root)
        return summarize(evaluate_all(refs, orc, ids))

    selfcons_val, selfcons_test = ceiling(val), ceiling(test)
    target = args.target_pq if args.target_pq is not None else args.target_frac * selfcons_val["pq"]
    print(f"sufit odniesienia (ref={ref}, val PQ): {selfcons_val['pq']:.4f} -> poprzeczka: {target:.4f}", flush=True)
    (out_root / "oracle_self_consistency.json").write_text(json.dumps(
        {"ref": ref, "labels": args.labels, "val": selfcons_val, "test": selfcons_test, "target_pq": target},
        indent=2, default=float))

    # 3) pętla AL: tylko podane seedy; każdy zapisuje się we własnym katalogu seed<k>/ i nic nie nadpisuje innych
    if not args.eval_only:
        for seed in args.seeds:
            cfg = build_config(args, seed)
            al.run_al(cfg, pool, val, data.read_image, train_masks, ref_masks, out_root / f"seed{seed}",
                      target, device, selector=args.selector, embed_source=args.embed_source,
                      embed_crops=args.embed_crops, fcm_m=args.fcm_m, fcm_dim=args.fcm_dim)

    # 4) wyniki ze WSZYSTKICH seedów z dysku (nie tylko z tego uruchomienia)
    results = load_all_results(out_root)
    if results.empty:
        raise SystemExit(f"Brak wyników w {out_root}/seed*/round_*/result.json")
    skip_transfer = args.skip_monuseg or data.name == "monuseg"
    seeds_all = sorted(results["seed"].unique())
    print(f"seedy na dysku: {seeds_all}", flush=True)
    cols = ["seed", "n_labeled", "val_pq", "val_sq", "val_dq", "val_aji", "final_train_loss", "train_time_s"]
    results[cols].to_csv(out_root / "results_all_seeds.csv", index=False)
    mean_std = results.groupby("n_labeled")[["val_pq", "val_aji"]].agg(["mean", "std", "count"])
    mean_std.to_csv(out_root / "results_mean_std.csv")
    print("\n", results[cols].round(4).to_string(index=False), flush=True)
    print("\nśrednia i odchylenie po seedach:\n", mean_std.round(4).to_string(), flush=True)
    plot_curve(results, selfcons_val["pq"], target, out_root / "learning_curve.png", ref)

    reached = results[results["val_pq"] >= target]
    if len(reached):
        print("\npoprzeczkę osiągnięto przy liczbie kafli (min po seedach):")
        print(reached.groupby("seed")["n_labeled"].min().to_string())
    else:
        print(f"\nstudent nie osiągnął poprzeczki {target:.4f}; najlepiej {results['val_pq'].max():.4f}")

    # 5) test dla KAŻDEGO seeda: najlepsza runda wybrana na val (wynik zapisany w seed<k>/final_test.json)
    test_imgs = [data.read_image(t) for t in test]
    test_gt = [ref_masks[t] for t in test]
    mn_cache: dict = {}
    rows = []
    for seed in seeds_all:
        cache = out_root / f"seed{seed}" / "final_test.json"
        row = None
        if cache.exists() and not args.force_test:
            cand = json.loads(cache.read_text())
            if cand.get("n_test") == len(test) and (skip_transfer or "monuseg_pq_vs_gt" in cand
                                                    or cand.get("monuseg_unavailable")):
                row = cand
        if row is None:
            rs = results[results["seed"] == seed]
            best = rs.loc[rs["val_pq"].idxmax()]
            ckpt = Path(best["checkpoint"])
            if not ckpt.exists():
                print(f"seed {seed}: brak checkpointu {ckpt} (usunięty?), pomijam test", flush=True)
                continue
            student = load_student(ckpt, device)
            st = summarize(evaluate_all(test_gt, predict(student, test_imgs), test))
            row = dict(seed=int(seed), best_n_labeled=int(best["n_labeled"]), best_val_pq=float(best["val_pq"]),
                       n_test=len(test), **{f"test_{k}": v for k, v in st.items()})
            if not skip_transfer:
                row.update(monuseg_eval(student, oracle, mn_cache))
            cache.write_text(json.dumps(row, indent=2, default=float))
        rows.append(row)
        print(f"seed {seed}: najlepsza runda {row['best_n_labeled']} kafli, val PQ {row['best_val_pq']:.4f}, "
              f"test PQ (vs {ref}) {row['test_pq']:.4f}", flush=True)
    if rows:
        test_df = pd.DataFrame(rows)
        test_df.to_csv(out_root / "final_test_per_seed.csv", index=False)
        num = [c for c in test_df.columns if c.startswith(("test_", "monuseg_")) and c != "monuseg_unavailable"]
        summary = test_df[num].agg(["mean", "std"]).T
        summary["sufit odniesienia (test PQ)"] = np.nan
        summary.loc["test_pq", "sufit odniesienia (test PQ)"] = selfcons_test["pq"]
        summary.to_csv(out_root / "final_test_summary.csv")
        print("\nTEST (każdy seed osobno):\n", test_df.round(4).to_string(index=False))
        print("\nTEST (średnia i odchylenie po seedach):\n", summary.round(4).to_string(), flush=True)
    print("\ngotowe. Wyniki:", out_root)


def monuseg_eval(student, oracle, cache: dict) -> dict:
    # student (uczony na innym zbiorze) vs prawdziwe GT na MoNuSeg test
    try:
        from histopathology_pnw.datasets import monuseg
        from histopathology_pnw.models.oracle import oracle_masks

        if not cache:
            mn = monuseg.list_split("test")
            cache["ids"] = [s.image_id for s in mn]
            cache["imgs"] = [monuseg.read_image(s.image_path) for s in mn]
            cache["gts"] = [monuseg.read_mask(s) for s in mn]
            cache["oracle"] = summarize(evaluate_all(cache["gts"], oracle_masks(mn, model=oracle), cache["ids"]))
        st = summarize(evaluate_all(cache["gts"], predict(student, cache["imgs"]), cache["ids"]))
        return {"monuseg_pq_vs_gt": st["pq"], "monuseg_aji_vs_gt": st["aji"],
                "monuseg_oracle_pq_vs_gt": cache["oracle"]["pq"]}
    except Exception as e:  # brak danych MoNuSeg lokalnie to nie błąd eksperymentu
        print("pominięto porównanie na MoNuSeg:", repr(e), flush=True)
        return {"monuseg_unavailable": True}


def load_all_results(out_root: Path) -> pd.DataFrame:
    rows = []
    for sd in sorted(out_root.glob("seed*")):
        if not sd.name.removeprefix("seed").isdigit():
            continue
        for p in sorted(sd.glob("round_*/result.json")):
            r = json.loads(p.read_text())
            r.pop("labeled", None)
            rows.append(dict(seed=int(sd.name.removeprefix("seed")), **r))
    return pd.DataFrame(rows).sort_values(["seed", "n_labeled"]).reset_index(drop=True) if rows else pd.DataFrame()


if __name__ == "__main__":
    main()
