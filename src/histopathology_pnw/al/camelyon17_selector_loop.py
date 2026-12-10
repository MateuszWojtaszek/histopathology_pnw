# Pętla AL z selektorami opartymi na reprezentacji (coreset / typiclust / kmeans) na kaflach CAMELYON17.
# Umieść w: src/histopathology_pnw/al/camelyon17_selector_loop.py
#
# Różnica względem losowego AL (camelyon17_random_loop.run_random_al): zbiór początkowy jest TEN SAM (ta sama permutacja
# dla tego samego seeda), a kolejne kafle wybiera k-center greedy w przestrzeni cech enkodera:
#   embed_source="student": cechy studenta wytrenowanego w poprzedniej rundzie (klasyczny Core-set),
#   embed_source="init":    cechy studenta z inicjalizacji (enkoder SAM, stałe, liczone raz).
# Trening, ewaluacja (PQ względem masek wyroczni na val), poprzeczka i cold start są takie same jak w losowym AL.
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from histopathology_pnw.al.camelyon17_random_loop import TileALConfig, _status, round_sizes, train_student
from histopathology_pnw.al.embeddings import extract_embeddings
from histopathology_pnw.al.latent_selectors import cluster_select, coverage, kcenter_greedy
from histopathology_pnw.datasets import camelyon17 as c17
from histopathology_pnw.inference import predict
from histopathology_pnw.metrics import evaluate_all, summarize
from histopathology_pnw.models.student import build_student_init, load_student


def _prune_keep_best_and_latest(rows: list[dict]) -> None:
    # selektor potrzebuje checkpointu OSTATNIEJ rundy (do cech), więc zostawiamy najlepszy i ostatni
    keep = {max(rows, key=lambda r: r["val_pq"])["checkpoint"], rows[-1]["checkpoint"]}
    for r in rows:
        p = Path(r["checkpoint"])
        if r["checkpoint"] not in keep and p.exists():
            p.unlink()
            print(f"usunięto checkpoint: {p}", flush=True)


def run_selector_al(cfg: TileALConfig, pool: list[str], val: list[str], oracle_masks: dict[str, np.ndarray],
                    out_dir: Path, target_pq: float, device, selector: str = "coreset",
                    embed_source: str = "student", embed_crops: int = 3) -> pd.DataFrame:
    if selector not in ("coreset", "typiclust", "kmeans"):
        raise ValueError(f"nieznany selektor: {selector}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    order = [pool[i] for i in rng.permutation(len(pool))]  # ta sama permutacja co w losowym AL
    sizes = round_sizes(cfg, len(pool))
    (out_dir / "initial_order.json").write_text(json.dumps(order, indent=2))
    _status(out_dir, seed=cfg.seed, sizes=sizes, n_rounds=len(sizes), n_epochs=cfg.n_epochs,
            nimg_per_epoch=cfg.nimg_per_epoch, batch_size=cfg.batch_size, target_pq=target_pq,
            device=str(device), phase="start", round=0, n_labeled=None, selector=selector, embed_source=embed_source)

    init = build_student_init(seed=cfg.seed, out_path=out_dir / "student_init.pth")
    val_imgs = [c17.read_tile(t) for t in val]
    val_gt = [oracle_masks[t] for t in val]
    pool_imgs: list | None = None
    pool_index = {t: i for i, t in enumerate(pool)}
    init_emb: np.ndarray | None = None

    def embeddings(ckpt: str | None):
        nonlocal pool_imgs, init_emb
        if pool_imgs is None:
            pool_imgs = [c17.read_tile(t) for t in pool]
        use_init = embed_source == "init" or ckpt is None or not Path(ckpt).exists()
        if use_init:
            if ckpt is not None and embed_source == "student":
                print(f"brak checkpointu {ckpt}: używam cech z inicjalizacji", flush=True)
            if init_emb is None:
                init_emb = extract_embeddings(load_student(init, device), pool_imgs, device, n_crops=embed_crops)
            return init_emb, "init"
        return extract_embeddings(load_student(Path(ckpt), device), pool_imgs, device, n_crops=embed_crops), "student"

    rows: list[dict] = []
    labeled: list[str] = []
    prev_ckpt: str | None = None
    for idx, n in enumerate(sizes, 1):
        rd = out_dir / f"round_{n:03d}"
        res_path = rd / "result.json"
        if res_path.exists():
            row = json.loads(res_path.read_text())
            labeled = list(row["labeled"])
        else:
            rd.mkdir(parents=True, exist_ok=True)
            t_round = time.time()
            extra: dict = {}
            if idx == 1:
                labeled = order[:n]
            else:
                _status(out_dir, phase="selecting", round=idx, n_labeled=n)
                t_sel = time.time()
                emb, used = embeddings(prev_ckpt)
                labeled_idx = [pool_index[t] for t in labeled]
                n_new = n - len(labeled)
                sel_info: dict = {}
                if selector == "coreset":
                    new_idx = kcenter_greedy(emb, labeled_idx, n_new)
                else:  # typiclust: najbardziej typowy punkt w niepokrytym klastrze; kmeans: najbliższy centrum klastra
                    new_idx, sel_info = cluster_select(
                        emb, labeled_idx, n_new, np.random.default_rng(cfg.seed * 1000 + n),
                        pick="typical" if selector == "typiclust" else "centroid")
                new = [pool[i] for i in new_idx]
                labeled = labeled + new
                extra = dict(selected=new, embed_used=used, select_time_s=time.time() - t_sel, **sel_info,
                             **coverage(emb, [pool_index[t] for t in labeled]))
            print(f"[{time.strftime('%H:%M:%S')}] runda {idx}/{len(sizes)}: {n} kafli ({selector}), "
                  f"{cfg.n_epochs} epok x {cfg.nimg_per_epoch} wycinków", flush=True)
            _status(out_dir, phase="training", round=idx, n_labeled=n,
                    round_started=time.strftime("%Y-%m-%d %H:%M:%S"))
            ckpt, info = train_student(init, [c17.read_tile(t) for t in labeled],
                                       [oracle_masks[t] for t in labeled], rd, cfg, device,
                                       seed=cfg.seed * 1000 + n)
            _status(out_dir, phase="evaluating")
            t_eval = time.time()
            table = evaluate_all(val_gt, predict(load_student(ckpt, device), val_imgs), val)
            row = dict(n_labeled=n, labeled=labeled, checkpoint=str(ckpt), **extra, **info,
                       eval_time_s=time.time() - t_eval, round_time_s=time.time() - t_round,
                       **{f"val_{k}": v for k, v in summarize(table).items()})
            res_path.write_text(json.dumps(row, indent=2, default=float))
        rows.append(row)
        prev_ckpt = row["checkpoint"]
        if cfg.prune_checkpoints:
            _prune_keep_best_and_latest(rows)
        times = [r.get("round_time_s") or r.get("train_time_s", 0) for r in rows]
        avg = sum(times) / len(times)
        print(f"[{time.strftime('%H:%M:%S')}] n={n}: val PQ (względem wyroczni) = {row['val_pq']:.4f} "
              f"(poprzeczka {target_pq:.4f}) | runda {times[-1] / 60:.0f} min | do końca ok. "
              f"{(len(sizes) - idx) * avg / 3600:.1f} h", flush=True)
        if cfg.stop_at_target and row["val_pq"] >= target_pq:
            break
    _status(out_dir, phase="finished")
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "results.csv", index=False)
    return res
