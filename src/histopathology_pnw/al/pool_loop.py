"""Pętla AL niezależna od zbioru: losowy baseline i selektory z reprezentacji (w tym FCM).

Dane wchodzą jako: pula i val (identyfikatory), read_image(id), maski do treningu i maski odniesienia.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from histopathology_pnw.al.embeddings import extract_embeddings
from histopathology_pnw.al.latent_selection import METHODS, select
from histopathology_pnw.inference import predict
from histopathology_pnw.metrics import evaluate_all, summarize
from histopathology_pnw.models.student import build_student_init, load_student

SELECTORS = ("random", *METHODS)


def oracle_cache_masks(oracle, dataset, ids: list[str], cache_root: Path, batch: int = 8) -> list[np.ndarray]:
    # maski wyroczni liczone raz: <cache_root>/<zbiór>/<id>.npy
    cache = cache_root / dataset.name
    cache.mkdir(parents=True, exist_ok=True)
    missing = [t for t in ids if not (cache / f"{t}.npy").exists()]
    for i in range(0, len(missing), batch):
        chunk = missing[i : i + batch]
        for t, m in zip(chunk, dataset.oracle_predict(oracle, chunk), strict=True):
            np.save(cache / f"{t}.npy", np.asarray(m).astype(np.uint16))
    return [np.load(cache / f"{t}.npy") for t in ids]


def oracle_self_consistency(oracle, ids: list[str], ref_masks: list[np.ndarray], read_image: Callable):
    # PQ maski wyroczni vs maska z odbitego obrazu (odbita z powrotem)
    flipped = [np.ascontiguousarray(read_image(t)[:, ::-1]) for t in ids]
    back = [np.ascontiguousarray(np.asarray(m)[:, ::-1]) for m in predict(oracle, flipped)]
    table = evaluate_all(ref_masks, back, ids)
    return summarize(table), table


def enable_gradient_checkpointing(net) -> int:
    # Jak w pętli MoNuSeg: bloki encodera liczone ponownie w backwardzie (mniej VRAM, ~30% wolniej).
    # Zakłada, że net.encoder.blocks to lista bloków ViT; jeśli nie, nic nie robi i zwraca 0.
    from torch.utils.checkpoint import checkpoint

    blocks = getattr(getattr(net, "encoder", None), "blocks", None)
    if blocks is None:
        return 0

    def wrap(block):
        orig = block.forward

        def fwd(*a, **k):
            if torch.is_grad_enabled() and block.training:
                return checkpoint(orig, *a, use_reentrant=False, **k)
            return orig(*a, **k)

        block.forward = fwd

    for b in blocks:
        wrap(b)
    return len(blocks)


@dataclass
class ALConfig:
    seed: int = 0
    initial: int = 4
    step: int = 4
    max_labeled: int | None = None
    n_epochs: int = 200
    nimg_per_epoch: int = 64
    batch_size: int = 4
    learning_rate: float = 5e-5
    weight_decay: float = 0.1
    gradient_checkpointing: bool = True
    stop_at_target: bool = True
    prune_checkpoints: bool = False  # po każdej rundzie zostaw tylko checkpoint najlepszej rundy (wg val PQ)


def round_sizes(cfg: ALConfig, n_pool: int) -> list[int]:
    top = min(cfg.max_labeled or n_pool, n_pool)
    sizes = list(range(min(cfg.initial, top), top + 1, cfg.step))
    if not sizes or sizes[-1] != top:
        sizes.append(top)
    return sizes


def train_student(init, imgs, masks, out_dir: Path, cfg: ALConfig, device, seed: int):
    from cellpose import train as cp_train

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = load_student(init, device)
    n_ckpt = enable_gradient_checkpointing(model.net) if cfg.gradient_checkpointing else 0
    t0 = time.time()
    path, train_losses, _ = cp_train.train_seg(
        model.net, train_data=imgs, train_labels=masks,
        batch_size=cfg.batch_size, n_epochs=cfg.n_epochs, nimg_per_epoch=cfg.nimg_per_epoch,
        learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay,
        save_path=str(out_dir), model_name="student",
    )
    return Path(path), dict(final_train_loss=float(np.asarray(train_losses)[-1]),
                            train_time_s=time.time() - t0, n_checkpointed_blocks=n_ckpt)


def _prune(rows: list[dict]) -> None:
    # usuwa checkpointy wszystkich rund poza najlepszą (result.json zostają, więc wznawianie działa)
    keep = {max(rows, key=lambda r: r["val_pq"])["checkpoint"], rows[-1]["checkpoint"]}
    for r in rows:
        p = Path(r["checkpoint"])
        if r["checkpoint"] not in keep and p.exists():
            p.unlink()
            print(f"usunięto checkpoint: {p}", flush=True)


def _status(out_dir: Path, **kw) -> None:
    # status.json czyta camelyon17_monitor.py (postęp, ETA)
    p = out_dir / "status.json"
    cur = json.loads(p.read_text()) if p.exists() else {}
    cur.update(kw, updated_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    p.write_text(json.dumps(cur, indent=2, default=float))


def run_al(cfg: ALConfig, pool: list[str], val: list[str], read_image: Callable,
           train_masks: dict[str, np.ndarray], ref_masks: dict[str, np.ndarray], out_dir: Path,
           target_pq: float, device, selector: str = "random", embed_source: str = "student",
           embed_crops: int = 3, fcm_m: float = 2.0, fcm_dim: int = 16) -> pd.DataFrame:
    if selector not in SELECTORS:
        raise ValueError(f"nieznany selektor: {selector}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    order = [pool[i] for i in rng.permutation(len(pool))]  # wspólny start wszystkich metod danego seeda
    sizes = round_sizes(cfg, len(pool))
    (out_dir / "order.json").write_text(json.dumps(order, indent=2))
    _status(out_dir, seed=cfg.seed, sizes=sizes, n_rounds=len(sizes), n_epochs=cfg.n_epochs,
            nimg_per_epoch=cfg.nimg_per_epoch, batch_size=cfg.batch_size, target_pq=target_pq,
            device=str(device), phase="start", round=0, n_labeled=None, selector=selector)

    init = build_student_init(seed=cfg.seed, out_path=out_dir / "student_init.pth")
    val_imgs = [read_image(t) for t in val]
    val_ref = [ref_masks[t] for t in val]
    pool_index = {t: i for i, t in enumerate(pool)}
    pool_imgs: list = []
    init_emb = None

    def embeddings(ckpt: str | None):
        nonlocal init_emb
        if not pool_imgs:
            pool_imgs.extend(read_image(t) for t in pool)
        if embed_source == "student" and ckpt and Path(ckpt).exists():
            return extract_embeddings(load_student(Path(ckpt), device), pool_imgs, device, n_crops=embed_crops), "student"
        if embed_source == "student":
            print(f"brak checkpointu {ckpt}: używam cech z inicjalizacji", flush=True)
        if init_emb is None:
            init_emb = extract_embeddings(load_student(init, device), pool_imgs, device, n_crops=embed_crops)
        return init_emb, "init"

    rows: list[dict] = []
    labeled: list[str] = []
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
            if selector == "random" or idx == 1:
                labeled = order[:n]
            else:
                _status(out_dir, phase="selecting", round=idx, n_labeled=n)
                t_sel = time.time()
                emb, used = embeddings(rows[-1]["checkpoint"])
                kw = dict(fcm_m=fcm_m, dim=fcm_dim) if selector.startswith("fcm") else {}
                new_idx, info_sel = select(selector, emb, [pool_index[t] for t in labeled],
                                           n - len(labeled), cfg.seed * 1000 + n, **kw)
                new = [pool[i] for i in new_idx]
                labeled = labeled + new
                extra = dict(selected=new, embed_used=used, select_time_s=time.time() - t_sel, **info_sel)
                if info_sel.get("fcm_degenerate"):
                    print("UWAGA: przynależności FCM prawie równe, wybór jest mało informatywny", flush=True)
            print(f"[{time.strftime('%H:%M:%S')}] runda {idx}/{len(sizes)}: {n} obrazów ({selector})", flush=True)
            _status(out_dir, phase="training", round=idx, n_labeled=n,
                    round_started=time.strftime("%Y-%m-%d %H:%M:%S"))
            ckpt, info = train_student(init, [read_image(t) for t in labeled], [train_masks[t] for t in labeled],
                                       rd, cfg, device, seed=cfg.seed * 1000 + n)
            _status(out_dir, phase="evaluating")
            t_eval = time.time()
            table = evaluate_all(val_ref, predict(load_student(ckpt, device), val_imgs), val)
            row = dict(n_labeled=n, labeled=labeled, checkpoint=str(ckpt), **extra, **info,
                       eval_time_s=time.time() - t_eval, round_time_s=time.time() - t_round,
                       **{f"val_{k}": v for k, v in summarize(table).items()})
            res_path.write_text(json.dumps(row, indent=2, default=float))
        rows.append(row)
        if cfg.prune_checkpoints:
            _prune(rows)
        print(f"[{time.strftime('%H:%M:%S')}] n={n}: val PQ = {row['val_pq']:.4f} (poprzeczka {target_pq:.4f})", flush=True)
        if cfg.stop_at_target and row["val_pq"] >= target_pq:
            break
    _status(out_dir, phase="finished")
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "results.csv", index=False)
    return res
