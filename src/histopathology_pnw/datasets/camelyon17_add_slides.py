#!/usr/bin/env python3
"""Dociąga kolejne slajdy CAMELYON17 i przetwarza je (maski, podział, kafle).

Uruchamiaj z korzenia repo (histopathology_pnw/), np. na WCSS:

    export C17_ROOT=/lustre/pd01/hpc-martinta-1783643755/alehen0076/camelyon17/raw
    uv run python camelyon17_add_slides.py --add 5
    uv run python camelyon17_add_slides.py --target 6 --centers 0 1     # tylko ośrodki 0 i 1

Kroki: 1) pobranie (wymaga internetu), 2) skasowanie starego podziału i kafli,
3) maski + nowy podział (notebook 01 przez nbconvert), 4) wycięcie kafli.
Na węźle bez internetu pobierz najpierw na węźle logowania (--only-download),
a resztę uruchom później z --no-download.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

NB01 = "notebooks/01_camelyon17_exploration.ipynb"


def run(cmd: list[str], env: dict | None = None) -> None:
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env={**os.environ, **(env or {})})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--add", type=int, default=5, help="ile nowych slajdów dociągnąć (domyślnie 5)")
    ap.add_argument("--target", type=int, default=None, help="docelowa łączna liczba slajdów (nadpisuje --add)")
    ap.add_argument("--per-group", type=int, default=4, help="kafli 'guz' i 'normalna' na slajd")
    ap.add_argument("--centers", type=int, nargs="+", default=None, help="tylko te ośrodki (0-4), np. --centers 0 1")
    ap.add_argument("--no-download", action="store_true", help="pomiń pobieranie (np. węzeł bez internetu)")
    ap.add_argument("--only-download", action="store_true", help="tylko pobierz, nic nie przetwarzaj")
    ap.add_argument("--keep-split", action="store_true", help="nie kasuj podziału i kafli (zbiór bez zmian)")
    a = ap.parse_args()

    repo = Path.cwd()
    if not (repo / "src" / "histopathology_pnw").exists():
        sys.exit("Uruchom z korzenia repo (tam, gdzie jest src/histopathology_pnw).")
    root = Path(os.environ.get("C17_ROOT", repo / "data" / "raw" / "camelyon17"))
    imgs = root / "images"
    have = len(list(imgs.rglob("*.tif"))) if imgs.exists() else 0
    target = a.target if a.target is not None else have + a.add
    print(f"dane: {root}\nmasz {have} slajdów, docelowo {target}")

    if not a.no_download:
        cmd = ["uv", "run", "python", "-m", "histopathology_pnw.camelyon17_download",
               "--max-slides", str(target)]
        if a.centers:
            cmd += ["--centers", *map(str, a.centers)]
        run(cmd)
    if a.only_download:
        return

    if not a.keep_split:  # zmienił się zbiór slajdów, więc podział i kafle liczymy od nowa
        for rel in ("configs/camelyon17_split.json",
                    "data/processed/camelyon17/tiles_manifest.csv",
                    "data/processed/camelyon17/tiles_params.json"):
            (repo / rel).unlink(missing_ok=True)
            print("usunięto:", rel)

    run(["uv", "run", "--with", "nbconvert", "jupyter", "nbconvert", "--to", "notebook", "--execute",
         "--inplace", "--ExecutePreprocessor.timeout=-1", NB01], env={"C17_DOWNLOAD": "0"})
    run(["uv", "run", "python", "-m", "histopathology_pnw.datasets.camelyon17",
         "--per-group", str(a.per_group), "--force"])
    print("\ngotowe. Maski: data/processed/camelyon17, kafle: data/processed/camelyon17/tiles")


if __name__ == "__main__":
    main()
