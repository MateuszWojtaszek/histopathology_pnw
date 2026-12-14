"""Zgodność wsteczna: to samo co `al.train --dataset camelyon17` (istniejące komendy i sbatch działają dalej)."""
import sys

from histopathology_pnw.al.train import main

if __name__ == "__main__":
    main(["--dataset", "camelyon17", *sys.argv[1:]])
