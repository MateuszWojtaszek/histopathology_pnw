from histopathology_pnw.al import pool_loop
from histopathology_pnw.config import Settings
from histopathology_pnw.datasets.registry import Camelyon17


def oracle_tile_masks(oracle, tile_ids):
    return pool_loop.oracle_cache_masks(oracle, Camelyon17(), tile_ids, Settings().outputs_dir / "oracle_masks")


def oracle_self_consistency(oracle, tile_ids, ref_masks):
    return pool_loop.oracle_self_consistency(oracle, tile_ids, ref_masks, Camelyon17().read_image)
