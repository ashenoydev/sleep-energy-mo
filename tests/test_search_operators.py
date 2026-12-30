"""Unit tests for Phase 3B custom evolutionary operators, repair, and LRU cache."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.energy.dag import EnergyDAG, MCUProfile, load_yaml_file
from src.features.registry import FEATURE_REGISTRY
from src.search.operators import (
    LRUFitnessCache,
    build_feature_blocks,
    build_seeded_population,
    deb_dominates,
    fast_non_dominated_sort,
    hypervolume,
    mask_sha1,
    modality_block_mutation,
    repair_mask,
    uniform_crossover,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_dag() -> EnergyDAG:
    cfg = load_yaml_file(REPO_ROOT / "configs" / "energy.yaml")
    mcu = MCUProfile.from_yaml(REPO_ROOT / "configs" / "mcu_profiles" / "nrf52840.yaml")
    return EnergyDAG(cfg, mcu)


def test_modality_block_mutation_toggles_full_block() -> None:
    blocks = build_feature_blocks(FEATURE_REGISTRY)
    assert "sensor:PPG" in blocks
    assert "sensor:ACC" in blocks
    assert any(k.startswith("dsp:") for k in blocks)

    rng = np.random.default_rng(7)
    base = np.zeros(len(FEATURE_REGISTRY), dtype=np.bool_)
    mutated, chosen = modality_block_mutation(base, blocks, rng, p_mod=1.0)
    assert chosen is not None
    idxs = blocks[chosen]
    # Starting from all-zeros, toggling a full block must turn every bit in that block ON
    assert bool(np.all(mutated[idxs]))
    # Bits outside the chosen block must remain unchanged
    other = np.ones(len(FEATURE_REGISTRY), dtype=np.bool_)
    other[idxs] = False
    assert not bool(np.any(mutated[other]))

    # Re-applying on a block that is 100% active must turn the entire block OFF
    rng2 = np.random.default_rng(7)
    mutated_back, chosen2 = modality_block_mutation(mutated, blocks, rng2, p_mod=1.0)
    assert chosen2 == chosen
    assert not bool(np.any(mutated_back[idxs]))


def test_modality_block_mutation_disabled_when_p_mod_zero() -> None:
    blocks = build_feature_blocks(FEATURE_REGISTRY)
    rng = np.random.default_rng(123)
    m = rng.random(len(FEATURE_REGISTRY)) < 0.35
    for _ in range(50):
        out, chosen = modality_block_mutation(m, blocks, rng, p_mod=0.0)
        assert chosen is None
        assert np.array_equal(out, m)


def test_repair_enforces_nonempty_and_cross_consistency() -> None:
    n = len(FEATURE_REGISTRY)
    # All-zero mask must become non-empty with valid fallback
    empty = np.zeros(n, dtype=np.bool_)
    rep_empty = repair_mask(empty, FEATURE_REGISTRY)
    assert int(np.sum(rep_empty)) == 1

    # Orphan CROSS feature without ACC or PPG must be deactivated and replaced by fallback
    cross_only = np.zeros(n, dtype=np.bool_)
    cross_indices = [i for i, f in enumerate(FEATURE_REGISTRY) if f.sensor_group == "CROSS"]
    assert cross_indices
    for i in cross_indices:
        cross_only[i] = True
    rep_cross = repair_mask(cross_only, FEATURE_REGISTRY)
    assert not any(rep_cross[i] for i in cross_indices)
    assert int(np.sum(rep_cross)) >= 1


def test_seeded_population_includes_canonical_tiers() -> None:
    dag = _load_dag()
    rng = np.random.default_rng(42)
    pop = build_seeded_population(20, dag, rng)
    assert len(pop) == 20
    pop_hashes = {mask_sha1(m) for m in pop}
    canon = dag.canonical_masks()
    for name in ("acc_only", "non_optical", "acc_plus_ppg", "ppg_only", "full_set"):
        assert mask_sha1(canon[name]) in pop_hashes
    assert all(int(np.sum(m)) >= 1 for m in pop)


def test_lru_cache_hits_and_eviction() -> None:
    cache = LRUFitnessCache(max_size=2)
    m1 = np.array([True, False, False], dtype=np.bool_)
    m2 = np.array([False, True, False], dtype=np.bool_)
    m3 = np.array([False, False, True], dtype=np.bool_)
    h1, h2, h3 = mask_sha1(m1), mask_sha1(m2), mask_sha1(m3)

    assert cache.get(h1) is None
    cache.put(h1, {"f1": 0.5})
    assert cache.get(h1) == {"f1": 0.5}
    assert cache.hits == 1
    assert cache.misses == 1
    assert cache.hit_rate_pct == 50.0

    # Insert h2, access h1 so h2 becomes LRU, then insert h3 -> h2 evicted
    cache.put(h2, {"f1": 0.4})
    _ = cache.get(h1)
    cache.put(h3, {"f1": 0.3})
    assert h1 in cache
    assert h3 in cache
    assert h2 not in cache


def test_deb_domination_and_hypervolume_exact() -> None:
    # Feasible beats infeasible even if infeasible has better objectives
    assert deb_dominates(np.array([0.8, 0.8, 0.8]), 0.0, np.array([0.1, 0.1, 0.1]), 0.2)
    assert not deb_dominates(np.array([0.1, 0.1, 0.1]), 0.2, np.array([0.8, 0.8, 0.8]), 0.0)
    # Smaller violation wins among infeasible
    assert deb_dominates(np.array([0.9, 0.9, 0.9]), 0.1, np.array([0.1, 0.1, 0.1]), 0.5)

    F = np.array([[0.2, 0.5, 0.1], [0.5, 0.2, 0.2], [0.6, 0.6, 0.6]])
    V = np.array([0.0, 0.0, 0.0])
    fronts = fast_non_dominated_sort(F, V)
    assert set(fronts[0]) == {0, 1}
    assert fronts[1] == [2]

    # Exact 3D HV for single point (0.5, 0.5, 0.5) with ref (1,1,1) = 0.125
    assert np.isclose(hypervolume(np.array([[0.5, 0.5, 0.5]]), ref=(1.0, 1.0, 1.0)), 0.125)
    # Uniform crossover preserves length and boolean dtype
    rng = np.random.default_rng(0)
    c1, c2 = uniform_crossover(
        np.ones(10, dtype=np.bool_), np.zeros(10, dtype=np.bool_), rng, p_cross=1.0
    )
    assert c1.shape == (10,) and c2.shape == (10,)
    assert np.array_equal(c1, ~c2)
