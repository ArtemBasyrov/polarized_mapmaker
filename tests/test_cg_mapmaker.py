"""Tests for the joint IQU CG solver and its block preconditioner."""

from __future__ import annotations

import healpy as hp
import numpy as np
import pytest

from polarized_mapmaker.build_arrays import build_arrays
from polarized_mapmaker.cg_mapmaker import (
    _make_ata_operator,
    _make_block_preconditioner,
    solve_joint,
    write_map,
)


def _hit_mask(blocks):
    """Pixels with non-zero hit count (diag of A_II > 0)."""
    return np.asarray(blocks["II"].diagonal()) > 0


@pytest.mark.parametrize("fixture_name", ["synthetic_run", "synthetic_run_with_hwp"])
def test_cg_recovers_input_sky(request, fixture_name):
    """The joint CG should recover the input maps on hit pixels."""
    data = request.getfixturevalue(fixture_name)
    cfg = data["cfg"]
    truth = data["truth"]

    blocks, atd = build_arrays(cfg)
    maps, info = solve_joint(blocks, atd, cfg)
    assert info == 0, f"CG did not converge (info={info})"

    hit = _hit_mask(blocks)
    # Tolerance reflects float32 storage of the sparse AtA blocks: each
    # mat-vec loses ~7 digits, so a CG that converges to 1e-10 still leaves
    # ~1e-5 relative error on the recovered maps. Production builds at
    # higher nside hit pixels many more times and converge tighter.
    for s in range(3):
        np.testing.assert_allclose(maps[s, hit], truth[s, hit], atol=5e-5, rtol=5e-5)


def test_ata_operator_matches_explicit_block_mul(synthetic_run):
    """The LinearOperator must apply the full 3x3 block product correctly."""
    cfg = synthetic_run["cfg"]
    blocks, _ = build_arrays(cfg)
    npix = hp.nside2npix(cfg.nside)

    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, npix))
    A = _make_ata_operator(blocks, npix)
    y = (A @ x.ravel()).reshape(3, npix)

    expected = np.empty_like(x)
    expected[0] = blocks["II"] @ x[0] + blocks["IQ"] @ x[1] + blocks["IU"] @ x[2]
    expected[1] = blocks["IQ"] @ x[0] + blocks["QQ"] @ x[1] + blocks["QU"] @ x[2]
    expected[2] = blocks["IU"] @ x[0] + blocks["QU"] @ x[1] + blocks["UU"] @ x[2]
    np.testing.assert_allclose(y, expected, atol=1e-10, rtol=1e-10)


def test_preconditioner_inverts_diagonal_blocks_on_hit_pixels(synthetic_run):
    """For each hit pixel, M(AtA_diag) must be the inverse of the per-pixel 3x3."""
    cfg = synthetic_run["cfg"]
    blocks, _ = build_arrays(cfg)
    npix = hp.nside2npix(cfg.nside)

    M = _make_block_preconditioner(blocks, npix)
    hit = _hit_mask(blocks)
    assert hit.sum() > 0

    diag_matrix = np.zeros((npix, 3, 3), dtype=np.float64)
    diag_matrix[:, 0, 0] = blocks["II"].diagonal()
    diag_matrix[:, 0, 1] = diag_matrix[:, 1, 0] = blocks["IQ"].diagonal()
    diag_matrix[:, 0, 2] = diag_matrix[:, 2, 0] = blocks["IU"].diagonal()
    diag_matrix[:, 1, 1] = blocks["QQ"].diagonal()
    diag_matrix[:, 1, 2] = diag_matrix[:, 2, 1] = blocks["QU"].diagonal()
    diag_matrix[:, 2, 2] = blocks["UU"].diagonal()

    # Probe with a unit vector on each (stokes, pixel) coordinate over hit pixels.
    rng = np.random.default_rng(1)
    sample_pixels = np.flatnonzero(hit)
    sample_pixels = rng.choice(sample_pixels, size=min(20, sample_pixels.size), replace=False)

    for p in sample_pixels:
        # M @ diag_matrix[p] should be identity (per-pixel inverse).
        v = np.zeros((3, npix))
        v[:, p] = np.array([1.0, 2.0, -3.0])
        out = (M @ v.ravel()).reshape(3, npix)[:, p]
        expected = np.linalg.solve(diag_matrix[p], np.array([1.0, 2.0, -3.0]))
        np.testing.assert_allclose(out, expected, atol=1e-8, rtol=1e-8)


def test_preconditioner_identity_on_unhit_pixels(synthetic_run):
    """Unhit pixels must get the identity preconditioner block (no NaNs)."""
    cfg = synthetic_run["cfg"]
    blocks, _ = build_arrays(cfg)
    npix = hp.nside2npix(cfg.nside)
    M = _make_block_preconditioner(blocks, npix)

    hit = _hit_mask(blocks)
    unhit = np.flatnonzero(~hit)
    if unhit.size == 0:
        pytest.skip("synthetic_run has no unhit pixels at this nside")

    p = int(unhit[0])
    v = np.zeros((3, npix))
    v[:, p] = np.array([1.0, 2.0, -3.0])
    out = (M @ v.ravel()).reshape(3, npix)[:, p]
    # Identity fallback => output equals input on unhit pixels.
    np.testing.assert_allclose(out, np.array([1.0, 2.0, -3.0]))
    assert np.all(np.isfinite(out))


def test_write_map_masks_unhit_with_UNSEEN(synthetic_run, tmp_path):
    cfg = synthetic_run["cfg"]
    blocks, atd = build_arrays(cfg)
    maps, info = solve_joint(blocks, atd, cfg)
    assert info == 0

    # Force a sentinel pattern: zero an arbitrary pixel column and check that
    # write_map flags it as UNSEEN.
    maps_in = maps.copy()
    maps_in[:, 0] = 0.0
    cfg_local = cfg
    out_path = write_map(maps_in, cfg_local)
    assert out_path.exists()
    read_back = hp.read_map(out_path, field=(0, 1, 2))
    read_back = np.asarray(read_back)
    assert np.all(read_back[:, 0] == hp.UNSEEN)
