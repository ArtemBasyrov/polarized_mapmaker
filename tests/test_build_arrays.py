"""Structural tests for the joint AtA blocks and Atd built by build_arrays."""

from __future__ import annotations

import healpy as hp
import numpy as np
import pytest

from polarized_mapmaker.build_arrays import build_arrays, load_arrays


@pytest.mark.parametrize("fixture_name", ["synthetic_run", "synthetic_run_with_hwp"])
def test_blocks_are_square_and_symmetric(request, fixture_name):
    """Each of the 6 blocks must be (npix, npix) and symmetric."""
    data = request.getfixturevalue(fixture_name)
    cfg = data["cfg"]
    blocks, atd = build_arrays(cfg)

    npix = hp.nside2npix(cfg.nside)
    assert atd.shape == (3, npix)

    for key in cfg.block_keys:
        block = blocks[key]
        assert block.shape == (npix, npix), f"{key} has shape {block.shape}"
        # symmetry check on dense difference (small nside, so this is fine)
        diff = (block - block.T).toarray()
        assert np.max(np.abs(diff)) < 1e-6, (
            f"{key} is not symmetric (max |B - B.T| = {np.max(np.abs(diff)):.2e})"
        )


def test_atd_matches_explicit_bincount(synthetic_run):
    """Atd_I/Q/U computed by build_arrays must match a direct bincount reference."""
    cfg = synthetic_run["cfg"]
    blocks, atd = build_arrays(cfg)
    npix = hp.nside2npix(cfg.nside)

    expected = np.zeros_like(atd)
    for day in range(cfg.start_day, cfg.end_day):
        theta = np.load(f"{cfg.folder_scan}theta_{day}.npy")
        phi = np.load(f"{cfg.folder_scan}phi_{day}.npy")
        psi = np.load(f"{cfg.folder_scan}psi_{day}.npy")
        tod = np.load(f"{cfg.folder_tod}tod_day_{day}.npy")
        pixels, weights = hp.get_interp_weights(cfg.nside, theta, phi)
        c = np.cos(2.0 * psi)
        s = np.sin(2.0 * psi)
        flat_pix = pixels.ravel()
        wd = weights * tod
        expected[0] += np.bincount(flat_pix, weights=wd.ravel(), minlength=npix)
        expected[1] += np.bincount(flat_pix, weights=(wd * c).ravel(), minlength=npix)
        expected[2] += np.bincount(flat_pix, weights=(wd * s).ravel(), minlength=npix)

    np.testing.assert_allclose(atd, expected, atol=1e-10, rtol=1e-10)


def test_atd_zero_signal_gives_zero(synthetic_run, tmp_path, make_cfg):
    """If the TOD is identically zero, Atd must be zero."""
    cfg = synthetic_run["cfg"]
    # Overwrite TOD files with zeros (keep pointing intact).
    for day in range(cfg.start_day, cfg.end_day):
        n = np.load(f"{cfg.folder_tod}tod_day_{day}.npy").shape[0]
        np.save(f"{cfg.folder_tod}tod_day_{day}.npy", np.zeros(n, dtype=np.float64))

    cfg_zero = make_cfg(cfg, suffix="_zero")
    _, atd = build_arrays(cfg_zero)
    assert np.max(np.abs(atd)) == pytest.approx(0.0, abs=1e-12)


def test_load_arrays_round_trips(synthetic_run):
    """Save then reload — blocks must come back equal."""
    cfg = synthetic_run["cfg"]
    blocks, atd = build_arrays(cfg)
    blocks_r, atd_r = load_arrays(cfg)

    np.testing.assert_array_equal(atd, atd_r)
    for key in cfg.block_keys:
        diff = (blocks[key] - blocks_r[key]).toarray()
        assert np.max(np.abs(diff)) == pytest.approx(0.0, abs=1e-6)


def test_tod_shape_mismatch_raises(synthetic_run):
    """A (3, N) TOD file should be rejected by the loader with a clear error."""
    from polarized_mapmaker.build_arrays import _load_day

    cfg = synthetic_run["cfg"]
    day = cfg.start_day
    n = np.load(f"{cfg.folder_tod}tod_day_{day}.npy").shape[0]
    np.save(f"{cfg.folder_tod}tod_day_{day}.npy", np.zeros((3, n), dtype=np.float64))

    with pytest.raises(ValueError, match="expects 1-D TOD"):
        _load_day(day, cfg)
