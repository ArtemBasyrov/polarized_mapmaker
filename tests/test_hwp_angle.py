"""Tests for the HWP-angle helper inside polarized_mapmaker.build_arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from polarized_mapmaker.build_arrays import (
    _compute_phi_eff,
    _load_hwp_angle_for_day,
)


def _cfg(use_hwp=True, folder_hwp=None, fsamp=19.0, f_hwp=46.0 / 60.0, phi0=0.0):
    from polarized_mapmaker.config import PolarizedMapmakerConfig

    return PolarizedMapmakerConfig(
        use_hwp=use_hwp,
        folder_hwp=folder_hwp,
        sample_rate_hz=fsamp,
        hwp_frequency_hz=f_hwp,
        hwp_initial_phase_rad=phi0,
    )


def test_phi_eff_passes_through_psi_when_hwp_off():
    cfg = _cfg(use_hwp=False)
    psi = np.linspace(0.0, 1.0, 100)
    out = _compute_phi_eff(psi, day=0, n_samples=psi.size, cfg=cfg)
    np.testing.assert_array_equal(out, psi)


def test_phi_eff_adds_two_phi_hwp_when_hwp_on():
    cfg = _cfg(use_hwp=True)
    psi = np.linspace(0.0, 0.5, 50)
    out = _compute_phi_eff(psi, day=2, n_samples=psi.size, cfg=cfg)
    expected_hwp = _load_hwp_angle_for_day(2, psi.size, cfg)
    np.testing.assert_allclose(out, psi + 2.0 * expected_hwp)


def test_analytic_hwp_schedule_matches_continuous_time_origin():
    """Day index translates to a continuous time origin: t = day*86400 + i/fsamp."""
    cfg = _cfg(use_hwp=True, fsamp=10.0, f_hwp=0.5, phi0=0.1)
    n = 200
    a = _load_hwp_angle_for_day(0, n, cfg)
    b = _load_hwp_angle_for_day(1, n, cfg)
    dt = 1.0 / cfg.sample_rate_hz
    expected_b = (
        2.0 * np.pi * cfg.hwp_frequency_hz * (86400.0 + np.arange(n) * dt)
        + cfg.hwp_initial_phase_rad
    ).astype(np.float64)
    np.testing.assert_allclose(b, expected_b)
    # Day 0 should start at phi0 exactly.
    assert a[0] == pytest.approx(cfg.hwp_initial_phase_rad)


def test_hwp_file_overrides_config(tmp_path):
    """If hwp_day_<N>.npy exists, the loader must use the file rather than the schedule."""
    folder = tmp_path / "hwp"
    folder.mkdir()
    n = 64
    custom = np.linspace(-1.0, 1.0, n).astype(np.float64)
    np.save(folder / "hwp_day_3.npy", custom)

    cfg = _cfg(use_hwp=True, folder_hwp=str(folder))
    out = _load_hwp_angle_for_day(3, n, cfg)
    np.testing.assert_array_equal(out, custom)

    # Missing file for another day falls back to the analytic schedule.
    fallback = _load_hwp_angle_for_day(99, n, cfg)
    expected = (
        2.0 * np.pi * cfg.hwp_frequency_hz * (99 * 86400.0 + np.arange(n) / cfg.sample_rate_hz)
        + cfg.hwp_initial_phase_rad
    )
    np.testing.assert_allclose(fallback, expected)


def test_hwp_file_shape_mismatch_raises(tmp_path):
    folder = tmp_path / "hwp"
    folder.mkdir()
    np.save(folder / "hwp_day_0.npy", np.zeros(10, dtype=np.float64))
    cfg = _cfg(use_hwp=True, folder_hwp=str(folder))
    with pytest.raises(ValueError, match="expected"):
        _load_hwp_angle_for_day(0, n_samples=20, cfg=cfg)
