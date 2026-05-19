"""
Tiny synthetic datasets shared across polarized_mapmaker tests.

A ``synthetic_run`` fixture writes per-day scan + TOD files to a tmp_path and
returns a populated ``PolarizedMapmakerConfig`` that points at them. Each
synthetic run uses a random low-nside HEALPix sky, a deterministic scan, and
the same polarimeter forward model the mapmaker reverses:

    d_t = sum_i w_i * (I[p_i] + Q[p_i] cos(2 phi_t) + U[p_i] sin(2 phi_t))

so that solving the system should recover the input maps up to CG tolerance
on hit pixels.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Tuple

import healpy as hp
import numpy as np
import pytest

# Make the mapmaking/ directory importable so ``import polarized_mapmaker`` works
# regardless of where pytest is invoked from.
_PKG_PARENT = Path(__file__).resolve().parents[2]
if str(_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT))

from polarized_mapmaker.config import PolarizedMapmakerConfig  # noqa: E402


NSIDE_SMALL = 8
NPIX_SMALL = hp.nside2npix(NSIDE_SMALL)


def _make_random_sky(nside: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    npix = hp.nside2npix(nside)
    return rng.standard_normal((3, npix)).astype(np.float64)


def _make_pointing(n_samples: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quasi-isotropic colatitude/longitude/polarization-angle stream."""
    rng = np.random.default_rng(seed)
    # cos(theta) ~ Uniform[-1, 1] gives an isotropic colatitude
    cos_theta = rng.uniform(-1.0, 1.0, size=n_samples)
    theta = np.arccos(cos_theta)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_samples)
    psi = rng.uniform(0.0, np.pi, size=n_samples)
    return theta, phi, psi


def _forward_project(
    nside: int,
    maps: np.ndarray,
    theta: np.ndarray,
    phi: np.ndarray,
    phi_eff: np.ndarray,
) -> np.ndarray:
    """TOD = sum_i w_i * (I[p_i] + Q[p_i] cos(2 phi_eff) + U[p_i] sin(2 phi_eff))."""
    pixels, weights = hp.get_interp_weights(nside, theta, phi)
    c = np.cos(2.0 * phi_eff)
    s = np.sin(2.0 * phi_eff)
    I, Q, U = maps
    # (4, N) values per neighbour
    vals = I[pixels] + Q[pixels] * c[np.newaxis] + U[pixels] * s[np.newaxis]
    return (weights * vals).sum(axis=0)


def _write_day_files(
    folder_scan: Path,
    folder_tod: Path,
    day: int,
    theta: np.ndarray,
    phi: np.ndarray,
    psi: np.ndarray,
    tod: np.ndarray,
) -> None:
    np.save(folder_scan / f"theta_{day}.npy", theta.astype(np.float64))
    np.save(folder_scan / f"phi_{day}.npy", phi.astype(np.float64))
    np.save(folder_scan / f"psi_{day}.npy", psi.astype(np.float64))
    np.save(folder_tod / f"tod_day_{day}.npy", tod.astype(np.float64))


@pytest.fixture
def synthetic_run(tmp_path):
    """Build a tiny multi-day synthetic dataset (HWP off) and return a config."""
    folder_scan = tmp_path / "scan"
    folder_tod = tmp_path / "tod"
    folder_out = tmp_path / "out"
    folder_scan.mkdir()
    folder_tod.mkdir()
    folder_out.mkdir()

    n_days = 2
    n_samples = 3000
    seed = 1234
    truth = _make_random_sky(NSIDE_SMALL, seed)

    for day in range(n_days):
        theta, phi, psi = _make_pointing(n_samples, seed + day + 1)
        tod = _forward_project(NSIDE_SMALL, truth, theta, phi, psi)
        _write_day_files(folder_scan, folder_tod, day, theta, phi, psi, tod)

    cfg = PolarizedMapmakerConfig(
        folder_scan=str(folder_scan) + "/",
        folder_tod=str(folder_tod) + "/",
        folder_output=str(folder_out) + "/",
        folder_hwp=None,
        suffix="_test",
        nside=NSIDE_SMALL,
        start_day=0,
        end_day=n_days,
        use_hwp=False,
        cg_rtol=1e-10,
        cg_maxiter=500,
        cg_log_every=1000,  # silence
        output_map_filename="solution.fits",
    )
    return {"cfg": cfg, "truth": truth, "n_samples": n_samples, "n_days": n_days}


@pytest.fixture
def synthetic_run_with_hwp(tmp_path):
    """Build a tiny synthetic dataset with HWP modulation on."""
    folder_scan = tmp_path / "scan"
    folder_tod = tmp_path / "tod"
    folder_out = tmp_path / "out"
    folder_hwp = tmp_path / "hwp"
    folder_scan.mkdir()
    folder_tod.mkdir()
    folder_out.mkdir()
    folder_hwp.mkdir()

    n_days = 2
    n_samples = 4000
    fsamp = 19.0
    f_hwp = 46.0 / 60.0
    phi0_hwp = 0.3
    seed = 4321
    truth = _make_random_sky(NSIDE_SMALL, seed)

    for day in range(n_days):
        theta, phi, psi = _make_pointing(n_samples, seed + day + 1)
        # Match the analytic schedule used by the mapmaker.
        dt = 1.0 / fsamp
        t_rel = day * 86400.0 + np.arange(n_samples) * dt
        hwp = (2.0 * np.pi * f_hwp * t_rel + phi0_hwp).astype(np.float64)
        phi_eff = psi + 2.0 * hwp
        tod = _forward_project(NSIDE_SMALL, truth, theta, phi, phi_eff)
        _write_day_files(folder_scan, folder_tod, day, theta, phi, psi, tod)
        # Write the HWP angle file so the mapmaker can pick it up via folder_hwp.
        np.save(folder_hwp / f"hwp_day_{day}.npy", hwp)

    cfg = PolarizedMapmakerConfig(
        folder_scan=str(folder_scan) + "/",
        folder_tod=str(folder_tod) + "/",
        folder_output=str(folder_out) + "/",
        folder_hwp=str(folder_hwp) + "/",
        suffix="_test_hwp",
        nside=NSIDE_SMALL,
        start_day=0,
        end_day=n_days,
        use_hwp=True,
        sample_rate_hz=fsamp,
        hwp_frequency_hz=f_hwp,
        hwp_initial_phase_rad=phi0_hwp,
        cg_rtol=1e-10,
        cg_maxiter=500,
        cg_log_every=1000,
        output_map_filename="solution_hwp.fits",
    )
    return {"cfg": cfg, "truth": truth, "n_samples": n_samples, "n_days": n_days}


@pytest.fixture
def make_cfg():
    """Helper to override fields on a base config inside individual tests."""

    def _factory(base: PolarizedMapmakerConfig, **overrides) -> PolarizedMapmakerConfig:
        return replace(base, **overrides)

    return _factory
