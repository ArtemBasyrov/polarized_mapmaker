"""
Build the joint polarized mapmaking matrices (serial, two-pass design).

Single-process, cyclical loop suited for a NERSC login node. The previous
worker-pool implementation OOM'd because it (a) built 6 independent CSR
matrices per day and (b) accumulated them via ``running + day_csr`` — each
``+`` allocating a fresh CSR the size of the running total, on 6 blocks
simultaneously, with extra IPC copies from ``ProcessPoolExecutor``.

This version exploits the fact that **all 6 blocks share the same (row, col)
sparsity pattern** because pointing is identical across Stokes. We store
**one** ``(indices, indptr)`` structure and 6 dense ``data`` arrays, and we
accumulate values in place — no CSR addition anywhere on the hot path.

Pass 1 (pointing-only, no TOD I/O):
    Union the per-day (row, col) pair set into one sorted ``int64`` key
    array ``pattern_keys``. ``indices`` and ``indptr`` are derived from it.

Pass 2:
    For each day, compute the 6 value vectors (II, IQ, IU, QQ, QU, UU)
    sharing one shared (rows, cols) sort. ``np.searchsorted`` maps each
    day-pair to its slot in the shared structure; ``np.bincount`` does the
    dedup-sum into a float64 transient, which is added to the float32
    per-block accumulator. Atd is built in this same pass.

Outputs (written to ``config.folder_output``) are byte-compatible with the
previous design:

    AtA_<key><suffix>.npz    -- 6 sparse CSR matrices, float32
    Atd<suffix>.npy          -- (3, npix) float64
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Tuple

import healpy as hp
import numpy as np
import scipy.sparse as sp
from tqdm import tqdm

from .config import PolarizedMapmakerConfig

BlockDict = Dict[str, sp.csr_matrix]

# 16 (i, j) bilinear neighbour pairs — shared by all blocks.
_I_IDX = np.repeat(np.arange(4), 4)
_J_IDX = np.tile(np.arange(4), 4)


# ---------------------------------------------------------------------------
# Per-day I/O helpers
# ---------------------------------------------------------------------------


def _load_hwp_angle_for_day(day: int, n_samples: int, cfg: PolarizedMapmakerConfig) -> np.ndarray:
    """Return phi_HWP per sample for one day.

    If ``cfg.folder_hwp`` contains ``hwp_day_<day>.npy``, that file overrides
    the analytic schedule. Otherwise the angle is computed as
    ``2*pi*f_hwp * (day*86400 + i/fsamp) + phi0``.
    """
    if cfg.folder_hwp is not None:
        path = Path(cfg.folder_hwp) / f"hwp_day_{day}.npy"
        if path.exists():
            arr = np.load(path, mmap_mode="r")
            if arr.shape != (n_samples,):
                raise ValueError(f"HWP file {path} has shape {arr.shape}, expected ({n_samples},)")
            return np.asarray(arr, dtype=np.float64)

    dt = 1.0 / cfg.sample_rate_hz
    t_rel = day * cfg.hwp_day_seconds + np.arange(n_samples) * dt
    return (2.0 * np.pi * cfg.hwp_frequency_hz * t_rel + cfg.hwp_initial_phase_rad).astype(
        np.float64
    )


def _load_pointing(day: int, cfg: PolarizedMapmakerConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Pass 1 only needs (theta, phi)."""
    folder_scan = Path(cfg.folder_scan)
    theta = np.load(folder_scan / f"theta_{day}.npy", mmap_mode="r")
    phi = np.load(folder_scan / f"phi_{day}.npy", mmap_mode="r")
    return (
        np.asarray(theta, dtype=np.float64),
        np.asarray(phi, dtype=np.float64),
    )


def _load_day(
    day: int, cfg: PolarizedMapmakerConfig
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pass 2 needs (theta, phi, psi, tod)."""
    folder_scan = Path(cfg.folder_scan)
    theta = np.load(folder_scan / f"theta_{day}.npy", mmap_mode="r")
    phi = np.load(folder_scan / f"phi_{day}.npy", mmap_mode="r")
    psi = np.load(folder_scan / f"psi_{day}.npy", mmap_mode="r")
    tod = np.load(Path(cfg.folder_tod) / f"tod_day_{day}.npy", mmap_mode="r")
    if tod.ndim != 1:
        raise ValueError(
            f"Polarized mapmaker expects 1-D TOD; got shape {tod.shape} for day {day}. "
            "See ``tod_to_furax._combine_iqu_to_signal`` for combining (3, N) inputs."
        )
    return (
        np.asarray(theta, dtype=np.float64),
        np.asarray(phi, dtype=np.float64),
        np.asarray(psi, dtype=np.float64),
        np.asarray(tod, dtype=np.float64),
    )


def _compute_phi_eff(
    psi: np.ndarray, day: int, n_samples: int, cfg: PolarizedMapmakerConfig
) -> np.ndarray:
    """Effective polarimeter angle phi_t (radians)."""
    if not cfg.use_hwp:
        return psi
    hwp = _load_hwp_angle_for_day(day, n_samples, cfg)
    return psi + 2.0 * hwp


# ---------------------------------------------------------------------------
# Pass 1: union sparsity pattern
# ---------------------------------------------------------------------------


def _build_pattern(
    cfg: PolarizedMapmakerConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the union (row, col) pattern across all days.

    Returns ``(pattern_keys, indices, indptr)``:
        pattern_keys : (nnz,)  int64, sorted ascending, with
                       pattern_keys[k] = row(k) * npix + col(k)
        indices      : (nnz,)  int32, == pattern_keys % npix
        indptr       : (npix+1,) int32 (or int64 if nnz > 2**31)
    """
    npix = hp.nside2npix(cfg.nside)
    days = list(range(cfg.start_day, cfg.end_day))

    print(
        f"[polarized_mapmaker] pass 1/2: building sparsity pattern "
        f"(nside={cfg.nside}, npix={npix:,}, days={len(days)})"
    )

    running = np.empty(0, dtype=np.int64)
    for day in tqdm(days, desc="Pattern"):
        theta, phi = _load_pointing(day, cfg)
        pixels, _ = hp.get_interp_weights(cfg.nside, theta, phi)
        del theta, phi
        pixels = pixels.astype(np.int32, copy=False)
        rows = pixels[_I_IDX].ravel()
        cols = pixels[_J_IDX].ravel()
        del pixels

        day_keys = rows.astype(np.int64) * np.int64(npix) + cols.astype(np.int64)
        del rows, cols
        day_unique = np.unique(day_keys)
        del day_keys

        # Both inputs are sorted-unique; np.unique on concat re-merges them.
        running = np.unique(np.concatenate([running, day_unique]))
        del day_unique

    pattern_keys = running
    nnz = pattern_keys.size

    # Derive CSR (indices, indptr) from the sorted keys.
    indices = (pattern_keys % np.int64(npix)).astype(np.int32)
    rows_per_entry = pattern_keys // np.int64(npix)
    counts = np.bincount(rows_per_entry, minlength=npix)
    del rows_per_entry
    indptr_dtype = np.int64 if nnz > np.iinfo(np.int32).max else np.int32
    indptr = np.empty(npix + 1, dtype=indptr_dtype)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    del counts

    pattern_gb = (pattern_keys.nbytes + indices.nbytes + indptr.nbytes) / 1e9
    print(f"[polarized_mapmaker] pattern done: nnz={nnz:,} ({pattern_gb:.2f} GB structure)")
    return pattern_keys, indices, indptr


# ---------------------------------------------------------------------------
# Pass 2: 6 data arrays + Atd
# ---------------------------------------------------------------------------


def _build_values(
    cfg: PolarizedMapmakerConfig,
    pattern_keys: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Accumulate the 6 data arrays (float32) and Atd (float64)."""
    npix = hp.nside2npix(cfg.nside)
    nnz = pattern_keys.size
    days = list(range(cfg.start_day, cfg.end_day))

    data_blocks: Dict[str, np.ndarray] = {
        key: np.zeros(nnz, dtype=np.float32) for key in cfg.block_keys
    }
    atd = np.zeros((3, npix), dtype=np.float64)

    data_gb = sum(a.nbytes for a in data_blocks.values()) / 1e9
    print(
        f"[polarized_mapmaker] pass 2/2: accumulating 6 blocks + Atd "
        f"({data_gb:.2f} GB for data, HWP={'on' if cfg.use_hwp else 'off'})"
    )

    for day in tqdm(days, desc="Values"):
        theta, phi, psi, tod = _load_day(day, cfg)
        n = tod.size

        phi_eff = _compute_phi_eff(psi, day, n, cfg)
        del psi
        c = np.cos(2.0 * phi_eff)
        s = np.sin(2.0 * phi_eff)
        del phi_eff

        pixels, weights = hp.get_interp_weights(cfg.nside, theta, phi)
        pixels = pixels.astype(np.int32, copy=False)
        del theta, phi

        # --- Atd (bincount over flat pixels) -------------------------------
        flat_pix = pixels.ravel()
        wd = weights * tod
        atd[0] += np.bincount(flat_pix, weights=wd.ravel(), minlength=npix)
        atd[1] += np.bincount(flat_pix, weights=(wd * c).ravel(), minlength=npix)
        atd[2] += np.bincount(flat_pix, weights=(wd * s).ravel(), minlength=npix)
        del wd, flat_pix, tod

        # --- AtA blocks: shared slot lookup --------------------------------
        rows = pixels[_I_IDX].ravel()
        cols = pixels[_J_IDX].ravel()
        del pixels

        day_keys = rows.astype(np.int64) * np.int64(npix) + cols.astype(np.int64)
        del rows, cols
        # Every day_key is guaranteed to be in pattern_keys (pass 1 took the
        # union), so searchsorted returns the exact slot.
        slots = np.searchsorted(pattern_keys, day_keys)
        del day_keys

        ww = weights[_I_IDX] * weights[_J_IDX]  # (16, n) float64
        del weights

        # Multipliers per block, broadcast across the 16-pair axis.
        # Compute c*c, c*s, s*s once.
        cc = c * c
        cs = c * s
        ss = s * s
        block_multipliers = {
            "II": None,  # ww only
            "IQ": c,
            "IU": s,
            "QQ": cc,
            "QU": cs,
            "UU": ss,
        }
        del c, s, cc, cs, ss

        for key in cfg.block_keys:
            mul = block_multipliers[key]
            if mul is None:
                vals = ww.ravel()
            else:
                vals = (ww * mul[np.newaxis, :]).ravel()
            # bincount tmp is float64 of length nnz (the dominant transient).
            tmp = np.bincount(slots, weights=vals, minlength=nnz)
            del vals
            data_blocks[key] += tmp.astype(np.float32, copy=False)
            del tmp
        del ww, slots, block_multipliers

    return data_blocks, atd


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def build_arrays(cfg: PolarizedMapmakerConfig) -> Tuple[BlockDict, np.ndarray]:
    """Build the polarized AtA blocks and Atd. Returns and saves them."""
    out_dir = Path(cfg.folder_output)
    out_dir.mkdir(parents=True, exist_ok=True)
    npix = hp.nside2npix(cfg.nside)

    t0 = time.time()
    pattern_keys, indices, indptr = _build_pattern(cfg)
    t1 = time.time()
    print(f"[polarized_mapmaker] pass 1 done in {(t1 - t0) / 60:.1f} min")

    data_blocks, atd = _build_values(cfg, pattern_keys)
    del pattern_keys
    t2 = time.time()
    print(
        f"[polarized_mapmaker] pass 2 done in {(t2 - t1) / 60:.1f} min "
        f"(total {(t2 - t0) / 60:.1f} min)"
    )

    # --- Save ---------------------------------------------------------------
    atd_path = out_dir / f"Atd{cfg.suffix}.npy"
    np.save(atd_path, atd)
    print(f"[polarized_mapmaker] saved {atd_path} ({atd.nbytes / 1e6:.1f} MB)")

    blocks: BlockDict = {}
    for key in cfg.block_keys:
        # Zero-copy CSR view onto the per-block data and the shared structure.
        csr = sp.csr_matrix((data_blocks[key], indices, indptr), shape=(npix, npix), copy=False)
        block_path = out_dir / f"AtA_{key}{cfg.suffix}.npz"
        sp.save_npz(block_path, csr)
        mb = (csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes) / 1e6
        print(f"[polarized_mapmaker] saved {block_path} ({csr.nnz:,} nnz, {mb:.0f} MB)")
        blocks[key] = csr

    return blocks, atd


def load_arrays(cfg: PolarizedMapmakerConfig) -> Tuple[BlockDict, np.ndarray]:
    """Load previously-built AtA blocks and Atd from disk."""
    out_dir = Path(cfg.folder_output)
    atd = np.load(out_dir / f"Atd{cfg.suffix}.npy")
    blocks = {key: sp.load_npz(out_dir / f"AtA_{key}{cfg.suffix}.npz") for key in cfg.block_keys}
    return blocks, atd
