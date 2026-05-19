"""
Joint (I, Q, U) CG solver for the polarized mapmaker.

Treats the 3 Stokes maps as a single (3*npix) vector and applies the block
operator

    [ A_II  A_IQ  A_IU ]   [ I ]   [ Atd_I ]
    [ A_IQ  A_QQ  A_QU ] * [ Q ] = [ Atd_Q ]
    [ A_IU  A_QU  A_UU ]   [ U ]   [ Atd_U ]

(each block is symmetric, so off-diagonal blocks appear without transpose).

Preconditioner: per-pixel inverse of the 3x3 matrix formed by the diagonals
of the six blocks. Standard choice for polarized mapmaking; converges far
faster than diagonal-only preconditioning when polarization angle coverage
is non-degenerate.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Tuple

import healpy as hp
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, cg

from .config import PolarizedMapmakerConfig

BlockDict = Dict[str, sp.csr_matrix]


# ---------------------------------------------------------------------------
# Operator and preconditioner
# ---------------------------------------------------------------------------


def _make_ata_operator(blocks: BlockDict, npix: int) -> LinearOperator:
    """Wrap the 6-block AtA action as a (3*npix, 3*npix) LinearOperator."""
    A_II = blocks["II"]
    A_IQ = blocks["IQ"]
    A_IU = blocks["IU"]
    A_QQ = blocks["QQ"]
    A_QU = blocks["QU"]
    A_UU = blocks["UU"]

    def matvec(v: np.ndarray) -> np.ndarray:
        x = v.reshape(3, npix)
        out = np.empty_like(x)
        out[0] = A_II @ x[0] + A_IQ @ x[1] + A_IU @ x[2]
        out[1] = A_IQ @ x[0] + A_QQ @ x[1] + A_QU @ x[2]
        out[2] = A_IU @ x[0] + A_QU @ x[1] + A_UU @ x[2]
        return out.ravel()

    return LinearOperator((3 * npix, 3 * npix), matvec=matvec, dtype=np.float64)


def _make_block_preconditioner(blocks: BlockDict, npix: int) -> LinearOperator:
    """Per-pixel 3x3 block-diagonal preconditioner."""
    d_II = blocks["II"].diagonal().astype(np.float64)
    d_IQ = blocks["IQ"].diagonal().astype(np.float64)
    d_IU = blocks["IU"].diagonal().astype(np.float64)
    d_QQ = blocks["QQ"].diagonal().astype(np.float64)
    d_QU = blocks["QU"].diagonal().astype(np.float64)
    d_UU = blocks["UU"].diagonal().astype(np.float64)

    M = np.zeros((npix, 3, 3), dtype=np.float64)
    M[:, 0, 0] = d_II
    M[:, 0, 1] = d_IQ
    M[:, 0, 2] = d_IU
    M[:, 1, 0] = d_IQ
    M[:, 1, 1] = d_QQ
    M[:, 1, 2] = d_QU
    M[:, 2, 0] = d_IU
    M[:, 2, 1] = d_QU
    M[:, 2, 2] = d_UU

    # Invertible pixels: 3x3 must be non-singular. det > epsilon is a robust
    # cheap check; pixels with degenerate angle coverage get an identity block,
    # which is harmless because their Atd entries are tiny.
    det = np.linalg.det(M)
    invertible = np.isfinite(det) & (np.abs(det) > 1e-30) & (d_II > 0)

    M_inv = np.zeros_like(M)
    M_inv[invertible] = np.linalg.inv(M[invertible])
    # Identity fallback for unhit / degenerate pixels.
    M_inv[~invertible] = np.eye(3)
    print(
        f"[polarized_mapmaker] preconditioner: "
        f"{invertible.sum():,} / {npix:,} pixels invertible "
        f"({100.0 * invertible.sum() / npix:.2f}%)"
    )

    def matvec(v: np.ndarray) -> np.ndarray:
        x = v.reshape(3, npix)
        # out[s, p] = sum_t M_inv[p, s, t] * x[t, p]
        out = np.einsum("pst,tp->sp", M_inv, x)
        return out.ravel()

    return LinearOperator((3 * npix, 3 * npix), matvec=matvec, dtype=np.float64)


# ---------------------------------------------------------------------------
# CG solve
# ---------------------------------------------------------------------------


def solve_joint(
    blocks: BlockDict, atd: np.ndarray, cfg: PolarizedMapmakerConfig
) -> Tuple[np.ndarray, int]:
    """Solve the joint polarized system. Returns (maps (3, npix), cg info)."""
    npix = atd.shape[1]
    A = _make_ata_operator(blocks, npix)
    M = _make_block_preconditioner(blocks, npix)

    rhs = atd.ravel()
    rhs_norm = np.linalg.norm(rhs)
    iteration = [0]
    t0 = time.time()

    def callback(x: np.ndarray) -> None:
        iteration[0] += 1
        if iteration[0] % cfg.cg_log_every == 0:
            res = np.linalg.norm(rhs - A @ x) / rhs_norm
            elapsed = time.time() - t0
            print(
                f"  CG iter {iteration[0]:4d}  rel. residual {res:.3e}  (elapsed {elapsed:.1f} s)"
            )

    print(
        f"[polarized_mapmaker] starting joint IQU CG: "
        f"rtol={cfg.cg_rtol:.1e}, maxiter={cfg.cg_maxiter}, "
        f"size={3 * npix:,}"
    )
    x, info = cg(
        A,
        rhs,
        M=M,
        atol=0.0,
        rtol=cfg.cg_rtol,
        maxiter=cfg.cg_maxiter,
        callback=callback,
    )

    if info == 0:
        print(f"[polarized_mapmaker] CG converged in {iteration[0]} iterations")
    elif info > 0:
        print(
            f"[polarized_mapmaker] CG did not converge in {info} iterations "
            f"({iteration[0]} callbacks logged)"
        )
    else:
        print(f"[polarized_mapmaker] CG illegal input (info={info})")

    maps = x.reshape(3, npix)
    return maps, info


def write_map(maps: np.ndarray, cfg: PolarizedMapmakerConfig) -> Path:
    """Write the (I, Q, U) solution as a HEALPix FITS map. Unhit pixels -> UNSEEN."""
    out_path = Path(cfg.folder_output) / cfg.output_map_filename
    out_path.parent.mkdir(parents=True, exist_ok=True)

    masked = maps.copy()
    hit = np.any(maps != 0, axis=0)
    masked[:, ~hit] = hp.UNSEEN
    hp.write_map(out_path, masked, overwrite=True)
    print(f"[polarized_mapmaker] wrote {out_path}")
    return out_path
