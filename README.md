# polarized_mapmaker

Joint (I, Q, U) CG mapmaker for CMB polarization, with optional half-wave-plate
(HWP) modulation. Designed to be light enough to run single-process on a NERSC
login node.

## Forward model

For a single-detector, polarized signal with bilinear HEALPix interpolation:

```
d_t = sum_{i=0..3} w_{t,i} * ( I[p_{t,i}]
                              + Q[p_{t,i}] * cos(2 phi_t)
                              + U[p_{t,i}] * sin(2 phi_t) )

phi_t = psi_t                        # HWP off
phi_t = psi_t + 2 * phi_HWP_t        # HWP on (ideal half-wave plate)
```

`(p_{t,i}, w_{t,i})` are the 4 HEALPix bilinear neighbours and weights returned
by `healpy.get_interp_weights`. `phi_HWP_t` can be supplied per day on disk or
computed analytically from a constant rotation frequency.

The mapmaking equation is the standard normal equation

```
( A^T A ) m = A^T d
```

solved per pixel for the joint (I, Q, U) Stokes vector. No noise weighting is
assumed (`N^{-1} = I`).

## What it builds

Six unique symmetric blocks of the `(3*npix, 3*npix)` system matrix `A^T A`
(II, IQ, IU, QQ, QU, UU) plus the right-hand side `A^T d` of shape
`(3, npix)`. CG is then run jointly on the 3-Stokes vector using a per-pixel
3×3 block preconditioner formed from the diagonals of the six blocks.

## Memory-efficient build

`build_arrays.py` is a **single-process, two-pass** design:

1. **Pass 1 (pointing-only)** unions every day's `(row, col)` pair set into one
   sorted `int64` `pattern_keys` array, then derives the CSR `indices` and
   `indptr`. No TOD I/O.
2. **Pass 2** allocates 6 `float32` `data` arrays sharing that single
   `(indices, indptr)` structure. For each day it computes the 6 value vectors
   from `(weights, cos(2φ), sin(2φ))`, looks up CSR slots via
   `np.searchsorted(pattern_keys, day_keys)`, and accumulates with
   `np.bincount`. Atd is built in the same pass.

No CSR addition is performed in the hot path, so the previous worker-pool
design's `running_csr + day_csr` blow-up (which doubled peak memory across
6 blocks) is gone.

Approximate peak RAM at `nside=1024`, full-year scan: ~18 GB
(pattern keys + 6 × data + one bincount transient + per-day temporaries).

## Install

```bash
pip install -e .
# or with the dev extras (pytest, ruff)
pip install -e ".[dev]"
```

Runtime dependencies: `numpy`, `scipy`, `healpy`, `tqdm`.

## Usage

### CLI

After `pip install -e .` you can run:

```bash
polarized-mapmaker --folder-scan /path/to/scan/ \
                   --folder-tod  /path/to/tod/  \
                   --folder-output /path/to/out/ \
                   --nside 1024 --start-day 0 --end-day 366 \
                   --use-hwp --hwp-frequency-hz 0.8
```

Stage flags:

* `--build-only` — build the 6 AtA blocks + Atd, save, exit.
* `--solve-only` — load existing blocks + Atd from `--folder-output` and run CG.
* (default) — build then solve in one process.

All `PolarizedMapmakerConfig` fields are exposed as `--kebab-case` flags by
`run_mapmaker.py`.

### Python

```python
from polarized_mapmaker import (
    PolarizedMapmakerConfig, build_arrays, solve_joint, write_map,
)

cfg = PolarizedMapmakerConfig(
    folder_scan="/path/to/scan/",
    folder_tod="/path/to/tod/",
    folder_output="/path/to/out/",
    nside=1024,
    start_day=0, end_day=366,
    use_hwp=True,
    hwp_frequency_hz=0.8,
)

blocks, atd = build_arrays(cfg)
maps, info = solve_joint(blocks, atd, cfg)
write_map(maps, cfg)
```

## Input files

Per day `D` in `[start_day, end_day)`:

| Path | Shape | dtype | Notes |
|------|-------|-------|-------|
| `folder_scan/theta_<D>.npy` | `(n_samples,)` | float64 | colatitude (rad) |
| `folder_scan/phi_<D>.npy`   | `(n_samples,)` | float64 | longitude (rad) |
| `folder_scan/psi_<D>.npy`   | `(n_samples,)` | float64 | polarimeter angle (rad) |
| `folder_tod/tod_day_<D>.npy` | `(n_samples,)` | float64 | combined single-detector TOD |
| `folder_hwp/hwp_day_<D>.npy` | `(n_samples,)` | float64 | optional, overrides analytic HWP schedule |

The TOD must be 1-D — combine `(3, N)` IQU inputs upstream
(see `tod_to_furax._combine_iqu_to_signal`).

## Outputs

Written to `folder_output`:

| File | Contents |
|------|----------|
| `AtA_II<suffix>.npz`  | sparse CSR, float32 |
| `AtA_IQ<suffix>.npz`  | sparse CSR, float32 |
| `AtA_IU<suffix>.npz`  | sparse CSR, float32 |
| `AtA_QQ<suffix>.npz`  | sparse CSR, float32 |
| `AtA_QU<suffix>.npz`  | sparse CSR, float32 |
| `AtA_UU<suffix>.npz`  | sparse CSR, float32 |
| `Atd<suffix>.npy`     | `(3, npix)` float64 |
| `<output_map_filename>` | HEALPix FITS map (I, Q, U) with `UNSEEN` on unhit pixels |

## Configuration

All fields of `PolarizedMapmakerConfig` (see `config.py`):

| Field | Default | Description |
|-------|---------|-------------|
| `folder_scan` | — | per-day `theta/phi/psi` `.npy` files |
| `folder_tod`  | — | per-day `tod_day_<N>.npy` (1-D float) |
| `folder_output` | — | where outputs are written / read |
| `folder_hwp` | `None` | optional override HWP angle files |
| `suffix` | `_pol_1024` | appended to output filenames |
| `nside` | `1024` | HEALPix nside |
| `start_day`, `end_day` | `0`, `366` | day range (half-open) |
| `use_hwp` | `False` | enable HWP modulation in `phi_t` |
| `sample_rate_hz` | `19.0` | sample rate for analytic HWP angle |
| `hwp_frequency_hz` | `48` | HWP rotation rate (Hz) |
| `hwp_initial_phase_rad` | `0.0` | analytic HWP phase offset |
| `hwp_day_seconds` | `86400.0` | time origin convention per day |
| `output_map_filename` | `polarized_solution_map.fits` | output FITS name |
| `cg_rtol` | `1e-8` | CG relative tolerance |
| `cg_maxiter` | `500` | CG iteration cap |
| `cg_log_every` | `10` | print residual every N iterations |

## Testing

```bash
pytest
```

The test suite uses small synthetic skies + scans at `nside=8` and asserts that
the 6 blocks are square and symmetric, Atd matches an explicit bincount
reference, save/load round-trips, and the HWP-on path is consistent.

## License

MIT — see [LICENSE](LICENSE).
