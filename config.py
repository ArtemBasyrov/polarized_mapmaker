"""
Configuration for the polarized mapmaker.

Edit values below or import ``PolarizedMapmakerConfig`` and override fields from
your own driver script.

Forward model (matches furax's LinearPolarizer @ HWP collapse):

    d_t = sum_{i=0..3} w_{t,i} * ( I[p_{t,i}]
                                   + Q[p_{t,i}] * cos(2 * phi_t)
                                   + U[p_{t,i}] * sin(2 * phi_t) )

where (p_{t,i}, w_{t,i}) are HEALPix bilinear interpolation neighbours and

    phi_t = psi_t                       (HWP off)
    phi_t = psi_t + 2 * phi_HWP_t       (HWP on, ideal half-wave plate)

phi_HWP_t is read from ``hwp_day_<N>.npy`` if present in ``folder_hwp``,
otherwise computed analytically from ``hwp_frequency_hz``, sample rate and
``hwp_initial_phase_rad``.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PolarizedMapmakerConfig:
    # --- I/O paths -----------------------------------------------------------
    # All path defaults are placeholders — supply real paths via the CLI flags
    # (``--folder-scan``, ``--folder-tod``, ``--folder-output``) or by
    # constructing ``PolarizedMapmakerConfig(...)`` directly.
    folder_scan: str = "./scan/"
    # Pre-combined single-detector TOD per day, shape (n_samples,) [float32/64].
    folder_tod: str = "./tod/"
    folder_output: str = "./arrays/"
    # Optional folder with per-day HWP angle arrays (hwp_day_<N>.npy). If a
    # file is present it overrides the analytic schedule for that day.
    folder_hwp: Optional[str] = None
    suffix: str = "_pol_1024"

    # --- Sky geometry --------------------------------------------------------
    nside: int = 1024
    start_day: int = 0
    end_day: int = 366

    # --- Polarimeter / HWP ---------------------------------------------------
    use_hwp: bool = False
    sample_rate_hz: float = 19.0  # used only when computing HWP angles
    hwp_frequency_hz: float = 48  # 48 RPM (LiteBIRD-like default) (0.8 Hz)
    hwp_initial_phase_rad: float = 0.0
    # Time origin convention matches tod_to_furax.py:
    #     t_rel = day_index * 86400 + i * dt
    hwp_day_seconds: float = 86400.0

    # --- Output map ----------------------------------------------------------
    output_map_filename: str = "polarized_solution_map.fits"

    # --- CG solver -----------------------------------------------------------
    cg_rtol: float = 1e-8
    cg_maxiter: int = 500
    cg_log_every: int = 10

    # --- Block names (do not edit) ------------------------------------------
    block_keys: tuple = field(default=("II", "IQ", "IU", "QQ", "QU", "UU"), init=False)


DEFAULT_CONFIG = PolarizedMapmakerConfig()
