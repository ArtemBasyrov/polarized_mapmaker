"""
End-to-end runner for the polarized mapmaker.

Usage
-----
    python -m polarized_mapmaker.run_mapmaker [options]

or, from inside ``mapmaking/``:

    python polarized_mapmaker/run_mapmaker.py [options]

Defaults are taken from ``polarized_mapmaker.config.DEFAULT_CONFIG`` and can
be overridden via CLI flags. The runner supports three stages:

    --build-only        build AtA blocks + Atd, save, exit
    --solve-only        load saved AtA blocks + Atd, solve, write map
    (default)           build then solve in one process
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

# Allow ``python polarized_mapmaker/run_mapmaker.py`` (no -m) by extending sys.path.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from polarized_mapmaker.build_arrays import build_arrays, load_arrays
    from polarized_mapmaker.cg_mapmaker import solve_joint, write_map
    from polarized_mapmaker.config import PolarizedMapmakerConfig
else:
    from .build_arrays import build_arrays, load_arrays
    from .cg_mapmaker import solve_joint, write_map
    from .config import PolarizedMapmakerConfig


def _add_cli_args(parser: argparse.ArgumentParser, defaults: PolarizedMapmakerConfig) -> None:
    for f in fields(defaults):
        if not f.init:
            continue
        cli = "--" + f.name.replace("_", "-")
        default = getattr(defaults, f.name)
        if isinstance(default, bool):
            parser.add_argument(cli, dest=f.name, action="store_true")
            parser.add_argument(
                "--no-" + f.name.replace("_", "-"), dest=f.name, action="store_false"
            )
            parser.set_defaults(**{f.name: default})
        elif default is None:
            parser.add_argument(cli, dest=f.name, type=str, default=None)
        else:
            parser.add_argument(cli, dest=f.name, type=type(default), default=default)


def _config_from_args(args: argparse.Namespace) -> PolarizedMapmakerConfig:
    defaults = PolarizedMapmakerConfig()
    kwargs: dict[str, Any] = {}
    for f in fields(defaults):
        if not f.init:
            continue
        kwargs[f.name] = getattr(args, f.name)
    return PolarizedMapmakerConfig(**kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Polarized mapmaker: joint (I, Q, U) CG solve.")
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Build AtA blocks + Atd and exit (no CG solve).",
    )
    parser.add_argument(
        "--solve-only",
        action="store_true",
        help="Load existing AtA blocks + Atd from --folder-output and only run CG.",
    )
    _add_cli_args(parser, PolarizedMapmakerConfig())
    args = parser.parse_args(argv)

    if args.build_only and args.solve_only:
        parser.error("--build-only and --solve-only are mutually exclusive")

    cfg = _config_from_args(args)

    if args.solve_only:
        blocks, atd = load_arrays(cfg)
    else:
        blocks, atd = build_arrays(cfg)
        if args.build_only:
            return 0

    maps, info = solve_joint(blocks, atd, cfg)
    write_map(maps, cfg)
    return 0 if info == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
