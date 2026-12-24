"""Command-line interface: ``hifu-sim run config.yaml``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import yaml

from . import __version__
from .kernels import BACKENDS, NUMBA_AVAILABLE, numba_threads
from .medium import MATERIALS


def _progress(done: int, total: int) -> None:
    width = 30
    filled = int(width * done / total)
    sys.stderr.write(f"\r  [{'#' * filled}{'.' * (width - filled)}] {done}/{total} steps")
    if done == total:
        sys.stderr.write("\n")
    sys.stderr.flush()


def _cmd_run(args: argparse.Namespace) -> int:
    import matplotlib

    matplotlib.use("Agg")  # files only, never open windows
    from .config import load_config, run

    cfg = load_config(args.config)
    if args.name:
        cfg.name = args.name
    out_dir = Path(args.output) if args.output else Path("results") / cfg.name
    print(f"hifu-sim {__version__}: running '{cfg.name}' from {args.config}")
    thermal = False if args.no_thermal else None
    result = run(
        cfg, out_dir, backend=args.backend, plots=not args.no_plots, thermal=thermal,
        progress=None if args.quiet else _progress,
    )
    m = result.metrics
    g = result.setup.grid
    print(f"  grid {g.nx} x {g.ny} (dx = {g.dx * 1e3:.3f} mm), {int(m['n_steps'])} steps, "
          f"dt = {m['dt_s'] * 1e9:.2f} ns, backend = {result.acoustic.backend}, "
          f"{m['elapsed_s']:.1f} s")
    unit = "W" if g.axisymmetric else "W/m"
    print(f"  source: {m['source_amplitude_Pa'] / 1e6:.3g} MPa surface pressure, "
          f"{m['source_power_W']:.3g} {unit} radiated")
    print(f"  peak |p| = {m['peak_amplitude_Pa'] / 1e6:.3f} MPa at "
          f"({m['peak_x_m'] * 1e3:.2f}, {m['peak_y_m'] * 1e3:.2f}) mm, "
          f"gain = {m['focal_gain']:.2f}")
    print(f"  -6 dB width: axial {m['fwhm_axial_m'] * 1e3:.2f} mm, "
          f"lateral {m['fwhm_lateral_m'] * 1e3:.2f} mm")
    drift = result.acoustic.extra.get("steady_state_change")
    if drift is not None:
        print(f"  steady state: amplitude drift {100 * drift:.2g} % of peak over the "
              "recorded periods")
    if "harmonic2_at_peak_rel" in m:
        rel = ", ".join(
            f"{k.removeprefix('harmonic').removesuffix('_at_peak_rel')}f: {v:.3f}"
            for k, v in m.items() if k.startswith("harmonic")
        )
        print(f"  harmonics at the peak (relative to f0): {rel}; "
              f"p+/|p-| = {m['peak_asymmetry']:.2f}")
    if "scan_points" in m:
        n = int(m["scan_points"])
        peaks = [m[f"scan{k}_peak_amplitude_Pa"] / 1e6 for k in range(n)]
        print(f"  scan: {n} focus positions, peak |p| {min(peaks):.3f} to {max(peaks):.3f} MPa")
    if "feedback_updates" in m:
        print(f"  acoustic feedback: {int(m['feedback_updates'])} acoustic updates, final "
              f"peak |p| {m['final_peak_amplitude_Pa'] / 1e6:.3f} MPa")
    if "sound_speed_change_max_m_s" in m:
        print(f"  thermal lensing: sound speed changed by up to "
              f"{m['sound_speed_change_max_m_s']:.2f} m/s")
    if "temperature_max_C" in m:
        print(f"  max temperature {m['temperature_max_C']:.2f} degC, "
              f"max CEM43 {m['cem43_max_min']:.3g} min")
        if m.get("lesion_length_m", 0.0) > 0:
            size = (f"{m['lesion_volume_m3'] * 1e9:.3g} mm^3" if "lesion_volume_m3" in m
                    else f"{m['lesion_area_m2'] * 1e6:.3g} mm^2")
            print(f"  lesion (CEM43 >= 240 min): {m['lesion_length_m'] * 1e3:.1f} x "
                  f"{m['lesion_width_m'] * 1e3:.1f} mm, {size}")
        else:
            print("  no cell reached the 240 CEM43 lesion threshold")
    for path in result.files:
        print(f"  wrote {path}")
    return 0


def _cmd_info(_: argparse.Namespace) -> int:
    print(f"hifu-sim {__version__}")
    if NUMBA_AVAILABLE:
        print(f"numba: available ({numba_threads()} threads)")
    else:
        print("numba: not installed (NumPy kernel will be used)")
    print("materials:")
    for m in MATERIALS.values():
        print(f"  {m.name:12s} c={m.sound_speed:6.0f} m/s  rho={m.density:6.0f} kg/m^3  "
              f"alpha0={m.alpha0:g} dB/(cm MHz^{m.alpha_power:g})  B/A={m.b_over_a:g}")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    from .config import load_config
    from .planning import plan

    cfg = load_config(args.config)
    if args.tmax is not None:
        target, value = "temperature_max_C", args.tmax
        shown = f"peak temperature {args.tmax:g} degC"
    elif args.lesion_length is not None:
        target, value = "lesion_length_m", args.lesion_length * 1e-3
        shown = f"lesion length {args.lesion_length:g} mm"
    elif args.lesion_width is not None:
        target, value = "lesion_width_m", args.lesion_width * 1e-3
        shown = f"lesion width {args.lesion_width:g} mm"
    else:
        if cfg.grid.axisymmetric:
            target, value = "lesion_size", args.lesion_size * 1e-9
            shown = f"lesion volume {args.lesion_size:g} mm^3"
        else:
            target, value = "lesion_size", args.lesion_size * 1e-6
            shown = f"lesion area {args.lesion_size:g} mm^2"
    print(f"hifu-sim {__version__}: planning '{cfg.name}' for {shown}")
    res = plan(cfg, target, value, backend=args.backend,
               progress=None if args.quiet else _progress)
    unit = "W" if cfg.grid.axisymmetric else "W/m"
    print(f"  surface pressure {res.amplitude_Pa / 1e6:.4g} MPa "
          f"({res.scale:.4g} x the config's heat), radiated {res.power:.4g} {unit}")
    t = res.thermal
    print(f"  max temperature {float(np.max(t.temperature_max)):.2f} degC, "
          f"max CEM43 {float(np.max(t.cem43)):.3g} min ({res.evaluations} bioheat runs)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hifu-sim", description="2D FDTD simulation of focused ultrasound in tissue."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run a simulation from a YAML config")
    run_p.add_argument("config", type=Path, help="YAML configuration file")
    run_p.add_argument("-o", "--output", help="output directory (default results/<name>)")
    run_p.add_argument("--name", help="override the run name used for output files")
    run_p.add_argument("--backend", choices=BACKENDS, default=None,
                       help="kernel backend (default: value in config, else auto)")
    run_p.add_argument("--no-plots", action="store_true", help="skip PNG figures")
    run_p.add_argument("--no-thermal", action="store_true", help="skip the bioheat step")
    run_p.add_argument("-q", "--quiet", action="store_true", help="no progress bar")
    run_p.set_defaults(func=_cmd_run)

    plan_p = sub.add_parser(
        "plan", help="find the surface pressure that reaches a peak temperature or lesion size"
    )
    plan_p.add_argument("config", type=Path, help="YAML configuration file (linear acoustics)")
    goal = plan_p.add_mutually_exclusive_group(required=True)
    goal.add_argument("--tmax", type=float, help="peak temperature [degC]")
    goal.add_argument("--lesion-length", type=float, help="240 CEM43 lesion length [mm]")
    goal.add_argument("--lesion-width", type=float, help="240 CEM43 lesion width [mm]")
    goal.add_argument("--lesion-size", type=float,
                      help="lesion volume [mm^3] (axisymmetric) or area [mm^2] (planar)")
    plan_p.add_argument("--backend", choices=BACKENDS, default=None)
    plan_p.add_argument("-q", "--quiet", action="store_true", help="no progress bar")
    plan_p.set_defaults(func=_cmd_plan)

    info_p = sub.add_parser("info", help="show backends and the material library")
    info_p.set_defaults(func=_cmd_info)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, OSError, RuntimeError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
