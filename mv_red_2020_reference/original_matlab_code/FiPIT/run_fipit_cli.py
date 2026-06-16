"""Run the FiPIT MATLAB CLI entry point from Python."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


def matlab_string(value: Path | str) -> str:
    """Return a MATLAB single-quoted string literal."""
    return "'" + str(value).replace("'", "''") + "'"


def matlab_bool(value: bool) -> str:
    return "true" if value else "false"


def default_matlab_bin() -> str:
    env_value = os.environ.get("MATLAB_BIN")
    if env_value:
        return env_value

    macos_default = Path("/Applications/MATLAB_R2026a.app/bin/matlab")
    if macos_default.exists():
        return str(macos_default)

    return "matlab"


def build_matlab_statement(args: argparse.Namespace, script_dir: Path) -> str:
    call_args = [
        "'pKappa'",
        f"{args.p_kappa:.17g}",
        "'nBondGrid'",
        str(args.n_bond_grid),
        "'nCapitalGrid'",
        str(args.n_capital_grid),
        "'nIterTol'",
        str(args.n_iter_tol),
        "'nTolDist'",
        f"{args.n_tol_dist:.17g}",
        "'makePlots'",
        matlab_bool(not args.no_plots),
        "'outputDir'",
        matlab_string(args.output_dir),
    ]
    if args.save_file:
        call_args.extend(["'saveFile'", matlab_string(args.save_file)])

    call_text = ", ".join(call_args)
    return (
        f"cd({matlab_string(script_dir)}); "
        f"sol = mainFiPItCLI({call_text}); "
        "fprintf('savePath=%s\\n', sol.savePath); "
        "fprintf('pKappa=%.6f nIter=%d nBondGrid=%d nCapitalGrid=%d nShockGrid=%d\\n', "
        "sol.pKappa, sol.nIter, sol.nBondGrid, sol.nCapitalGrid, sol.nShockGrid);"
    )


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_output = script_dir / "cli_outputs"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matlab-bin", default=default_matlab_bin())
    parser.add_argument("--p-kappa", type=float, default=0.2)
    parser.add_argument("--n-bond-grid", type=int, default=80)
    parser.add_argument("--n-capital-grid", type=int, default=30)
    parser.add_argument("--n-iter-tol", type=int, default=1000)
    parser.add_argument("--n-tol-dist", type=float, default=1e-7)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--save-file", default="")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    args.output_dir = args.output_dir.expanduser().resolve()
    statement = build_matlab_statement(args, script_dir)
    command = [args.matlab_bin, "-batch", statement]

    if args.dry_run:
        print(" ".join(command))
        return 0

    subprocess.run(command, cwd=script_dir, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
