"""md_paths.py -- input trajectories and the output directory of the MD analysis scripts.

Environment variables (all optional):
  MD_TRAJ_DIR   directory with the trajectories (default: <repo>/data/md/trajs)
  MD_FLAT       basename of the flat-pore system (default: flat -> flat.gro, flat.xtc)
  MD_TUBE       basename of the tube system      (default: tube_7_nm)
  MD_OUT        output directory                 (default: development/md_analysis/out)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAJ = Path(os.environ.get("MD_TRAJ_DIR", ROOT / "data/md/trajs"))
FLAT = os.environ.get("MD_FLAT", "flat")
TUBE = os.environ.get("MD_TUBE", "tube_7_nm")
OUT = Path(os.environ.get("MD_OUT", Path(__file__).resolve().parent / "out"))
OUT.mkdir(parents=True, exist_ok=True)


def flat_files():
    return str(TRAJ / f"{FLAT}.gro"), str(TRAJ / f"{FLAT}.xtc")


def tube_files():
    return str(TRAJ / f"{TUBE}.gro"), str(TRAJ / f"{TUBE}.xtc")
