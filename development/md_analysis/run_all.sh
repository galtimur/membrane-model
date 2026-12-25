#!/usr/bin/env bash
# run_all.sh -- replay the whole MD analysis (see README.md). Inputs/outputs via md_paths.py env variables:
#   MD_TRAJ_DIR (default data/md/trajs), MD_FLAT (flat), MD_TUBE (tube_7_nm), MD_OUT (development/md_analysis/out)
# Example for a new trajectory set:  MD_TRAJ_DIR=/path/new MD_OUT=/path/new_out ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
# --- flat pore -----------------------------------------------------------------------------------
$PY flat_pore_geometry.py 20      # pore per bilayer and frame -> flat_pores.csv (needed by all flat scripts)
$PY recheck_flat.py               # chain lengths, end offsets, end density vs distance from the rim
$PY rim_maps.py 2                 # A1 densities, A2 head/end ridges, A3 tilt vs local normal -> rim_maps.png
$PY end_depth.py                  # depth distribution of chain ends per leaflet (interdigitation, methyl trough)
$PY mean_field.py 4               # ensemble samples -> mean_field_samples.npy (+ grid maps)
$PY profile_field.py              # MAIN PICTURE: mean head -> end along the profile -> profile_field.png/_3d.html
$PY prism_check.py                # prism (volume-cell) law from the mean profile
$PY prism_atoms.py 8              # same with atom counts in the director cells
$PY ends_3d.py 500 50             # per-lipid 5 ns averages (illustration only; noisy by construction)
# --- tube with a pore ----------------------------------------------------------------------------
$PY tube_pore_geometry.py 10      # pore on the tube wall, per-lipid table -> tube_lipids.csv, tube_pores.csv
$PY summarize_tube.py             # chain lengths, end offsets, end density vs distance from the rim
