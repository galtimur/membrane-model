#!/bin/bash
# launch2.sh MODEL(curved|linear) NAME BASECFG 'JSON' ITER [tube]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=/tmp/exact/cmp; mkdir -p $R
if [ "$1" = linear ]; then SRC=/tmp/main_wt; else SRC=/home/galimzyanov/membrane-model; fi
rm -rf "$R/$2"; mkdir -p "$R/$2"
[ "$6" = tube ] && cp -r /tmp/exact/runs/tube_base/run "$R/$2/base"
cd /home/galimzyanov/membrane-model
PYTHONPATH=$SRC/src nohup .venv/bin/python /tmp/exact/run_generic.py "$R/$2" "$SRC/examples/$3" "$4" "$5" > "$R/$2.log" 2>&1 &
