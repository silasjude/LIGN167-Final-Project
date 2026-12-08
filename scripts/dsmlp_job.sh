#!/usr/bin/env bash
# Entry point for a queued DSMLP batch job; runs run_cpt.sh when a GPU becomes free.
# On dsmlp-login (after dsmlp_setup.sh has been run once in an interactive container):
#   launch-scipy-ml.sh -g 1 -c 4 -m 32 -B bash ~/LIGN167-Final-Project/scripts/dsmlp_job.sh
# Progress: logs/run_cpt.out (your home directory is shared, so read it from dsmlp-login).
cd "$(dirname "$0")/.."
mkdir -p logs
echo "[$(date)] job started on $(hostname)" >> logs/run_cpt.out
bash scripts/run_cpt.sh >> logs/run_cpt.out 2>&1
