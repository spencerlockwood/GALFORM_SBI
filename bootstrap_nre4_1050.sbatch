#!/bin/bash
# Bootstrap of the nre4 training runs (step 19 of NRE_home_build.ipynb), Driver12 K. 1050-run version (alphahot 0.8-6.0), 24 Dec 2026.
# 100 repeats, 8 workers x 4 threads = 32 CPUs. Each repeat trains 1 NPE + 1 NRE (a few minutes each).
# Input made by step 19a of the notebook; results read by step 19b.
#
#SBATCH --job-name=nrebt1050
#SBATCH --partition=cosma8-shm3
#SBATCH --account=durham
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=4000
#SBATCH --time=08:00:00
#SBATCH --output=/cosma5/data/durham/dc-lock1/nre4_bootstrap_1050/logs/nreboot.%j.out
#SBATCH --error=/cosma5/data/durham/dc-lock1/nre4_bootstrap_1050/logs/nreboot.%j.err
#SBATCH --mail-user=spencer.t.lockwood@durham.ac.uk
#SBATCH --mail-type=ALL
##SBATCH --dependency=afterok:<job-id>     # template: start only after job <job-id> has finished OK

PY=/cosma/apps/durham/dc-lock1/.venvs/misc/bin/python
DIR=/cosma5/data/durham/dc-lock1/nre4_bootstrap_1050
export OMP_NUM_THREADS=4

cd /cosma/apps/durham/dc-lock1/GALFORM_SBI
# error output capped at 50 MB
$PY -u bootstrap_nre4.py --inputs $DIR/inputs_Driver12_K.npz --out-dir $DIR \
    --n-boot 100 --workers 8 --threads 4 2> >(head -c 50000000 >&2)
