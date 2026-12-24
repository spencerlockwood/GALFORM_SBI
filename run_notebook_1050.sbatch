#!/bin/bash
# Run all of NRE_home_build.ipynb (1050-run version, Driver12 K) on a compute node. Written 24 Dec 2026.
# Result: NRE_home_build_1050_executed.ipynb (the original notebook is not changed).
# 8 CPUs, because the notebook sets torch to 8 threads.
#
#SBATCH --job-name=nrenb1050
#SBATCH --partition=cosma8-shm3
#SBATCH --account=durham
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4000
#SBATCH --time=12:00:00
#SBATCH --output=/cosma5/data/durham/dc-lock1/nre4_notebook_1050/logs/nrenb.%j.out
#SBATCH --error=/cosma5/data/durham/dc-lock1/nre4_notebook_1050/logs/nrenb.%j.err
#SBATCH --mail-user=spencer.t.lockwood@durham.ac.uk
#SBATCH --mail-type=ALL
##SBATCH --dependency=afterok:<job-id>     # template: start only after job <job-id> has finished OK

DIR=/cosma/apps/durham/dc-lock1/GALFORM_SBI
export PATH=/cosma/apps/durham/dc-lock1/.venvs/misc/bin:$PATH
export OMP_NUM_THREADS=8
export JUPYTER_RUNTIME_DIR=/cosma5/data/durham/dc-lock1/nre4_notebook_1050/runtime   # /run/user may not exist on a compute node

cd $DIR
# error output capped at 50 MB
python -u run_notebook_1050.py $DIR/NRE_home_build.ipynb $DIR/NRE_home_build_1050_executed.ipynb 2> >(head -c 50000000 >&2)
