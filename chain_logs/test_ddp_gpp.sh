#!/bin/bash
#SBATCH --job-name=glp-test-ddp
#SBATCH --account=bsc70
#SBATCH --qos=gp_debug
#SBATCH --partition=gpp
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
cd /gpfs/home/bsc/bsc070332/projects/glp-prot
source scripts/launchers/env_mn5.sh
export OMP_NUM_THREADS=2
timeout 300 python -u scratch_gloo_min.py 2>&1 || true
timeout 900 python -m pytest tests/test_stream_ddp.py tests/test_producer_consumer.py tests/test_trainer_resume.py -v -p no:cacheprovider 2>&1
