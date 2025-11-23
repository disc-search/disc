#!/bin/bash
#SBATCH --partition prod
#SBATCH --time=12:00:00
#SBATCH --job-name=disc_experiment
#SBATCH --output=slurm/disc_experiment_-%j.out
#SBATCH --error=slurm/disc_experiment_-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --gres=shard:1

# Load necessary modules or activate conda environment if needed
# module load Python/3.8.2

# Activate conda environment if needed
# conda init
conda activate disc

# Run Python script with Hydra configuration files and additional arguments
# command to execute:
python -m src.run_inference run_name=0.7-dycomp_10_mean_0.20-DeepSeek-R1-Distill-Llama-8Bmodel-0.8temp task=apps_comp_test solver=dycomp solver.params.decomp_budget=10 solver.params.alpha_fraction=0.20 solver.params.stop_sum_score=1.0 solver.params.model=DeepSeek-R1-Distill-Llama-8B solver.params.temperature=0.8 solver.params.split_metric=mean top_k_problems=200 paths.copy_solution_set_path=data/generated_solutions/apps-comp-test/0.5-simple-DeepSeek-R1-Distill-Llama-8Bmodel-0.8temp/solutions.jsonl
