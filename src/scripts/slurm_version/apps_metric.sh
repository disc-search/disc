TEMPERATURE=0.2
MODEL="gpt-4o-mini"
VERSION="0.6"
TASK="apps_comp_test"
TOP_K_PROBLEMS=200
RUN_NAME=${MODEL}model-${TEMPERATURE}temp
SIMPLE_SOLUTIONS=data/generated_solutions/apps-comp-test/0.1-simple-gpt-4o-minimodel-0.0temp-instructionpreamble/solutions.jsonl
TESTGEN_PATH=data/generated_solutions/apps-testgen/0.1-gpt-4o-minimodel-0.8temp/solutions.jsonl
SIMPLE_SOLUTIONS100=data/generated_solutions/apps-comp-test/0.1-simple-gpt-4o-minimodel-0.0temp-instructionpreamble/solutions_100.jsonl

####################################################################################################
# Ablation on DISC split_metric for APPS
####################################################################################################

# Mean-based split
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_mean_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean top_k_problems=${TOP_K_PROBLEMS}"

# Z-score-based split
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_zscore_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=zscore top_k_problems=${TOP_K_PROBLEMS}"

# Random split
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_random_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=random top_k_problems=${TOP_K_PROBLEMS}"

# Negative-mean split
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_negmean_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=negmean top_k_problems=${TOP_K_PROBLEMS}"

# Negative-zscore split
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_negzscore_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=negzscore top_k_problems=${TOP_K_PROBLEMS}"
