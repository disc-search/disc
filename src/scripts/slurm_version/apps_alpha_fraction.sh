TEMPERATURE=0.2
MODEL="gpt-4o-mini"
VERSION="0.5"
TASK="apps_comp_test"
TOP_K_PROBLEMS=200
RUN_NAME=${MODEL}model-${TEMPERATURE}temp
SIMPLE_SOLUTIONS=data/generated_solutions/apps-comp-test/0.1-simple-gpt-4o-minimodel-0.0temp-instructionpreamble/solutions.jsonl
TESTGEN_PATH=data/generated_solutions/apps-testgen/0.1-gpt-4o-minimodel-0.8temp/solutions.jsonl
SIMPLE_SOLUTIONS100=data/generated_solutions/apps-comp-test/0.1-simple-gpt-4o-minimodel-0.0temp-instructionpreamble/solutions_100.jsonl

####################################################################################################
# Ablation on DISC alpha_fraction for APPS (mean split, budget 30)
####################################################################################################

# Alpha 0.05
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_mean_0.05-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.05 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean top_k_problems=${TOP_K_PROBLEMS}"

# Alpha 0.10
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_mean_0.10-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.10 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean top_k_problems=${TOP_K_PROBLEMS}"

# Alpha 0.15
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_mean_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean top_k_problems=${TOP_K_PROBLEMS}"

# Alpha 0.20
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_mean_0.20-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.20 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean top_k_problems=${TOP_K_PROBLEMS}"

# Alpha 0.25
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_mean_0.25-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.25 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean top_k_problems=${TOP_K_PROBLEMS}"

# Alpha 0.30
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_mean_0.30-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.30 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean top_k_problems=${TOP_K_PROBLEMS}"
