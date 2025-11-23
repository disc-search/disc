MODEL="gpt-4o-mini"
VERSION="0.6"
TASK="math_500"
TOP_K_PROBLEMS=500
TEMPERATURE=0.8 # this temperature provides best results for BoN and TokenComp
RUN_NAME=${MODEL}model-${TEMPERATURE}temp
SIMPLE_SOLUTIONS=data/generated_solutions/MATH500/0.4-simple-gpt-4o-minimodel-0.8temp/solutions.jsonl


############################################################################################################
# Main comparisons on MATH500
############################################################################################################

# Single generation
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-simple-${RUN_NAME} task=${TASK} solver=simple solver.params.temperature=${TEMPERATURE} solver.params.model=${MODEL} top_k_problems=${TOP_K_PROBLEMS}"

# Best-of-N (uses prior simple set for warm start)
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-bon_10-${RUN_NAME} task=${TASK} solver=bon solver.params.max_n=10 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} top_k_problems=${TOP_K_PROBLEMS} paths.copy_solution_set_path=${SIMPLE_SOLUTIONS}"

# New line based decomposition
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-spchar_10-${RUN_NAME} task=${TASK} solver=spchar solver.params.max_n=10 solver.params.model=${MODEL} solver.params.special_character='\n' solver.params.stop_sum_score=1.0 solver.params.temperature=${TEMPERATURE} top_k_problems=${TOP_K_PROBLEMS} paths.copy_solution_set_path=${SIMPLE_SOLUTIONS}"

# Token based decomposition
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-tokencomp_10-${RUN_NAME} task=${TASK} solver=tokencomp solver.params.max_n=10 solver.params.model=${MODEL} solver.params.tokenizer_name='gpt-4o-mini' solver.params.tokenizer_type='tiktoken' solver.params.stop_sum_score=1.0 solver.params.temperature=${TEMPERATURE} top_k_problems=${TOP_K_PROBLEMS} paths.copy_solution_set_path=${SIMPLE_SOLUTIONS}"

TEMPERATURE=0.2 # this temperature provides best results for DISC
RUN_NAME=${MODEL}model-${TEMPERATURE}temp

# DISC with mean split alpha=0.15 (budget 10)
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_10_mean_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=10 solver.params.decomp_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean top_k_problems=${TOP_K_PROBLEMS} paths.copy_solution_set_path=${SIMPLE_SOLUTIONS}"
