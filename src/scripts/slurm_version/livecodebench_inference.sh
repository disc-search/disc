TEMPERATURE=0.8 # this temperature provides best results for BoN and TokenComp
MODEL="gpt-4o-mini"
VERSION="0.3"
TASK="livecodebench"
TOP_K_PROBLEMS=-1
RUN_NAME=${MODEL}model-${TEMPERATURE}temp

############################################################################################################
# Main comparisons on LiveCodeBench
############################################################################################################

# Single generation
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-simple-${RUN_NAME} task=${TASK} solver=simple solver.params.temperature=${TEMPERATURE} solver.params.model=${MODEL} top_k_problems=${TOP_K_PROBLEMS}"

# Best-of-N
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-bon_30-${RUN_NAME} task=${TASK} solver=bon solver.params.max_n=30 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} top_k_problems=${TOP_K_PROBLEMS}"

# New line based decomposition
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-spchar_30-${RUN_NAME} task=${TASK} solver=spchar solver.params.max_n=30 solver.params.model=${MODEL} solver.params.special_character='\n' solver.params.stop_sum_score=1.0 solver.params.temperature=${TEMPERATURE} top_k_problems=${TOP_K_PROBLEMS}"

# Token based decomposition
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-tokencomp_30-${RUN_NAME} task=${TASK} solver=tokencomp solver.params.max_n=30 solver.params.model=${MODEL} solver.params.tokenizer_name='gpt-4o-mini' solver.params.tokenizer_type='tiktoken' solver.params.stop_sum_score=1.0 solver.params.temperature=${TEMPERATURE} top_k_problems=${TOP_K_PROBLEMS}"

TEMPERATURE=0.2 # this temperature provides best results for DISC
RUN_NAME=${MODEL}model-${TEMPERATURE}temp

############################################################################################################
# DISC comparisons 
############################################################################################################

# DISC with mean split alpha=0.15
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_40_mean_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean top_k_problems=${TOP_K_PROBLEMS}"

# DISC with zscore split alpha=0.15
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_40_zscore_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=zscore top_k_problems=${TOP_K_PROBLEMS}"
