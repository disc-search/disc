MODEL="gpt-4o-mini"
VERSION="0.5"
TASK="apps_comp_test"
TOP_K_PROBLEMS=100

# Sweep temperature for APPS BoN vs. DISC z-score split.

####################################################################################################
# temperature 1.4: BoN vs DISC (alpha=0.15, zscore split)
####################################################################################################
TEMPERATURE=1.4
RUN_NAME=${MODEL}model-${TEMPERATURE}temp

# Best-of-N
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-bon_30-${RUN_NAME} task=${TASK} solver=bon solver.params.max_n=30 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} top_k_problems=${TOP_K_PROBLEMS}"

# DISC with zscore split
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_zscore_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=zscore top_k_problems=${TOP_K_PROBLEMS}"

####################################################################################################
# temperature 1.2: BoN vs DISC (alpha=0.15, zscore split)
####################################################################################################
TEMPERATURE=1.2
RUN_NAME=${MODEL}model-${TEMPERATURE}temp

# Best-of-N
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-bon_30-${RUN_NAME} task=${TASK} solver=bon solver.params.max_n=30 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} top_k_problems=${TOP_K_PROBLEMS}"

# DISC with zscore split
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_zscore_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=zscore top_k_problems=${TOP_K_PROBLEMS}"

####################################################################################################
# temperature 1.0: BoN vs DISC (alpha=0.15, zscore split)
####################################################################################################
TEMPERATURE=1.0
RUN_NAME=${MODEL}model-${TEMPERATURE}temp

# Best-of-N
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-bon_30-${RUN_NAME} task=${TASK} solver=bon solver.params.max_n=30 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} top_k_problems=${TOP_K_PROBLEMS}"

# DISC with zscore split
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_zscore_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=zscore top_k_problems=${TOP_K_PROBLEMS}"

####################################################################################################
# temperature 0.8: BoN vs DISC (alpha=0.15, zscore split)
####################################################################################################
TEMPERATURE=0.8
RUN_NAME=${MODEL}model-${TEMPERATURE}temp

# Best-of-N
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-bon_30-${RUN_NAME} task=${TASK} solver=bon solver.params.max_n=30 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} top_k_problems=${TOP_K_PROBLEMS}"

# DISC with zscore split
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_zscore_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=zscore top_k_problems=${TOP_K_PROBLEMS}"

####################################################################################################
# temperature 0.6: BoN vs DISC (alpha=0.15, zscore split)
####################################################################################################
TEMPERATURE=0.6
RUN_NAME=${MODEL}model-${TEMPERATURE}temp

# Best-of-N
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-bon_30-${RUN_NAME} task=${TASK} solver=bon solver.params.max_n=30 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} top_k_problems=${TOP_K_PROBLEMS}"

# DISC with zscore split
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_zscore_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=zscore top_k_problems=${TOP_K_PROBLEMS}"

####################################################################################################
# temperature 0.4: BoN vs DISC (alpha=0.15, zscore split)
####################################################################################################
TEMPERATURE=0.4
RUN_NAME=${MODEL}model-${TEMPERATURE}temp

# Best-of-N
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-bon_30-${RUN_NAME} task=${TASK} solver=bon solver.params.max_n=30 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} top_k_problems=${TOP_K_PROBLEMS}"

# DISC with zscore split
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_zscore_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=zscore top_k_problems=${TOP_K_PROBLEMS}"

####################################################################################################
# temperature 0.2: BoN vs DISC (alpha=0.15, zscore split)
####################################################################################################
TEMPERATURE=0.2
RUN_NAME=${MODEL}model-${TEMPERATURE}temp

# Best-of-N
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-bon_30-${RUN_NAME} task=${TASK} solver=bon solver.params.max_n=30 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} top_k_problems=${TOP_K_PROBLEMS}"

# DISC with zscore split
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_zscore_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=zscore top_k_problems=${TOP_K_PROBLEMS}"
