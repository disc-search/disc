TEMPERATURE=0.2
MODEL="gpt-4o-mini"
VERSION="0.6"
TASK="apps_comp_test"
TOP_K_PROBLEMS=200
RUN_NAME=${MODEL}model-${TEMPERATURE}temp

####################################################################################################
# Search experiments: DISC vs. MCTS vs. Beam search
####################################################################################################

# DISC baseline (mean split, alpha=0.15)
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_mean_0.15-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean top_k_problems=${TOP_K_PROBLEMS}"

# MCTS DISC (mean split, alpha=0.15, c=sqrt(2))
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycompmcts_30_mean_0.15_sqrt2c-${RUN_NAME} task=${TASK} solver=dycomp_mcts solver.params.decomp_budget=30 solver.params.decomp_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean solver.params.uct_c=1.4142 top_k_problems=${TOP_K_PROBLEMS}"

# Beam DISC (mean split, alpha=0.15, beam_size=2)
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycompbeam_30_mean_0.15_nolegacy-${RUN_NAME} task=${TASK} solver=dycomp_beam solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean solver.params.beam_size=2 top_k_problems=${TOP_K_PROBLEMS}"

# Beam DISC (mean split, alpha=0.15, beam_size=3)
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycompbeam_30_mean_0.15_beam3-${RUN_NAME} task=${TASK} solver=dycomp_beam solver.params.decomp_budget=30 solver.params.alpha_fraction=0.15 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean solver.params.beam_size=3 top_k_problems=${TOP_K_PROBLEMS}"
