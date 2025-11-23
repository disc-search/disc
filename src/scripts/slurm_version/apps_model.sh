# Compare models on APPS with simple and DISC variants.
# TEMPERATURE=0.2 # this temperature provides best results for DISC and simple
TEMPERATURE=0.8 # this temperature provides best results for BoN and TokenComp
VERSION="0.7"
TASK="apps_comp_test"
TOP_K_PROBLEMS=200

####################################################################################################
# gpt-4o-mini: simple + DISC (no copy set)
####################################################################################################
MODEL="gpt-4o-mini"
RUN_NAME=${MODEL}model-${TEMPERATURE}temp
SIMPLE_SOLUTIONS=data/generated_solutions/apps-comp-test/0.1-simple-gpt-4o-minimodel-0.0temp-instructionpreamble/solutions.jsonl

# Single generation
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-simple-${RUN_NAME} task=${TASK} solver=simple solver.params.temperature=${TEMPERATURE} solver.params.model=${MODEL} top_k_problems=${TOP_K_PROBLEMS}"

# DISC with mean split alpha=0.20
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_mean_0.20-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.20 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean top_k_problems=${TOP_K_PROBLEMS}"

####################################################################################################
# gpt-4o: simple + DISC using prior simple solutions
####################################################################################################
MODEL="gpt-4o"
RUN_NAME=${MODEL}model-${TEMPERATURE}temp
SIMPLE_SOLUTIONS=data/generated_solutions/apps-comp-test/0.5-simple-gpt-4omodel-0.8temp/solutions.jsonl

# Single generation
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-simple-${RUN_NAME} task=${TASK} solver=simple solver.params.temperature=${TEMPERATURE} solver.params.model=${MODEL} top_k_problems=${TOP_K_PROBLEMS}"

# DISC with mean split alpha=0.20
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_mean_0.20-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.20 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean top_k_problems=${TOP_K_PROBLEMS} paths.copy_solution_set_path=${SIMPLE_SOLUTIONS}"

####################################################################################################
# Llama-3.1-8B: simple + DISC using prior simple solutions
####################################################################################################
MODEL="Llama-3.1-8B"
RUN_NAME=${MODEL}model-${TEMPERATURE}temp
SIMPLE_SOLUTIONS=data/generated_solutions/apps-comp-test/0.5-simple-Llama-3.1-8Bmodel-0.8temp/solutions.jsonl

# Single generation
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-simple-${RUN_NAME} task=${TASK} solver=simple solver.params.temperature=${TEMPERATURE} solver.params.model=${MODEL} top_k_problems=${TOP_K_PROBLEMS}"

# DISC with mean split alpha=0.20
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_mean_0.20-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.20 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean top_k_problems=${TOP_K_PROBLEMS} paths.copy_solution_set_path=${SIMPLE_SOLUTIONS}"

####################################################################################################
# Mistral-7B-v0.3: simple + DISC using prior simple solutions
####################################################################################################
MODEL="Mistral-7B-v0.3"
RUN_NAME=${MODEL}model-${TEMPERATURE}temp
SIMPLE_SOLUTIONS=data/generated_solutions/apps-comp-test/0.5-simple-Mistral-7B-v0.3model-0.8temp/solutions.jsonl

# Single generation
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-simple-${RUN_NAME} task=${TASK} solver=simple solver.params.temperature=${TEMPERATURE} solver.params.model=${MODEL} top_k_problems=${TOP_K_PROBLEMS}"

# DISC with mean split alpha=0.20
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_mean_0.20-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.20 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean top_k_problems=${TOP_K_PROBLEMS} paths.copy_solution_set_path=${SIMPLE_SOLUTIONS}"

####################################################################################################
# DeepSeek-R1-Distill-Llama-8B: simple + DISC variants using prior simple solutions
####################################################################################################
MODEL="DeepSeek-R1-Distill-Llama-8B"
RUN_NAME=${MODEL}model-${TEMPERATURE}temp
SIMPLE_SOLUTIONS=data/generated_solutions/apps-comp-test/0.5-simple-DeepSeek-R1-Distill-Llama-8Bmodel-0.8temp/solutions.jsonl

# Single generation
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-simple-${RUN_NAME} task=${TASK} solver=simple solver.params.temperature=${TEMPERATURE} solver.params.model=${MODEL} top_k_problems=${TOP_K_PROBLEMS}"

# DISC with mean split alpha=0.20 (budget 10 to control cost)
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_10_mean_0.20-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=10 solver.params.alpha_fraction=0.20 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean top_k_problems=${TOP_K_PROBLEMS} paths.copy_solution_set_path=${SIMPLE_SOLUTIONS}"

####################################################################################################
# Qwen-2.5-7B: simple + DISC using prior simple solutions
####################################################################################################
MODEL="Qwen-2.5-7B"
RUN_NAME=${MODEL}model-${TEMPERATURE}temp
SIMPLE_SOLUTIONS=data/generated_solutions/apps-comp-test/0.5-simple-Qwen-2.5-7Bmodel-0.8temp/solutions.jsonl

# Single generation
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-simple-${RUN_NAME} task=${TASK} solver=simple solver.params.temperature=${TEMPERATURE} solver.params.model=${MODEL} top_k_problems=${TOP_K_PROBLEMS}"

# DISC with mean split alpha=0.20
python3 src/scripts/run_submit_job.py "python -m src.run_inference run_name=${VERSION}-dycomp_30_mean_0.20-${RUN_NAME} task=${TASK} solver=dycomp solver.params.decomp_budget=30 solver.params.alpha_fraction=0.20 solver.params.stop_sum_score=1.0 solver.params.model=${MODEL} solver.params.temperature=${TEMPERATURE} solver.params.split_metric=mean top_k_problems=${TOP_K_PROBLEMS} paths.copy_solution_set_path=${SIMPLE_SOLUTIONS}"
