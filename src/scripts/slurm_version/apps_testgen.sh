TEMPERATURE=0.8
MODEL="gpt-4o-mini"
VERSION="0.1"
TASK="apps_testgen"
TOP_K_PROBLEMS=200
RUN_NAME=${MODEL}model-${TEMPERATURE}temp

####################################################################################################
# Self-generate test inputs and outputs for the APPS benchmark.
####################################################################################################

# Generate test inputs and outputs
python3 src/scripts/run_submit_job.py "python -m src.run_auxgen run_name=${VERSION}-${RUN_NAME} task=${TASK} top_k_problems=${TOP_K_PROBLEMS} model=${MODEL} temperature=${TEMPERATURE}"
