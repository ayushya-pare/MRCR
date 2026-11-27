#!/bin/bash
# Starts one LLM server and runs ten MRCR questions.
# This is a small first test, not the full benchmark.

set -euo pipefail

# ---------- CHANGE THESE THREE LINES ----------
ENV_PATH="YOUR_ENV"                    # Full path to your Python environment.
MODEL="meta-llama/Llama-3.1-8B-Instruct" # Or a local checkpoint folder.
PORT=8000
# --------------------------------------------

# Stop early if you forgot to set the environment.
if [ "$ENV_PATH" = "YOUR_ENV" ]; then
  echo "ERROR: Set ENV_PATH in run_mrcr.sh first."
  exit 1
fi

# Activate an environment with vLLM and EvalScope 1.9.1.
source "$ENV_PATH/bin/activate"

# Make sure this script runs on an allocated A40.
nvidia-smi

# Show software versions in the log.
python -m pip show vllm evalscope | grep -E '^(Name|Version):'

# Put each job's result in its own folder.
RUN_DIR="$PWD/results/${SLURM_JOB_ID:-local}"
mkdir -p "$RUN_DIR"

# Keep model cache in a known persistent location if required.
# Example: export HF_HOME="/PATH/TO/SHARED/CACHE"

# Start the model on the GPU.
# The & means: keep server running while this script continues.
vllm serve "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.85 \
  > "$RUN_DIR/server.log" 2>&1 &
SERVER_PID=$!

# Stop the server when this script finishes or fails.
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

# Wait until the server says it is ready.
# Check once every 5 seconds for up to 10 minutes.
READY=0
for i in $(seq 1 120); do
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then
    READY=1
    break
  fi

  # If the server crashed, don't keep waiting.
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "ERROR: vLLM stopped. Read $RUN_DIR/server.log"
    exit 1
  fi
  sleep 5
done

if [ "$READY" != 1 ]; then
  echo "ERROR: vLLM not ready. Read $RUN_DIR/server.log"
  exit 1
fi

echo "Server ready. Running MRCR."

# Two needles: find one of two repeated requests in a long chat.
# 4096..8192: first long-context bin.
# limit 10: only ten questions for the pilot.
# temp 0: reduce random variation.
# max_tokens 2048: upper limit; allow natural stopping.
# eval-batch-size 1: send requests one at a time.
# EvalScope calculates the official MRCR similarity score.
# Check the real EvalScope output for exact example IDs.
evalscope eval \
  --model "$MODEL" \
  --eval-type openai_api \
  --api-url "http://127.0.0.1:$PORT/v1" \
  --api-key EMPTY \
  --datasets openai_mrcr \
  --dataset-args '{"openai_mrcr":{"extra_params":{"needle_count":[2],"min_context_size":4096,"max_context_size":8192}}}' \
  --limit 10 \
  --eval-batch-size 1 \
  --generation-config '{"temperature":0,"max_tokens":2048}' \
  --work-dir "$RUN_DIR/evalscope"

echo "Finished. Check results in $RUN_DIR"
