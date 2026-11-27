# MRCR benchmark

We start the MRCR benchmark with **Llama 3.1 8B Instruct** served by vLLM on one A40 first. The example uses EvalScope's documented `openai_mrcr` adapter with filters and `--limit 10`. EvalScope runs **10 questions** from the **two-needle, 4K–8K** set and scores how accurately the model reproduces the requested text. It is an an initial baseline for comparisons across different hardwares.

### Setup

1. On an allocated A40 node, run `nvidia-smi` and confirm the driver supports the CUDA runtime used by the vLLM wheel.
2. Check `python --version`. If it is not Python 3.11, load ther Python 3.11 module.
3. Create and install the environment from this directory. [`requirements.txt`](requirements.txt) pins **vLLM 0.11.0** and **EvalScope 1.9.1**:

```bash
export ENV_PATH="/path/to/persistent/work/mrcr-env"
python -m venv "$ENV_PATH"
source "$ENV_PATH/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

4. Set `ENV_PATH` in `run_mrcr.sh` to the same path.
5. Verify with `vllm --version` and `evalscope --version`.
6. Confirm permission and Hugging Face authentication for `meta-llama/Llama-3.1-8B-Instruct`.

## Run

1. Save `run_mrcr.slurm` and `run_mrcr.sh` in the same directory.
2. Edit the placeholders at the top of `run_mrcr.slurm` and `run_mrcr.sh`.
3. Execute `sbatch run_mrcr.slurm`.
4. Check `squeue -u "$USER"`, then examine the `mrcr-<job-id>.out` and `.err` files.
5. Read EvalScope output under `results/` and `server.log`.

## Benchmark

The official MRCR scorer compares the text copied by the model with the expected text using Python's `SequenceMatcher`. It gives a similarity score: `1.0` means an exact match, and lower values mean a poorer match. If the answer is missing the required random prefix, its score is `0`.

After the run, open the EvalScope records in `results/<job-id>/evalscope/`. For each of the ten questions, write down its example ID, actual context length, and score. Use the records to confirm which questions ran; do not assume the ten selected by `--limit 10` will be the same in another run.

Also write down the model ID and exact revision, the EvalScope version, and the MRCR dataset revision. Report all ten scores and their mean. Mark any failed request, truncated output, or incomplete answer, and state whether it was included in the mean.


