# Agent Banana Reproduction Framework

This repository packages a local reimplementation of the Agent Banana-style
planner/executor framework and the experiment wrappers used in this workspace.

It includes:

- HDD-Bench-style smoke benchmark support.
- ImgEdit Basic generation/evaluation wrappers.
- Vision Banana-style dense vision evaluation wrappers.
- SWE-bench Multimodal vanilla patch-generation wrappers.
- Reproducibility notes and Docker/SWE-bench evaluation instructions.

Large local outputs are intentionally not tracked: `data/`, `runs/`, `tools/`,
`external/`, and `papers/` are ignored. Download benchmark data and regenerate
outputs on the target machine.

## Install

```bash
git clone https://github.com/Lucanyc/agentbanana.git
cd agentbanana
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

You can also use conda:

```bash
conda create -n agentbanana python=3.11 -y
conda activate agentbanana
pip install -e ".[dev]"
```

## CLI

After installation, either run:

```bash
agentbanana --help
```

or:

```bash
python -m agent_banana_repro.cli --help
```

## SWE-bench Multimodal

Prepare the dataset and issue images:

```bash
python -m agent_banana_repro.cli prepare-swebench-mm \
  --data-dir data/swebench_multimodal \
  --dataset SWE-bench/SWE-bench_Multimodal \
  --workers 24
```

Run vanilla Agent Banana inference:

```bash
export NVIDIA_API_KEY="<your-key>"
export OPENAI_BASE_URL="https://inference-api.nvidia.com/v1"

python -m agent_banana_repro.cli run-swebench-mm-vanilla \
  --data-dir data/swebench_multimodal \
  --output-dir runs/swebench_multimodal_vanilla \
  --split all \
  --workers 4 \
  --model openai/openai/gpt-5.4
```

For local dev-set Docker evaluation, see:

```bash
docs/SWEBENCH_MM_DOCKER_EVAL.md
```

## Documentation

- `docs/REPRODUCTION.md`
- `docs/SWEBENCH_MM_DOCKER_EVAL.md`
- `RESULTS.md`

