# Agent Banana Reimplementation Results

## Status

The public upstream repository still does not provide official inference code or
the HDD-Bench dataset. This directory therefore contains a paper-faithful
reimplementation scaffold and an HDD-compatible smoke benchmark.

This is not a completed paper reproduction yet. Two required pieces are blocked:

- Official HDD-Bench: not present in the upstream repository, no public
  Hugging Face dataset found for `HDD-Bench` / `Agent Banana`.
- Nano Banana Pro: the local `GEMINI_API_KEY` currently fails with
  `API key expired. Please renew the API key.`
- The provided OpenAI-compatible NanoBanana endpoint
  `http://14.103.68.46/v1` currently returns `502 Bad Gateway` for
  `/v1/models` and `chat.completions`. The Co-evolve `nanobanana_edit.py`
  integration also uses that endpoint as a vision-to-text planner and explicitly
  says it cannot generate images, so it is not equivalent to the paper's Nano
  Banana Pro image-editing backend.
- NVIDIA-hosted Gemini planners such as `gcp/google/gemini-3.1-pro-preview` are
  supported through `NVIDIA_API_KEY` / `NVIDIA_MODEL`, but they are planner/VLM
  models unless the endpoint exposes image outputs.
- NVIDIA-hosted `gcp/google/gemini-3-pro-image-preview` was probed through
  chat completions and successfully returned image payloads for generation and
  image-conditioned editing. It is now available as `--editor-provider nvidia`.

Implemented components:

- Planner / Executor architecture.
- Context Folding with ImageContext, ToolContext, and ActionContext.
- Image Layer Decomposition via crop-edit-fuse local editing.
- Atomic actions: add, remove, replace, adjust, undo.
- HDD-style manifest loader.
- Otsu-masked PSNR/SSIM plus symbolic IF/IC metrics.
- OpenAI-compatible Planner, including NVIDIA `OPENAI_BASE_URL` and
  `NVIDIA_API_KEY` / `NVIDIA_MODEL`.

## Local Smoke Result

Run:

```bash
source /home/ligengz/anaconda3/etc/profile.d/conda.sh
conda activate verl-tool-env-qwen3
export PATH=/home/ligengz/workspace/data/blender-4.4.0-linux-x64:$PATH
export NVIDIA_API_KEY="<your-key>"
export OPENAI_BASE_URL="https://inference-api.nvidia.com/v1"
export NVIDIA_MODEL="openai/openai/gpt-5.4"
python -m agent_banana_repro.cli run-hdd-bench \
  --manifest data/hdd_smoke/manifest.jsonl \
  --output-dir runs/hdd_smoke_gpt54_planner_conda \
  --planner-provider openai \
  --editor-provider local
```

Aggregate:

| Metric | Value |
|---|---:|
| turns | 3 |
| PSNR_OM | 48.2796 |
| SSIM_OM | 0.9984 |
| LPIPS_OM | n/a |
| IF | 0.9915 |
| IC | 1.0000 |

Files:

- `runs/hdd_smoke_gpt54_planner_conda/aggregate.json`
- `runs/hdd_smoke_gpt54_planner_conda/summary.csv`
- `runs/hdd_smoke_gpt54_planner_conda/traces.jsonl`

## Gemini 3.1 Planner Smoke Result

Using NVIDIA's OpenAI-compatible Gemini model:

```bash
export NVIDIA_API_KEY="<your-key>"
export OPENAI_BASE_URL="https://inference-api.nvidia.com/v1"
export NVIDIA_MODEL="gcp/google/gemini-3.1-pro-preview"
python -m agent_banana_repro.cli run-hdd-bench \
  --manifest data/hdd_smoke/manifest.jsonl \
  --output-dir runs/hdd_smoke_gemini31_planner \
  --planner-provider openai \
  --editor-provider local
```

Aggregate:

| Metric | Value |
|---|---:|
| turns | 3 |
| PSNR_OM | 51.5772 |
| SSIM_OM | 0.9986 |
| LPIPS_OM | n/a |
| IF | 0.9838 |
| IC | 1.0000 |

Files:

- `runs/hdd_smoke_gemini31_planner/aggregate.json`
- `runs/hdd_smoke_gemini31_planner/summary.csv`
- `runs/paper_comparison_gemini31_smoke/PAPER_COMPARISON.md`

## NVIDIA Gemini Image Editor Smoke Results

The NVIDIA-hosted image model was connected using the reference chat-completions
pattern:

```bash
export NVIDIA_API_KEY="<your-key>"
export NVIDIA_IMAGE_MODEL="gcp/google/gemini-3-pro-image-preview"
```

It successfully returned image payloads for both generation and image-conditioned
editing. The backend is available as:

```bash
--editor-provider nvidia \
--editor-model gcp/google/gemini-3-pro-image-preview
```

Smoke results:

| Run | Planner | Editor | PSNR_OM | SSIM_OM | IF | IC |
|---|---|---|---:|---:|---:|---:|
| `hdd_smoke_nvidia_gemini_image_editor` | oracle | NVIDIA Gemini image | 57.4776 | 0.9993 | 1.0000 | 1.0000 |
| `hdd_smoke_gpt54_planner_nvidia_image_editor` | GPT-5.4 | NVIDIA Gemini image | 53.1472 | 0.9989 | 0.8312 | 1.0000 |
| `hdd_smoke_gemini31_planner_nvidia_image_editor` | Gemini 3.1 Pro Preview | NVIDIA Gemini image | 52.5288 | 0.9989 | 0.7921 | 1.0000 |

The lower IF in the non-oracle planner runs is caused by planner-generated
placement/name variants for the added lantern in the synthetic smoke manifest,
not by a failure to call the image editor.

Files:

- `runs/hdd_smoke_nvidia_gemini_image_editor/aggregate.json`
- `runs/hdd_smoke_gpt54_planner_nvidia_image_editor/aggregate.json`
- `runs/hdd_smoke_gemini31_planner_nvidia_image_editor/aggregate.json`
- `runs/paper_comparison_nvidia_image_editor_smoke/PAPER_COMPARISON.md`
- `runs/paper_comparison_gpt54_nvidia_image_editor_smoke/PAPER_COMPARISON.md`

## Full Public ImgEdit Basic Result

Because official HDD-Bench is not public, the public ImgEdit Basic benchmark was
used for the paper-reported ImgEdit categories. The Agent Banana paper reports
ImgEdit scores for Add / Adjust / Replace / Remove in Table 2.

Run configuration:

- Dataset: public ImgEdit Basic benchmark
- Split: single-turn Basic
- Categories: add, adjust, replace, remove
- Number of tasks: 367
  - add: 95
  - adjust: 94
  - replace: 92
  - remove: 86
- Image editor: NVIDIA `gcp/google/gemini-3-pro-image-preview`
- Judge: NVIDIA `openai/openai/gpt-5.4` with official ImgEdit prompt templates

Generation completed with 367/367 successful outputs and 0 errors.

| Edit type | Agent Banana paper | Local reimplementation | Delta |
|---|---:|---:|---:|
| Add | 4.58 | 4.08 | -0.50 |
| Adjust | 4.59 | 3.77 | -0.82 |
| Replace | 4.62 | 3.66 | -0.96 |
| Remove | 4.60 | 4.03 | -0.57 |

Important caveat: the public ImgEdit evaluation script uses a GPT-4o-style
judge endpoint, while this run used NVIDIA GPT-5.4 as the judge because the
available API stack is NVIDIA-hosted. The benchmark data and category split are
aligned, but the judge model is not exactly identical to the original script.

Files:

- `runs/imgedit_basic_nvidia_full/edited_images/`
- `runs/imgedit_basic_nvidia_full/edited_images/generation_manifest.jsonl`
- `runs/imgedit_basic_nvidia_full/eval/typescore.json`
- `runs/imgedit_basic_nvidia_full/eval/summary.csv`
- `runs/imgedit_basic_nvidia_full/paper_comparison/IMGEDIT_PAPER_COMPARISON.md`

## Vision Banana Vanilla Task Sweep

Agent Banana was run as a vanilla image-to-image executor on the Vision Banana
style tasks that could be downloaded and evaluated in this workspace. The
executor was `gcp/google/gemini-3-pro-image-preview` through NVIDIA; no
instruction tuning, task head, or architecture adaptation was added.

| Task | Metric | N | Agent Banana vanilla | Vision Banana paper | Gap |
|---|---:|---:|---:|---:|---:|
| RefCOCOg val | cIoU | 7573 | 0.7019 | 0.7380 | -0.0361 |
| ReasonSeg val | gIoU/global IoU | 200 | 0.6502 | 0.7930 | -0.1428 |
| NYUv2 depth | δ1 | 654 | 0.8380 | 0.9480 | -0.1100 |
| DIODE-Indoor depth | δ1 | 325 | 0.8381 | 0.9170 | -0.0789 |
| DIODE-Outdoor depth | δ1 | 446 | 0.6003 | n/a | n/a |
| NYUv2 normals | mean angle ↓ | 654 | 47.8072 | 17.7780 | worse by 30.0292° |

Notes:

- RefCOCOg had 7 endpoint failures out of 7573; failed samples were scored as
  empty masks.
- ReasonSeg had 1 endpoint failure out of 200; it was scored as an empty mask.
- NYUv2 normals use normals computed from NYUv2 filled depth because the
  Ladicky/MarrRevisited normal files were not present. This row is not directly
  comparable to the Vision Banana paper's NYUv2 normal result.
- Cityscapes official data requires registration; the public HF mirror found in
  this environment used a JPEG XL encoding that could not be decoded cleanly.
- SA-Co/Gold is gated and its public JSON files do not bundle image bytes.

Files:

- `runs/vision_banana_vanilla/VISION_BANANA_VANILLA_RESULTS.md`
- `runs/vision_banana_vanilla/aggregate_results.json`
- `runs/vision_banana_data_status/vision_banana_data_status.json`

## SWE-bench Multimodal Vanilla Run

Agent Banana was run directly on SWE-bench Multimodal as a vanilla multimodal
patch generator. No repository search, shell execution, test feedback,
SWE-bench-specific repair loop, or gold patch information was used in the
prompt. The wrapper only loads the benchmark issue text and problem-statement
images, asks the OpenAI-compatible model for a unified diff, and writes
SWE-bench prediction files.

Run configuration:

- Dataset: `SWE-bench/SWE-bench_Multimodal`
- Local split sizes: dev 102, test 510, total 612
- Problem-statement visual assets: 850 URLs, 841 downloaded successfully
- Model: NVIDIA `openai/openai/gpt-5.4`
- Prompt inputs: `problem_statement`, repo metadata, and up to 3 issue images
- Not used: gold `patch`, `test_patch`, `FAIL_TO_PASS`, `PASS_TO_PASS`,
  repository checkout, local tests, Docker, or `sb-cli`

Proxy results:

| Split | N | Gold available | Non-empty patches | Parseable diffs | Exact gold file set | Mean file precision | Mean file recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev | 102 | 102 | 101 | 101 | 16 | 0.3913 | 0.2738 |
| test | 510 | 0 | 504 | 504 | 0 | n/a | n/a |
| overall | 612 | 102 | 605 | 605 | 16 | 0.3913 | 0.2738 |

There were 0 model-call failures after skipping/cleaning invalid image assets.
Official `resolved@1` was not computed: `sb-cli` is not installed,
`SWEBENCH_API_KEY` is not set, and Docker is not available in this environment.
SWE-bench Multimodal's official evaluation path requires `sb-cli`/API submission
or a working Docker harness.

Files:

- `data/swebench_multimodal/manifest.jsonl`
- `runs/swebench_multimodal_vanilla/predictions.json`
- `runs/swebench_multimodal_vanilla/predictions.jsonl`
- `runs/swebench_multimodal_vanilla/predictions_dev.json`
- `runs/swebench_multimodal_vanilla/predictions_test.json`
- `runs/swebench_multimodal_vanilla/predictions_dev_harness.jsonl`
- `runs/swebench_multimodal_vanilla/summary.csv`
- `runs/swebench_multimodal_vanilla/SWE_BENCH_MULTIMODAL_VANILLA.md`
- `docs/SWEBENCH_MM_DOCKER_EVAL.md`
- `scripts/run_swebench_mm_dev_docker_eval.sh`

Official evaluation status: `sb-cli` was installed in `tools/sb-cli-venv/`, but
submitting `predictions_dev.json` returned `401 Missing x-api-key header`
because `SWEBENCH_API_KEY` is not set. Local Docker evaluation is unavailable
because there is no Docker/Podman/Singularity runtime and `sudo` requires a
password. The dev-set Docker evaluation script is ready and exits with
`Docker is not installed or not on PATH` until Docker is installed.

For paper comparison, the relevant SWE-bench Multimodal paper table is
**Table 3**. It reports official `% Resolved` and average cost:

| Source | System | Model | Official % Resolved | Avg. Cost | Local proxy / status |
|---|---|---|---:|---:|---|
| Paper Table 3 | SWE-agent M | GPT-4o | 12.2 | 2.94 | official |
| Paper Table 3 | SWE-agent M | Claude 3.5 Sonnet | 11.4 | 3.11 | official |
| Paper Table 3 | SWE-agent JS | GPT-4o | 9.2 | 0.99 | official |
| Paper Table 3 | SWE-agent JS | Claude 3.5 Sonnet | 12.0 | 3.11 | official |
| Paper Table 3 | SWE-agent Base | GPT-4o | 12.0 | 2.07 | official |
| Paper Table 3 | SWE-agent Base | Claude 3.5 Sonnet | 12.2 | 1.52 | official |
| Paper Table 3 | Agentless JS | GPT-4o | 3.1 | 0.38 | official |
| Paper Table 3 | Agentless JS | Claude 3.5 Sonnet | 6.2 | 0.42 | official |
| Paper Table 3 | RAG | GPT-4o | 6.0 | 0.17 | official |
| Paper Table 3 | RAG | Claude 3.5 Sonnet | 5.0 | 0.15 | official |
| This run | Agent Banana vanilla | openai/openai/gpt-5.4 | n/a | n/a | dev exact gold file set 16/102; 605/612 parseable diffs |

## Comparison With Paper

Paper Agent Banana row from Table 2:

| Metric | Paper Agent Banana | Local smoke | Directly comparable |
|---|---:|---:|---|
| PSNR_OM | 28.40 | 48.2796 | no |
| SSIM_OM | 0.84 | 0.9984 | no |
| LPIPS_OM | 0.12 | n/a | no |
| IF | 0.849 | 0.9915 | no |
| IC | 0.871 | 1.0000 | no |

The local numbers are not an apples-to-apples benchmark result because the
paper evaluates on 96 curated 4K HDD-Bench sessions and uses a visual tool stack
including Nano Banana Pro. The current local run validates the implemented
pipeline and metric wiring on synthetic smoke data.

## Required To Run The Full Paper Setting

1. Provide the official HDD-Bench images and symbolic state annotations, or an
   official dataset repository once released.
2. Provide a valid Gemini API key with access to
   `gemini-3-pro-image-preview` / Nano Banana Pro.
3. Run:

```bash
python -m agent_banana_repro.cli probe-nanobanana
python -m agent_banana_repro.cli run-hdd-bench \
  --manifest data/hdd_bench_official/manifest.jsonl \
  --output-dir runs/hdd_bench_gpt54_nanobanana \
  --planner-provider openai \
  --editor-provider gemini \
  --editor-model gemini-3-pro-image-preview
```

Generated report:

- `runs/paper_comparison_gpt54_smoke/PAPER_COMPARISON.md`
- `runs/paper_comparison_gpt54_smoke/paper_comparison.csv`

## Verification

```bash
pytest -q
# 4 passed
```
