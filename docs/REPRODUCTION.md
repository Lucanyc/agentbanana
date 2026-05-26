# Agent Banana Reproduction Notes

This checkout did not include official inference code. The upstream README says
`Code coming soon`, and the GitHub repository currently contains only README and
assets. The public GitHub issues also include requests for code/model/dataset
release, including an open issue asking the authors to publish HDD-Bench on
Hugging Face.

The scaffold here follows the paper's described architecture:

- Planner / Executor split.
- Context Folding with `ImageContext`, transient `ToolContext`, and persistent
  `ActionContext`.
- Image Layer Decomposition through crop-edit-fuse local patch editing.
- Atomic action space: `add`, `remove`, `replace`, `adjust`, `undo`.
- HDD-Bench style three-turn sessions with symbolic state targets.
- Otsu-masked PSNR/SSIM plus symbolic IF/IC metrics.

## Quick Smoke Run

```bash
python -m agent_banana_repro.cli download-hdd-bench --create-smoke
python -m agent_banana_repro.cli run-hdd-bench \
  --manifest data/hdd_smoke/manifest.jsonl \
  --output-dir runs/hdd_smoke \
  --planner-provider oracle \
  --editor-provider local
```

## Paper-like Run

When the official HDD-Bench dataset is released, convert or point it to the
manifest schema used here, then run:

```bash
python -m agent_banana_repro.cli run-hdd-bench \
  --manifest data/hdd_bench_official/manifest.jsonl \
  --output-dir runs/hdd_bench_gpt5mini_nanobanana \
  --planner-provider openai \
  --planner-model gpt-5-mini \
  --editor-provider gemini \
  --editor-model gemini-3-pro-image-preview
```

If your Gemini account exposes Nano Banana Pro under another model id, replace
`--editor-model`. For an OpenAI image backend, use `--editor-provider openai
--editor-model gpt-image-1`.

Before running the paper-like image backend, probe Nano Banana Pro access:

```bash
python -m agent_banana_repro.cli probe-nanobanana \
  --model gemini-3-pro-image-preview \
  --output-dir runs/nanobanana_probe
```

The current local key returns `API key expired`, so the smoke experiments use the
deterministic local ILD editor only as a wiring test.

The Co-evolve endpoint at `http://14.103.68.46/v1` was also probed with the
provided OpenAI-compatible key. It returned `502 Bad Gateway` for `/v1/models`
and `chat.completions` at the time of testing. In addition, Co-evolve's
`nanobanana_edit.py` uses that service as a multimodal text planner for chart
rerendering, not as a direct image-editing generator.

## NVIDIA OpenAI-Compatible Endpoint

The Planner also supports OpenAI-compatible chat gateways such as NVIDIA
inference. Set credentials in the shell rather than committing them:

```bash
source /home/ligengz/anaconda3/etc/profile.d/conda.sh
conda activate verl-tool-env-qwen3
export PATH=/home/ligengz/workspace/data/blender-4.4.0-linux-x64:$PATH
export NVIDIA_API_KEY="<your-key>"
export OPENAI_BASE_URL="https://inference-api.nvidia.com/v1"
export NVIDIA_MODEL="openai/openai/gpt-5.4"

cd /home/ligengz/workspace/data/Heuristic_learning/agent-banana
python -m agent_banana_repro.cli run-hdd-bench \
  --manifest data/hdd_smoke/manifest.jsonl \
  --output-dir runs/hdd_smoke_gpt54_planner_conda \
  --planner-provider openai \
  --editor-provider local
```

With the local smoke benchmark, this validates the GPT Planner path while
keeping image editing deterministic. Swap `--editor-provider local` for the
paper-like image backend when the desired image model endpoint is available.

For NVIDIA-hosted Gemini planning models, use the same OpenAI-compatible path:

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

This can replace the GPT Planner. It does not by itself provide Nano Banana Pro
image editing unless the endpoint returns image outputs.

For NVIDIA-hosted Gemini image editing/generation, use the image-preview model
as the editor backend:

```bash
export NVIDIA_API_KEY="<your-key>"
export NVIDIA_IMAGE_MODEL="gcp/google/gemini-3-pro-image-preview"

python -m agent_banana_repro.cli run-hdd-bench \
  --manifest data/hdd_smoke/manifest.jsonl \
  --output-dir runs/hdd_smoke_nvidia_gemini_image_editor \
  --planner-provider oracle \
  --editor-provider nvidia \
  --editor-model gcp/google/gemini-3-pro-image-preview
```

This is the closest available Nano-Banana-style backend in the current
environment because it actually returns edited image payloads through NVIDIA's
chat API.

## Compare With Paper

After a run finishes, generate a Table-2-style comparison report:

```bash
python -m agent_banana_repro.cli compare-paper \
  --aggregate runs/hdd_smoke_gpt54_planner_conda/aggregate.json \
  --output-dir runs/paper_comparison_gpt54_smoke \
  --local-name "GPT-5.4 planner + local ILD smoke"
```

The report marks values as not directly comparable until the official HDD-Bench
manifest and images are available. It is still useful for sanity-checking metric
names, output shape, and the gap between the current smoke run and the paper's
reported Table 2 numbers.

## ImgEdit Basic

The paper reports ImgEdit Add / Adjust / Replace / Remove scores, and this
public benchmark is available. Prepare the dataset:

```bash
python -m agent_banana_repro.cli prepare-imgedit --data-dir data/imgedit
```

Generate the full paper-reported category subset:

```bash
export NVIDIA_API_KEY="<your-key>"
export NVIDIA_IMAGE_MODEL="gcp/google/gemini-3-pro-image-preview"

python -m agent_banana_repro.cli generate-imgedit-basic \
  --data-dir data/imgedit \
  --output-dir runs/imgedit_basic_nvidia_full/edited_images \
  --types add,adjust,replace,remove \
  --workers 8 \
  --model gcp/google/gemini-3-pro-image-preview
```

Evaluate with the official ImgEdit prompt templates:

```bash
export OPENAI_BASE_URL="https://inference-api.nvidia.com/v1"

python -m agent_banana_repro.cli eval-imgedit-basic \
  --data-dir data/imgedit \
  --result-img-folder runs/imgedit_basic_nvidia_full/edited_images \
  --output-dir runs/imgedit_basic_nvidia_full/eval \
  --types add,adjust,replace,remove \
  --workers 12 \
  --judge-model openai/openai/gpt-5.4
```

Compare against Agent Banana Table 2:

```bash
python -m agent_banana_repro.cli compare-imgedit-paper \
  --typescore-json runs/imgedit_basic_nvidia_full/eval/typescore.json \
  --output-dir runs/imgedit_basic_nvidia_full/paper_comparison
```

This run uses the public ImgEdit data and the official evaluation prompt
templates, but uses NVIDIA GPT-5.4 as the judge rather than the GPT-4o endpoint
hardcoded in the original ImgEdit evaluation script.

## Vision Banana Task Sweep

The Vision Banana paper evaluates generation, segmentation, depth, and surface
normal tasks. For a vanilla Agent Banana test, the executor is used directly as
an image-to-image generator; no Agent Banana planner, model head, fine-tuning, or
task-specific architecture is added. The added code is only a dataset/metric
wrapper.

Downloaded data lives under:

```bash
data/vision_banana/
```

Check local dataset availability:

```bash
python -m agent_banana_repro.cli check-vision-banana-data \
  --data-root . \
  --output-dir runs/vision_banana_data_status
```

Run the completed vanilla tasks:

```bash
export NVIDIA_API_KEY="<your-key>"

python -m agent_banana_repro.cli run-vision-banana-task \
  --task nyuv2-depth \
  --data-dir data/vision_banana/nyuv2 \
  --output-dir runs/vision_banana_vanilla/nyuv2_depth \
  --workers 8

python -m agent_banana_repro.cli run-vision-banana-task \
  --task nyuv2-normals \
  --data-dir data/vision_banana/nyuv2 \
  --output-dir runs/vision_banana_vanilla/nyuv2_normals \
  --workers 8

python -m agent_banana_repro.cli run-vision-banana-task \
  --task diode-indoor-depth \
  --data-dir data/vision_banana/DIODE \
  --output-dir runs/vision_banana_vanilla/diode_indoor_depth \
  --workers 8

python -m agent_banana_repro.cli run-vision-banana-task \
  --task diode-outdoor-depth \
  --data-dir data/vision_banana/DIODE \
  --output-dir runs/vision_banana_vanilla/diode_outdoor_depth \
  --workers 8

python -m agent_banana_repro.cli run-vision-banana-task \
  --task reasonseg \
  --data-dir data/vision_banana/ReasonSeg \
  --output-dir runs/vision_banana_vanilla/reasonseg \
  --workers 8

python -m agent_banana_repro.cli run-vision-banana-task \
  --task refcocog \
  --data-dir data/vision_banana/RefCOCOg \
  --output-dir runs/vision_banana_vanilla/refcocog \
  --workers 16
```

The resulting report is:

```bash
runs/vision_banana_vanilla/VISION_BANANA_VANILLA_RESULTS.md
```

Cityscapes official data requires registration. A public HF mirror was found,
but its JPEG XL files could not be decoded reliably in this environment without
breaking the current conda stack. SA-Co/Gold is gated and its public JSON release
does not bundle image bytes. KITTI, nuScenes, ScanNet, and several other geometry
datasets require their own registration or manual dataset conversion.

For NYUv2 normals, the current local data preparation computes normal targets
from the filled NYUv2 depth maps when Ladicky/MarrRevisited normals are absent.
That is useful as a vanilla sanity check, but it is not the same target source as
the Vision Banana paper's NYUv2 normal benchmark.

## SWE-bench Multimodal

This wrapper runs the vanilla Agent Banana reasoning style on SWE-bench
Multimodal without adding a SWE-specific repository agent. It uses the issue
text and problem-statement images only, then asks the model for a unified git
diff. Gold patches and tests are used only after inference for proxy summaries.

Prepare the full HF dataset and issue images:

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
export NVIDIA_MODEL="openai/openai/gpt-5.4"

python -m agent_banana_repro.cli run-swebench-mm-vanilla \
  --data-dir data/swebench_multimodal \
  --output-dir runs/swebench_multimodal_vanilla \
  --split all \
  --workers 4 \
  --model openai/openai/gpt-5.4
```

Current full run:

| Split | N | Gold available | Non-empty patches | Parseable diffs | Exact gold file set | Mean file precision | Mean file recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev | 102 | 102 | 101 | 101 | 16 | 0.3913 | 0.2738 |
| test | 510 | 0 | 504 | 504 | 0 | n/a | n/a |
| overall | 612 | 102 | 605 | 605 | 16 | 0.3913 | 0.2738 |

Official resolved@1 is blocked in this workspace because `sb-cli`,
`SWEBENCH_API_KEY`, and Docker are unavailable. The ready-to-submit prediction
files are:

```bash
runs/swebench_multimodal_vanilla/predictions.json
runs/swebench_multimodal_vanilla/predictions.jsonl
runs/swebench_multimodal_vanilla/predictions_dev.json
runs/swebench_multimodal_vanilla/predictions_test.json
runs/swebench_multimodal_vanilla/predictions_dev_harness.jsonl
```

The JSON files follow the `sb-cli` documentation shape. I installed `sb-cli` in
`tools/sb-cli-venv/`; the current environment rejects submission because
`SWEBENCH_API_KEY` is not set. Once credentials are available, run:

```bash
export SWEBENCH_API_KEY="<your-swebench-key>"

tools/sb-cli-venv/bin/sb-cli submit swe-bench-m dev \
  --predictions_path runs/swebench_multimodal_vanilla/predictions_dev.json \
  --run_id agent_banana_vanilla_gpt54_dev \
  --output_dir runs/swebench_multimodal_vanilla/official_reports \
  --overwrite 1

tools/sb-cli-venv/bin/sb-cli submit swe-bench-m test \
  --predictions_path runs/swebench_multimodal_vanilla/predictions_test.json \
  --run_id agent_banana_vanilla_gpt54_test \
  --output_dir runs/swebench_multimodal_vanilla/official_reports \
  --overwrite 1
```

For local dev-set Docker evaluation, see `docs/SWEBENCH_MM_DOCKER_EVAL.md`.
Once Docker is installed and reachable:

```bash
MAX_WORKERS=1 bash scripts/run_swebench_mm_dev_docker_eval.sh
```

## Manifest Schema

Each line is a session:

```json
{
  "session_id": "example",
  "image_path": "images/source.png",
  "initial_state": {"objects": [{"id": "cup", "name": "cup", "bbox": [10, 20, 80, 90], "color": "red"}]},
  "turns": [
    {
      "instruction": "Change the cup to blue.",
      "commands": [{"action": "adjust", "target_id": "cup", "attribute": "color", "value": "blue"}],
      "target_state": {"objects": [{"id": "cup", "name": "cup", "bbox": [10, 20, 80, 90], "color": "blue"}]}
    }
  ]
}
```

`commands` are optional for a true planner run, but useful for oracle/debug and
for reproducing the paper's symbolic data engine.
