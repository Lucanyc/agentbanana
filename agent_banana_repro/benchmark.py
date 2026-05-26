from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw

from .schemas import BenchmarkSession, BenchmarkTurn
from .utils import write_jsonl


def load_manifest(path: Path) -> list[BenchmarkSession]:
    root = path.parent
    sessions: list[BenchmarkSession] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        image_path = Path(row["image_path"])
        if not image_path.is_absolute():
            image_path = root / image_path
        sessions.append(
            BenchmarkSession(
                session_id=row["session_id"],
                image_path=image_path,
                initial_state=__import__("agent_banana_repro.schemas", fromlist=["SceneState"]).SceneState.from_dict(row.get("initial_state")),
                turns=[BenchmarkTurn.from_dict(turn) for turn in row.get("turns", [])],
                metadata=row.get("metadata", {}),
            )
        )
    return sessions


def create_smoke_hdd(root: Path, image_size: tuple[int, int] = (1600, 1000)) -> Path:
    """Create a tiny HDD-Bench-compatible manifest for pipeline verification."""

    data_root = root / "data" / "hdd_smoke"
    image_root = data_root / "images"
    image_root.mkdir(parents=True, exist_ok=True)
    image_path = image_root / "session_001_source.png"
    _draw_smoke_source(image_path, image_size)
    manifest = data_root / "manifest.jsonl"
    initial_state = {
        "objects": [
            {"id": "table", "name": "white table", "bbox": [720, 510, 360, 170], "color": "white", "shape": "rectangle", "material": "wood"},
            {"id": "cooler", "name": "cooler", "bbox": [475, 610, 210, 150], "color": "blue", "shape": "rectangle", "material": "plastic"},
            {"id": "bucket", "name": "bucket", "bbox": [1090, 650, 160, 150], "color": "gray", "shape": "ellipse", "material": "metal"},
        ]
    }
    turn1_state = {
        "objects": [
            {"id": "table", "name": "white table", "bbox": [720, 510, 360, 170], "color": "white", "shape": "rectangle", "material": "wood"},
            {"id": "cooler", "name": "cooler", "bbox": [475, 610, 210, 150], "color": "sea-foam green", "shape": "rectangle", "material": "plastic"},
            {"id": "bucket", "name": "bucket", "bbox": [1090, 650, 160, 150], "color": "gray", "shape": "ellipse", "material": "metal"},
        ]
    }
    turn2_state = {
        "objects": [
            {"id": "table", "name": "white table", "bbox": [720, 510, 360, 170], "color": "white", "shape": "rectangle", "material": "wood"},
            {"id": "cooler", "name": "cooler", "bbox": [475, 610, 210, 150], "color": "sea-foam green", "shape": "rectangle", "material": "plastic"},
            {"id": "bucket", "name": "bucket", "bbox": [1090, 650, 160, 150], "color": "gray", "shape": "ellipse", "material": "metal"},
            {"id": "lantern", "name": "rustic lantern", "bbox": [1090, 620, 90, 130], "shape": "lantern"},
        ]
    }
    turn3_state = {
        "objects": [
            {"id": "table", "name": "white table", "bbox": [720, 510, 360, 170], "color": "white", "shape": "rectangle", "material": "wood"},
            {"id": "cooler", "name": "cooler", "bbox": [475, 610, 210, 150], "color": "sea-foam green", "shape": "rectangle", "material": "plastic"},
            {"id": "lantern", "name": "rustic lantern", "bbox": [1090, 620, 90, 130], "shape": "lantern"},
        ]
    }
    rows = [
        {
            "session_id": "smoke_001",
            "image_path": "images/session_001_source.png",
            "initial_state": initial_state,
            "turns": [
                {
                    "instruction": "Change that bright blue cooler under the shelter to a softer sea-foam green, but leave the table and bucket alone.",
                    "commands": [{"action": "adjust", "target_id": "cooler", "attribute": "color", "value": "sea-foam green", "prompt": "Change only the cooler to sea-foam green."}],
                    "target_state": turn1_state,
                },
                {
                    "instruction": "Drop a small rustic lantern in the grass just to the right of the white table.",
                    "commands": [
                        {
                            "action": "add",
                            "prompt": "Add a small rustic lantern in the grass right of the table.",
                            "object": {"id": "lantern", "name": "rustic lantern", "bbox": [1090, 620, 90, 130], "shape": "lantern"},
                        }
                    ],
                    "target_state": turn2_state,
                },
                {
                    "instruction": "Remove the bucket in front without disturbing the cooler or lantern.",
                    "commands": [{"action": "remove", "target_id": "bucket", "prompt": "Remove only the bucket."}],
                    "target_state": turn3_state,
                },
            ],
            "metadata": {"source": "synthetic smoke set", "note": "Official HDD-Bench is not public in the current repo."},
        }
    ]
    write_jsonl(manifest, rows)
    return manifest


def attempt_official_download(root: Path, hf_repo: str | None = None) -> dict:
    status = {
        "official_github": "https://github.com/taco-group/agent-banana",
        "official_hf_repo": hf_repo,
        "downloaded": False,
        "manifest": None,
        "notes": [],
    }
    if hf_repo:
        try:
            from huggingface_hub import snapshot_download

            local_dir = root / "data" / "hdd_bench_official"
            snapshot_download(repo_id=hf_repo, repo_type="dataset", local_dir=str(local_dir))
            candidates = list(local_dir.rglob("manifest.jsonl")) + list(local_dir.rglob("*hdd*.jsonl"))
            if candidates:
                status.update(downloaded=True, manifest=str(candidates[0]))
            else:
                status["notes"].append("Downloaded HF repo, but no manifest-like JSONL was found.")
        except Exception as exc:
            status["notes"].append(f"HF download failed: {exc!r}")
    else:
        status["notes"].append("No public HDD-Bench HF dataset id was discoverable; pass --hf-repo when the authors release it.")
    out = root / "data" / "download_status.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
    return status


def _draw_smoke_source(path: Path, size: tuple[int, int]) -> None:
    width, height = size
    image = Image.new("RGB", size, (188, 211, 198))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, int(height * 0.58), width, height), fill=(97, 142, 86))
    draw.rectangle((160, 150, width - 160, 560), fill=(215, 205, 177))
    draw.polygon([(150, 165), (width // 2, 55), (width - 150, 165)], fill=(96, 73, 55))
    draw.rectangle((720, 510, 1080, 680), fill=(240, 240, 230), outline=(70, 70, 70), width=4)
    draw.rectangle((475, 610, 685, 760), fill=(43, 112, 214), outline=(30, 50, 90), width=5)
    draw.ellipse((1090, 650, 1250, 800), fill=(135, 140, 142), outline=(55, 60, 62), width=5)
    draw.rectangle((760, 440, 1040, 520), fill=(238, 238, 228), outline=(70, 70, 70), width=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
