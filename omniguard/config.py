"""Configuration models (loaded from YAML)."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class StreamConfig(BaseModel):
    id: str
    url: str  # rtsp://..., a file path, or a webcam index like "0"
    # Aisle zones as polygons in normalized [0,1] image coordinates.
    aisle_zones: list[list[tuple[float, float]]] = Field(default_factory=list)
    loop: bool = False  # loop file sources (handy for benchmarks)


class DetectorConfig(BaseModel):
    weights: str = "weights/omniguard_yolov8s.pt"  # YOLOv8 .pt or TensorRT .engine
    device: str = "cuda:0"
    imgsz: int = 640
    conf: float = 0.35
    iou: float = 0.5
    half: bool = True
    # Maps the model's class names to OmniGuard's canonical labels.
    label_map: dict[str, str] = Field(
        default_factory=lambda: {
            # OmniGuard's own class names (models trained with `omniguard finetune`) map to themselves.
            **{c: c for c in ("person", "helmet", "no_helmet", "vest", "no_vest", "forklift",
                              "pallet", "box", "spill", "debris")},
            "Person": "person",
            "helmet": "helmet",
            "hardhat": "helmet",
            "Hardhat": "helmet",
            "head": "head",
            "no-helmet": "no_helmet",
            "NO-Hardhat": "no_helmet",
            "vest": "vest",
            "Safety Vest": "vest",
            "no-vest": "no_vest",
            "NO-Safety Vest": "no_vest",
            "forklift": "forklift",
            "pallet": "pallet",
            "box": "box",
            "spill": "spill",
            "debris": "debris",
        }
    )


class RulesConfig(BaseModel):
    required_ppe: list[str] = Field(default_factory=lambda: ["helmet", "vest"])
    obstacle_labels: list[str] = Field(default_factory=lambda: ["pallet", "box", "spill", "debris"])
    # Person counts as "near" a forklift when the gap is below this many person-heights.
    forklift_proximity: float = 0.6
    min_person_height_px: int = 40  # skip tiny/far persons: PPE is unreadable
    # Temporal filter: a violation must appear in `hits` of the last `window` frames.
    window: int = 8
    hits: int = 5


class VLMConfig(BaseModel):
    """Stage 2: a vision-language model (via NIM) verifies flagged event clips.

    `endpoint` is the full chat URL. NVIDIA retired hosted VILA on build.nvidia.com
    in 2026, so the default is the hosted Nemotron Nano 12B v2 VL. A self-hosted
    VILA NIM works too: endpoint http://<host>:8000/v1/chat/completions .
    """

    enabled: bool = True
    endpoint: str = "https://integrate.api.nvidia.com/v1/chat/completions"
    model: str = "nvidia/nemotron-nano-12b-v2-vl"
    api_key_env: str = "NVIDIA_API_KEY"
    timeout_s: float = 30.0
    max_workers: int = 4
    verify_cooldown_s: float = 10.0  # re-verify the same track/kind at most this often
    crop_padding: float = 0.35
    # Event clip sent to VILA: `clip_frames` frames spread over the last `clip_seconds`.
    clip_frames: int = 4  # hosted VL models accept ~4-5 images per request
    clip_seconds: float = 3.0
    # Hosted NIM rejects inline images above ~180 KB, so keep them small.
    jpeg_quality: int = 80
    max_side: int = 448
    # Optional periodic whole-frame scan for hazards YOLO has no class for.
    # Off by default: only flagged clips go to the VLM.
    scene_scan_enabled: bool = False
    scene_scan_interval_s: float = 15.0


class ReasoningConfig(BaseModel):
    enabled: bool = True
    endpoint: str = "https://integrate.api.nvidia.com/v1/chat/completions"
    model: str = "nvidia/nemotron-3-nano-30b-a3b"
    api_key_env: str = "NVIDIA_API_KEY"
    timeout_s: float = 60.0
    max_steps: int = 4
    temperature: float = 0.2
    close_after_s: float = 6.0  # incident closes after this long with no new observation
    max_open_s: float = 120.0  # long incidents get an interim summary at this age
    min_observations: int = 3


class OutputConfig(BaseModel):
    incident_log: str = "outputs/incidents.jsonl"
    detections_log: str | None = None  # optional per-frame violation log
    webhook_url: str | None = None
    annotated_dir: str | None = None  # write annotated mp4 per stream when set
    stats_interval_s: float = 5.0


class Config(BaseModel):
    streams: list[StreamConfig] = Field(default_factory=list)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    rules: RulesConfig = Field(default_factory=RulesConfig)
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    reasoning: ReasoningConfig = Field(default_factory=ReasoningConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    max_batch: int = 4


_ENV_OVERRIDES = {
    "OMNIGUARD_VLM_MODEL": ("vlm", "model"),
    "OMNIGUARD_VLM_ENDPOINT": ("vlm", "endpoint"),
    "OMNIGUARD_REASONING_MODEL": ("reasoning", "model"),
    "OMNIGUARD_REASONING_ENDPOINT": ("reasoning", "endpoint"),
}


def load_config(path: str | os.PathLike) -> Config:
    data = yaml.safe_load(Path(path).read_text()) or {}
    cfg = Config.model_validate(data)
    # Hosted model IDs change; let the environment override them without editing YAML.
    for env, (section, field) in _ENV_OVERRIDES.items():
        if os.environ.get(env):
            setattr(getattr(cfg, section), field, os.environ[env])
    return cfg
