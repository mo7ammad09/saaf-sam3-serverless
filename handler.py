#!/usr/bin/env python3
"""RunPod Serverless SAM3 probe worker for Saaf MRL.

This worker is intentionally isolated from the old football-analysis RunPod
endpoint. It does not render videos and does not change identities. It receives
review samples (image + bbox), asks SAM3 for an object mask, then returns
mask-aware color evidence and a preview image.
"""

from __future__ import annotations

import base64
import io
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

try:
    import runpod
except ImportError:  # pragma: no cover - local debugging without RunPod
    runpod = None


SCHEMA_VERSION = "saaf_sam3_probe_v1"
DEFAULT_CONFIDENCE_THRESHOLD = float(os.environ.get("SAM3_CONFIDENCE_THRESHOLD", "0.35"))
DEFAULT_DEVICE = os.environ.get("SAM3_DEVICE", "cuda")
GREEN_HUE_MIN = 35
GREEN_HUE_MAX = 95
MIN_NON_GRASS_PIXELS = 25

_MASKER: "Sam3ImageBoxMasker | None" = None


def _jsonable(value: Any) -> Any:
    """Convert NumPy/Python objects into JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _strip_data_uri(image_b64: str) -> str:
    if "," in image_b64 and image_b64.strip().lower().startswith("data:"):
        return image_b64.split(",", 1)[1]
    return image_b64


def decode_image_bgr(image_b64: str) -> np.ndarray:
    """Decode a base64 image into OpenCV BGR."""
    raw = base64.b64decode(_strip_data_uri(image_b64))
    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image_b64")
    return image


def encode_jpeg_b64(image_bgr: np.ndarray, quality: int = 86) -> str:
    """Encode OpenCV BGR image as base64 JPEG."""
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("Could not encode preview image")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def normalize_box_xyxy(bbox: list[float], width: int, height: int) -> list[float]:
    """Convert absolute xyxy bbox into SAM3 normalized cxcywh."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    cx = ((x1 + x2) / 2.0) / max(width, 1)
    cy = ((y1 + y2) / 2.0) / max(height, 1)
    bw = max(1.0, x2 - x1) / max(width, 1)
    bh = max(1.0, y2 - y1) / max(height, 1)
    return [cx, cy, bw, bh]


def clamp_bbox(bbox: list[float], width: int, height: int, pad_ratio: float = 0.12) -> tuple[int, int, int, int]:
    """Clamp bbox to image with optional padding."""
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    px = int(bw * pad_ratio)
    py = int(bh * pad_ratio)
    return (
        max(0, x1 - px),
        max(0, y1 - py),
        min(width, x2 + px),
        min(height, y2 + py),
    )


def bbox_mask(shape: tuple[int, int], bbox: list[float]) -> np.ndarray:
    """Create a boolean mask for a bbox."""
    h, w = shape
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1 = max(0, min(w, x1))
    x2 = max(0, min(w, x2))
    y1 = max(0, min(h, y1))
    y2 = max(0, min(h, y2))
    mask = np.zeros((h, w), dtype=bool)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = True
    return mask


def mask_iou(mask: np.ndarray, bbox: list[float]) -> float:
    """Estimate how much a mask overlaps the requested bbox."""
    box = bbox_mask(mask.shape, bbox)
    inter = np.logical_and(mask, box).sum()
    union = np.logical_or(mask, box).sum()
    if union <= 0:
        return 0.0
    return float(inter / union)


def color_stats_from_mask(frame_bgr: np.ndarray, mask: np.ndarray, bbox: list[float]) -> dict[str, Any]:
    """Extract shirt-area color stats using the SAM3 mask and grass suppression."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return {"available": False, "reason": "empty_bbox"}

    torso_y1 = y1 + int((y2 - y1) * 0.10)
    torso_y2 = y1 + int((y2 - y1) * 0.60)
    torso = frame_bgr[torso_y1:torso_y2, x1:x2]
    torso_mask = mask[torso_y1:torso_y2, x1:x2]
    if torso.size == 0 or int(torso_mask.sum()) == 0:
        return {"available": False, "reason": "empty_mask_torso"}

    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB)
    green = (
        (hsv[:, :, 0] >= GREEN_HUE_MIN)
        & (hsv[:, :, 0] <= GREEN_HUE_MAX)
        & (hsv[:, :, 1] >= 35)
        & (hsv[:, :, 2] >= 25)
    )
    usable = torso_mask & ~green
    if int(usable.sum()) < MIN_NON_GRASS_PIXELS:
        usable = torso_mask
    if int(usable.sum()) < MIN_NON_GRASS_PIXELS:
        return {
            "available": False,
            "reason": "too_few_mask_pixels",
            "mask_pixels": int(torso_mask.sum()),
        }

    hsv_px = hsv[usable]
    lab_px = lab[usable]
    bgr_px = torso[usable]
    return {
        "available": True,
        "pixel_count": int(usable.sum()),
        "mask_torso_pixels": int(torso_mask.sum()),
        "grass_removed_pixels": int((torso_mask & green).sum()),
        "hsv_median": np.median(hsv_px, axis=0),
        "hsv_mean": np.mean(hsv_px, axis=0),
        "lab_median": np.median(lab_px, axis=0),
        "lab_mean": np.mean(lab_px, axis=0),
        "bgr_median": np.median(bgr_px, axis=0),
        "bgr_mean": np.mean(bgr_px, axis=0),
    }


def make_preview(frame_bgr: np.ndarray, mask: np.ndarray, bbox: list[float]) -> np.ndarray:
    """Create a small grayscale-background preview with the mask highlighted."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = clamp_bbox(bbox, w, h, pad_ratio=0.18)
    crop = frame_bgr[y1:y2, x1:x2].copy()
    crop_mask = mask[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    preview = np.where(crop_mask[:, :, None], crop, (gray_bgr * 0.45).astype(np.uint8))
    contours, _ = cv2.findContours(crop_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(preview, contours, -1, (0, 255, 0), 2)
    return preview


@dataclass
class Sam3ImageBoxMasker:
    """Small wrapper around SAM3 image segmentation with box prompts."""

    device: str
    confidence_threshold: float

    def __post_init__(self) -> None:
        sam3_root = os.environ.get("SAM3_ROOT", "/app/sam3")
        if sam3_root and Path(sam3_root).exists():
            sys.path.insert(0, sam3_root)

        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        checkpoint = os.environ.get("SAM3_CHECKPOINT") or None
        load_from_hf = os.environ.get("SAM3_LOAD_FROM_HF", "1").strip().lower() not in {
            "0",
            "false",
            "no",
        }
        self.model = build_sam3_image_model(
            device=self.device,
            checkpoint_path=checkpoint,
            load_from_HF=load_from_hf,
            enable_segmentation=True,
        )
        self.processor = Sam3Processor(
            self.model,
            device=self.device,
            confidence_threshold=self.confidence_threshold,
        )

    def predict_mask(self, frame_bgr: np.ndarray, bbox: list[float]) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Return the best mask for a bbox prompt."""
        height, width = frame_bgr.shape[:2]
        image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        state = self.processor.set_image(image)
        box = normalize_box_xyxy(bbox, width, height)
        output = self.processor.add_geometric_prompt(box=box, label=True, state=state)
        masks = output.get("masks")
        scores = output.get("scores")
        boxes = output.get("boxes")
        if masks is None or len(masks) == 0:
            return None, {"status": "no_mask"}

        masks_np = masks.detach().cpu().numpy()
        if masks_np.ndim == 4:
            masks_np = masks_np[:, 0]
        scores_np = (
            scores.detach().cpu().numpy()
            if scores is not None
            else np.ones((masks_np.shape[0],), dtype=float)
        )
        boxes_np = boxes.detach().cpu().numpy() if boxes is not None else []

        best_idx = 0
        best_score = -1.0
        for idx, mask in enumerate(masks_np):
            bool_mask = mask.astype(bool)
            overlap = mask_iou(bool_mask, bbox)
            score = float(scores_np[idx]) + overlap
            if score > best_score:
                best_score = score
                best_idx = idx

        best_mask = masks_np[best_idx].astype(bool)
        return best_mask, {
            "status": "ok",
            "score": float(scores_np[best_idx]) if len(scores_np) > best_idx else None,
            "mask_iou_with_bbox": mask_iou(best_mask, bbox),
            "sam3_box": boxes_np[best_idx].tolist() if len(boxes_np) > best_idx else None,
            "candidate_count": int(masks_np.shape[0]),
        }


def get_masker() -> Sam3ImageBoxMasker:
    """Load SAM3 lazily so health checks are cheap."""
    global _MASKER
    if _MASKER is None:
        _MASKER = Sam3ImageBoxMasker(
            device=DEFAULT_DEVICE,
            confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        )
    return _MASKER


def process_sample(sample: dict[str, Any], include_preview: bool = True) -> dict[str, Any]:
    """Process one review sample."""
    started = time.time()
    image_b64 = sample.get("image_b64")
    if not image_b64:
        return {**sample, "status": "error", "error": "missing image_b64"}
    frame = decode_image_bgr(str(image_b64))
    h, w = frame.shape[:2]
    bbox = sample.get("bbox")
    if not bbox:
        bbox = [0, 0, w, h]
    if len(bbox) != 4:
        return {**sample, "status": "error", "error": "bbox must be [x1,y1,x2,y2]"}
    bbox = [float(v) for v in bbox]

    masker = get_masker()
    mask, meta = masker.predict_mask(frame, bbox)
    if mask is None:
        return {
            "track_id": sample.get("track_id"),
            "frame_idx": sample.get("frame_idx"),
            "role": sample.get("role"),
            "team": sample.get("team"),
            "status": meta.get("status", "no_mask"),
            "sam3": meta,
            "elapsed_sec": round(time.time() - started, 4),
        }

    result = {
        "track_id": sample.get("track_id"),
        "frame_idx": sample.get("frame_idx"),
        "role": sample.get("role"),
        "team": sample.get("team"),
        "status": "ok",
        "image_size": {"width": int(w), "height": int(h)},
        "bbox": bbox,
        "sam3": meta,
        "mask_pixels": int(mask.sum()),
        "mask_bbox_iou": meta.get("mask_iou_with_bbox"),
        "masked_color": color_stats_from_mask(frame, mask, bbox),
        "elapsed_sec": round(time.time() - started, 4),
    }
    if include_preview:
        result["preview_jpeg_b64"] = encode_jpeg_b64(make_preview(frame, mask, bbox))
    return result


def process_input(payload: dict[str, Any]) -> dict[str, Any]:
    """Run the requested SAM3 probe mode."""
    mode = str(payload.get("mode") or "bundle_samples")
    if mode == "health":
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "ok",
            "service": "saaf-sam3-serverless",
            "sam3_root": os.environ.get("SAM3_ROOT", "/app/sam3"),
            "device": DEFAULT_DEVICE,
            "loaded": _MASKER is not None,
        }

    include_preview = bool(payload.get("include_preview", True))
    if mode == "image_mask":
        samples = [payload]
    elif mode == "bundle_samples":
        samples = payload.get("samples") or []
        if not isinstance(samples, list):
            raise ValueError("samples must be a list")
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    max_samples = int(payload.get("max_samples") or len(samples))
    selected = samples[:max_samples]
    started = time.time()
    results = [process_sample(sample, include_preview=include_preview) for sample in selected]
    ok_count = sum(1 for item in results if item.get("status") == "ok")
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "mode": mode,
        "requested_count": len(samples),
        "processed_count": len(selected),
        "ok_count": ok_count,
        "device": DEFAULT_DEVICE,
        "elapsed_sec": round(time.time() - started, 4),
        "results": _jsonable(results),
    }


def handler(event: dict[str, Any]) -> dict[str, Any]:
    """RunPod Serverless entrypoint."""
    payload = event.get("input", {}) or {}
    try:
        return process_input(payload)
    except Exception as exc:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(limit=8),
            "recoverable": True,
        }


if __name__ == "__main__":
    if runpod is None:
        raise RuntimeError("runpod is not installed. Install requirements.txt or run inside RunPod.")
    runpod.serverless.start({"handler": handler})
