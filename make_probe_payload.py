#!/usr/bin/env python3
"""Build a small RunPod payload from an MRL bundle sample.

The payload is intentionally image-based. It lets us test the isolated SAM3
endpoint on one or a few review samples before wiring it into a larger flow.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
from typing import Any

import cv2

try:
    import requests
except ImportError:  # pragma: no cover - optional submit mode
    requests = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a SAM3 RunPod probe payload")
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--track-id", type=int, default=None)
    parser.add_argument("--frame-idx", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=1)
    parser.add_argument("--source", choices=["locks", "review", "both"], default="locks")
    parser.add_argument("--full-frame", action="store_true", help="Send full frame with original bbox")
    parser.add_argument("--pad-ratio", type=float, default=0.25)
    parser.add_argument("--include-preview", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("sam3_probe_payload.json"))
    parser.add_argument("--submit", action="store_true", help="Submit payload to RunPod runsync")
    parser.add_argument("--runpod-endpoint-id", default=os.environ.get("RUNPOD_SAM3_ENDPOINT_ID"))
    parser.add_argument("--runpod-api-key", default=os.environ.get("RUNPOD_API_KEY"))
    parser.add_argument("--response-output", type=Path, default=Path("sam3_probe_response.json"))
    return parser.parse_args()


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def image_to_b64(image_bgr) -> str:
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise ValueError("Could not encode sample image")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def clamp_bbox(bbox: list[int], width: int, height: int, pad_ratio: float) -> tuple[int, int, int, int]:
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


def collect_samples(bundle_dir: Path, source: str) -> tuple[list[dict[str, Any]], Path | None]:
    queue = load_json(bundle_dir / "review_queue.json", {})
    locks = load_json(bundle_dir / "human_locks.json", {"locks": []})
    video_raw = queue.get("video") or queue.get("source_video") or queue.get("video_path")
    video_path = Path(video_raw) if video_raw else None
    samples: list[dict[str, Any]] = []
    seen: set[tuple[int, int, tuple[int, ...]]] = set()

    if source in {"locks", "both"}:
        for lock in locks.get("locks", []):
            if lock.get("type") != "sample_lock":
                continue
            bbox = [int(v) for v in lock.get("bbox", [])]
            key = (int(lock["track_id"]), int(lock["frame_idx"]), tuple(bbox))
            if key in seen:
                continue
            seen.add(key)
            samples.append(
                {
                    "sample_source": "human_lock",
                    "track_id": key[0],
                    "frame_idx": key[1],
                    "bbox": bbox,
                    "role": lock.get("role"),
                    "team": lock.get("team"),
                }
            )

    if source in {"review", "both"}:
        for item in queue.get("items", []):
            track_id = int(item.get("track_id"))
            for sample in item.get("sample_crops", []):
                bbox = [int(v) for v in sample.get("bbox", [])]
                key = (track_id, int(sample.get("frame_idx")), tuple(bbox))
                if key in seen:
                    continue
                seen.add(key)
                samples.append(
                    {
                        "sample_source": "review_queue",
                        "track_id": track_id,
                        "frame_idx": key[1],
                        "bbox": bbox,
                        "role": sample.get("role") or item.get("role"),
                        "team": sample.get("team") or item.get("team"),
                    }
                )

    samples.sort(key=lambda item: (int(item["track_id"]), int(item["frame_idx"])))
    return samples, video_path


def filter_samples(samples: list[dict[str, Any]], track_id: int | None, frame_idx: int | None) -> list[dict[str, Any]]:
    out = []
    for sample in samples:
        if track_id is not None and int(sample["track_id"]) != track_id:
            continue
        if frame_idx is not None and int(sample["frame_idx"]) != frame_idx:
            continue
        out.append(sample)
    return out


def attach_images(
    samples: list[dict[str, Any]],
    video_path: Path,
    full_frame: bool,
    pad_ratio: float,
) -> list[dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    records: list[dict[str, Any]] = []
    for sample in samples:
        frame_idx = int(sample["frame_idx"])
        bbox = [int(v) for v in sample.get("bbox", [])]
        if len(bbox) != 4:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        if full_frame:
            image = frame
            prompt_bbox = bbox
            image_mode = "full_frame"
        else:
            x1, y1, x2, y2 = clamp_bbox(bbox, w, h, pad_ratio=pad_ratio)
            image = frame[y1:y2, x1:x2]
            prompt_bbox = [bbox[0] - x1, bbox[1] - y1, bbox[2] - x1, bbox[3] - y1]
            image_mode = "padded_crop"
        if image.size == 0:
            continue
        records.append(
            {
                "track_id": sample.get("track_id"),
                "frame_idx": frame_idx,
                "bbox": prompt_bbox,
                "original_bbox": bbox,
                "image_mode": image_mode,
                "role": sample.get("role"),
                "team": sample.get("team"),
                "sample_source": sample.get("sample_source"),
                "image_b64": image_to_b64(image),
            }
        )
    cap.release()
    return records


def submit_runsync(endpoint_id: str, api_key: str, payload: dict[str, Any]) -> dict[str, Any]:
    if requests is None:
        raise RuntimeError("requests is not installed; cannot submit")
    url = f"https://api.runpod.ai/v2/{endpoint_id}/runsync"
    response = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"input": payload},
        timeout=600,
    )
    response.raise_for_status()
    return response.json()


def main() -> int:
    args = parse_args()
    samples, video_from_queue = collect_samples(args.bundle_dir, args.source)
    samples = filter_samples(samples, args.track_id, args.frame_idx)
    samples = samples[: max(args.max_samples, 1)]
    video_path = args.video or video_from_queue
    if video_path is None:
        raise ValueError("Video path not found. Pass --video explicitly.")
    records = attach_images(samples, video_path, args.full_frame, args.pad_ratio)
    payload = {
        "mode": "bundle_samples",
        "include_preview": bool(args.include_preview),
        "max_samples": len(records),
        "samples": records,
    }
    save_json(args.output, payload)
    print(f"Wrote payload: {args.output}")
    print(f"Samples: {len(records)}")

    if args.submit:
        if not args.runpod_endpoint_id or not args.runpod_api_key:
            raise ValueError("Set RUNPOD_SAM3_ENDPOINT_ID and RUNPOD_API_KEY, or pass flags.")
        response = submit_runsync(args.runpod_endpoint_id, args.runpod_api_key, payload)
        save_json(args.response_output, response)
        print(f"Wrote RunPod response: {args.response_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
