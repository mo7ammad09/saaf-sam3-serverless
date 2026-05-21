# Saaf SAM3 Serverless Probe

This is a separate RunPod Serverless worker for the Saaf/MRL project. It is not
the old football tactical endpoint.

Purpose:

- Receive one or more review samples: image/crop + bbox.
- Run SAM3 with a box prompt.
- Return object mask evidence, mask-aware shirt color stats, and preview JPEGs.
- Help MRL decide team/role evidence before final render.

It does not:

- render final videos,
- rewrite track IDs,
- replace human locks,
- touch the old RunPod endpoint.

## Input Contract

Use `mode=health`:

```json
{
  "input": {
    "mode": "health"
  }
}
```

Use `mode=bundle_samples`:

```json
{
  "input": {
    "mode": "bundle_samples",
    "include_preview": true,
    "samples": [
      {
        "track_id": 11,
        "frame_idx": 1533,
        "bbox": [8, 8, 82, 180],
        "role": "REF",
        "team": null,
        "image_b64": "BASE64_JPEG_HERE"
      }
    ]
  }
}
```

`bbox` must be `[x1, y1, x2, y2]` in the submitted image coordinates. For a
padded crop, the client rewrites the original bbox into crop coordinates.

## Output Contract

The response uses `schema_version=saaf_sam3_probe_v1` and returns one record per
sample:

- `status`
- `sam3.score`
- `sam3.mask_iou_with_bbox`
- `mask_pixels`
- `masked_color.hsv_median`
- `masked_color.lab_median`
- optional `preview_jpeg_b64`

The `masked_color` values are evidence only. They should feed the MRL profile
builder, not override a human lock.

## Build

The preferred build path is GitHub Actions. Push to `main`, then the workflow
publishes:

```text
ghcr.io/mo7ammad09/saaf-sam3-serverless:probe
```

Manual local build, only if Docker is healthy and you are okay downloading a
large CUDA base image:

```bash
docker buildx build \
  --platform linux/amd64 \
  -t ghcr.io/mo7ammad09/saaf-sam3-serverless:probe \
  --push .
```

Recommended RunPod image:

```text
ghcr.io/mo7ammad09/saaf-sam3-serverless:probe
```

## RunPod Endpoint Setup

Create a new Serverless endpoint, separate from the old tactical endpoint.

Suggested env vars:

```text
SAM3_ROOT=/app/sam3
SAM3_DEVICE=cuda
SAM3_LOAD_FROM_HF=1
SAM3_CONFIDENCE_THRESHOLD=0.35
HF_TOKEN=<your_huggingface_token_if_required>
```

If you download a checkpoint into the image or volume, set:

```text
SAM3_LOAD_FROM_HF=0
SAM3_CHECKPOINT=/models/sam3.pt
```

GPU suggestion for first probe:

- A10/A40 is acceptable for image probes.
- A100 is better for larger batches/video later.

## Build a Payload from Match 001

Example using the existing MRL bundle:

```bash
python make_probe_payload.py \
  --bundle-dir "/Users/momac/Desktop/ SAAS projects/Saafproject/phase1/mrl/match_001" \
  --track-id 11 \
  --frame-idx 1533 \
  --max-samples 1 \
  --include-preview \
  --output /tmp/sam3_probe_payload.json
```

Submit to the new endpoint:

```bash
export RUNPOD_SAM3_ENDPOINT_ID="your_endpoint_id"
export RUNPOD_API_KEY="your_key"

python make_probe_payload.py \
  --bundle-dir "/Users/momac/Desktop/ SAAS projects/Saafproject/phase1/mrl/match_001" \
  --track-id 11 \
  --frame-idx 1533 \
  --max-samples 1 \
  --include-preview \
  --submit \
  --output /tmp/sam3_probe_payload.json \
  --response-output /tmp/sam3_probe_response.json
```

## How This Fits MRL

The safe flow is:

1. MRL review bundle selects suspicious samples.
2. This endpoint generates masks and cleaner shirt-color evidence.
3. MRL stores the SAM3 response as sidecar evidence.
4. Match-specific classifier uses this evidence after human locks.
5. Final render applies human locks and safe segment decisions.

SAM3 is a mask/evidence assistant. It is not the identity resolver by itself.
