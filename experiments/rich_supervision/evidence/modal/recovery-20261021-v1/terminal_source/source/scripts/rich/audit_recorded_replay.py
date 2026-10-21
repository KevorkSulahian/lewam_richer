"""Read-only comparison of the first 128 frames of all existing reference videos.

MP4 is lossy: decoded image differences do not establish differences in raw
observations, physics, actions or causation. No simulator is executed here.
"""
from pathlib import Path
import json
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now


def decode(path):
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "1", "-i", str(path),
        "-vf", "crop=224:224:16:16", "-frames:v", "128", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    data = np.frombuffer(raw, np.uint8).reshape(-1, 224, 224, 3)
    assert len(data) == 128
    return data


def main():
    exp = ROOT / "experiments/rich_supervision"
    evidence = exp / "evidence/modal"
    left_ev = evidence / "ft-from-P-seed7-20261019-v1/fine_tuning/Original"
    right_ev = evidence / "staged-dense-seed7-20261020-v1/staged_comparison/frozen"
    left_manifest = json.loads((left_ev / "video_manifest.json").read_text())
    right_manifest = json.loads((right_ev / "video_manifest.json").read_text())
    left_out = json.loads((left_ev / "evaluation_outcome.json").read_text())
    right_out = json.loads((right_ev / "evaluation_outcome.json").read_text())
    assert left_out["checkpoint_sha256"] == right_out["checkpoint_sha256"]
    rows = []
    for i in range(20):
        name = f"env_{i}.mp4"
        left = ROOT.parent / "artifacts/fine_tuning_inference/videos/0" / name
        right = ROOT.parent / "artifacts/staged_inference/videos/0" / name
        assert file_sha256(left) == left_manifest[name]["sha256"]
        assert file_sha256(right) == right_manifest[name]["sha256"]
        a, b = decode(left), decode(right)
        mae = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=(1, 2, 3))
        unequal = np.flatnonzero(np.any(a != b, axis=(1, 2, 3)))
        visible = np.flatnonzero(mae > 1.)
        rows.append({"environment": i, "old_success": bool(left_out["episode_successes"][i]),
            "new_success": bool(right_out["episode_successes"][i]), "left_sha256": file_sha256(left),
            "right_sha256": file_sha256(right), "first_unequal_decoded_frame": int(unequal[0]) if len(unequal) else None,
            "first_mae_above_1_frame": int(visible[0]) if len(visible) else None,
            "mean_absolute_rgb_difference_per_frame": mae.tolist()})
    output = evidence / "replay-prefix-20261020-v2/replay_diagnostic/recorded_video_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, {"status": "passed", "created_at": utc_now(), "videos_sha_verified": 40,
        "prefix_recorded_frames": 128, "crop_xywh": [16, 16, 224, 224], "rgb_range": [0, 255],
        "mae_1_threshold": "Predefined descriptive threshold, not a statistical test or raw-state divergence detector.",
        "limits": "Both original MP4s are lossy. Different future frames/encoding can affect decoded prefix pixels. Recorded-frame indices are not policy action-trace indices. No causal attribution from video alone.",
        "rows": rows, "script_sha256": file_sha256(Path(__file__))})
    print(json.dumps([{k: v for k, v in r.items() if k in ['environment', 'first_unequal_decoded_frame', 'first_mae_above_1_frame']} for r in rows], indent=2))


if __name__ == "__main__": main()
