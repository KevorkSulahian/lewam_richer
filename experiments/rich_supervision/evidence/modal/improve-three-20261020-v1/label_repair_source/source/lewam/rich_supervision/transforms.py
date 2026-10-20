"""Stateless Q crop bank and exact visible-box coordinate transforms."""
import hashlib
import json


def stable_seed(*parts) -> int:
    payload = json.dumps(parts, separators=(",", ":"), ensure_ascii=True).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63-1)


def frame_crop_bank(dataset_hash, episode_id, frame_index, *, size=224, crop=202, seed=20261018, k=4):
    import random
    if not 0 < crop <= size or not 1 <= k <= (size-crop+1)**2:
        raise ValueError("Invalid crop bank geometry")
    maximum = size-crop
    points = [((size-crop)//2, (size-crop)//2)]
    rng = random.Random(stable_seed(dataset_hash, episode_id, frame_index, "pixels", seed, "q-crops-v1"))
    while len(points) < k:
        candidate = (rng.randint(0, maximum), rng.randint(0, maximum))
        if candidate not in points:
            points.append(candidate)
    return points  # top, left


def crop_choice(seed, epoch, row, slot, *, occurrence=0, k=4, training=True):
    return stable_seed(seed, epoch, row, occurrence, slot, "pixels", "q-schedule-v1") % k if training else 0


def transform_box(box, top, left, *, size=224, crop=202, min_fraction=.8):
    import math
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        raise ValueError("Nonfinite or malformed source box")
    x1,y1,x2,y2 = map(float, box)
    if not (0 <= x1 < x2 <= size and 0 <= y1 < y2 <= size):
        raise ValueError("Source box lies outside source image or has zero area")
    if not (0 <= top <= size-crop and 0 <= left <= size-crop):
        raise ValueError("Crop outside image")
    a,b,c,d = max(0., x1-left), max(0., y1-top), min(float(crop), x2-left), min(float(crop), y2-top)
    area = max(0., c-a)*max(0., d-b)
    fraction = area / ((x2-x1)*(y2-y1))
    return {"box": [max(0., min(1., v/crop)) for v in (a,b,c,d)],
            "retained_fraction": fraction, "box_valid": area > 0 and fraction >= min_fraction,
            "presence_known": area > 0, "presence": 1 if area > 0 else None}
