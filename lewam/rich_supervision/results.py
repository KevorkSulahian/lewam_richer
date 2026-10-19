"""Read complete upstream training logs without inventing missing epochs."""

from __future__ import annotations

import math
import re


def training_epochs(text: str, *, expected: int = 120) -> list[dict]:
    pattern = r"\[lewam\] ep (\d+)/(\d+)\s+train\[([^]]+)\]\s+val\[([^]]+)\]\s+lr=([^ ]+)\s+([\d.]+)s"
    rows = []
    for epoch, total, train, val, lr, elapsed in re.findall(pattern, text):
        if int(total) != expected:
            raise ValueError("Training log schedule differs from expected epochs")
        row = {"epoch": int(epoch), "learning_rate": float(lr), "seconds": float(elapsed)}
        for prefix, terms in (("train", train), ("validation", val)):
            fields = dict(pair.split("=") for pair in terms.split())
            for metric in ("act", "state", "reg", "zstd"):
                row[f"{prefix}_{metric}"] = float(fields[metric])
        if not all(math.isfinite(value) for value in row.values()):
            raise ValueError("Nonfinite epoch metric")
        rows.append(row)
    if [row["epoch"] for row in rows] != list(range(1, expected + 1)) or "[lewam] DONE" not in text:
        raise ValueError("Training log is incomplete or has duplicate/out-of-order epochs")
    return rows
