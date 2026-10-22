"""Pinned first teacher image/cache feasibility experiment; no policy fitting."""
from pathlib import Path
RUN_ID = 'teacher-image-smoke-20261023-v1'
SCORE_RUN_ID = 'square-score-20261023-v1'
REVISION = '914f7f89142e33e77833254d9c9b90c3cef7303b'
WEIGHTS_SHA256 = '197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79'
Q_RUN_ID = 'q-prepare-20261019-v4'
DATA_SHA256 = '98a2578938aae6175a1ab1d28ce308bee45ecda1d662f4109998dfe6e04fca0b'

def output_root(storage):
    return Path(storage) / 'results/rich_supervision/modal' / RUN_ID

def model_root(storage):
    return Path(storage) / 'teachers/embeddinggemma-2' / REVISION
