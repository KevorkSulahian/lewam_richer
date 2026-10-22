"""Validation-only early-endpoint experiment; no fitting or TEST access."""
from pathlib import Path
RUN_ID='square-early-stop-20261023-v1'
SOURCE_RUN_ID='square-from-scratch-20261022-v1'
PASS=30

def output_root(storage):return Path(storage)/'results/rich_supervision/modal'/RUN_ID
