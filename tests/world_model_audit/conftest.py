"""CPU test fixtures for world_model_audit (stubs stable_worldmodel.policy.BasePolicy if absent)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_base_policy_stub() -> None:
    try:
        import stable_worldmodel.policy  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    swm = types.ModuleType("stable_worldmodel")
    swm_policy = types.ModuleType("stable_worldmodel.policy")

    class BasePolicy:
        def __init__(self):
            self.env = None
            self.transform = {}

        def _prepare_info(self, info_dict: dict) -> dict:
            return dict(info_dict)

    swm_policy.BasePolicy = BasePolicy
    swm.policy = swm_policy
    sys.modules["stable_worldmodel"] = swm
    sys.modules["stable_worldmodel.policy"] = swm_policy


def _ensure_stable_pretraining_stub() -> None:
    try:
        import stable_pretraining  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    spt = types.ModuleType("stable_pretraining")
    backbone = types.ModuleType("stable_pretraining.backbone")
    utils = types.ModuleType("stable_pretraining.backbone.utils")
    utils.vit_hf = None
    backbone.utils = utils
    spt.backbone = backbone
    sys.modules["stable_pretraining"] = spt
    sys.modules["stable_pretraining.backbone"] = backbone
    sys.modules["stable_pretraining.backbone.utils"] = utils


_ensure_base_policy_stub()
_ensure_stable_pretraining_stub()
