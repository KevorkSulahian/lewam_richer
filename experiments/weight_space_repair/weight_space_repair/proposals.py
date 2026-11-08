"""Dependency-light validation for structured weight-edit proposals."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any


_PARAMETER_RE = re.compile(
    r"^(?:action_out\.(?:0\.(?:weight|bias)|1\.(?:weight|bias))"
    r"|blocks\.\d+\.(?:mlp_action\.(?:0|3)|qkv_action|out_action)\.(?:weight|bias)"
    r"|state_out\.(?:0\.(?:weight|bias)|1\.(?:weight|bias)))$"
)


@dataclass(frozen=True)
class WeightEdit:
    parameter: str
    operation: str
    indices: tuple[tuple[int, ...], ...]
    values: tuple[float, ...]
    rationale: str


@dataclass(frozen=True)
class EditProposal:
    schema_version: int
    proposal_id: str
    hypothesis: str
    intended_effect: str
    predicted_tradeoffs: str
    edits: tuple[WeightEdit, ...]
    diagnostic_justification: str | None = None
    max_modification_budget: tuple[tuple[str, float], ...] | None = None


@dataclass(frozen=True)
class EditBudget:
    max_changed_parameters: int = 256
    max_fraction: float = 0.0001
    max_abs_delta: float = 0.01
    max_l2_delta: float = 0.5

    def __post_init__(self) -> None:
        if self.max_changed_parameters <= 0:
            raise ValueError("max_changed_parameters must be positive")
        if not math.isfinite(self.max_fraction) or not 0 < self.max_fraction <= 1:
            raise ValueError("max_fraction must be finite and in (0, 1]")
        if not math.isfinite(self.max_abs_delta) or self.max_abs_delta <= 0:
            raise ValueError("max_abs_delta must be finite and positive")
        if not math.isfinite(self.max_l2_delta) or self.max_l2_delta <= 0:
            raise ValueError("max_l2_delta must be finite and positive")


def _object(value: Any, required: set[str], optional: set[str], where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an object")
    missing = required - value.keys()
    extra = value.keys() - required - optional
    if missing or extra:
        raise ValueError(f"{where} fields mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty string")
    return value


_BUDGET_FIELDS = ("max_changed_parameters", "max_abs_delta", "max_l2_delta")


def _declared_budget(value: Any) -> tuple[tuple[str, float], ...]:
    value = _object(value, set(_BUDGET_FIELDS), set(), "max_modification_budget")
    for name in _BUDGET_FIELDS:
        number = value[name]
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or number <= 0:
            raise ValueError(f"max_modification_budget.{name} must be a finite positive number")
    return tuple((name, float(value[name])) for name in _BUDGET_FIELDS)


def parse_proposal(
    data: Any, *, allow_negative_control: bool = False, require_declared_fields: bool = False
) -> EditProposal:
    """Parse a JSON-like object without permitting code or implicit operations.

    The diagnostic justification and declared modification budget are optional for deterministic proposals and
    required (``require_declared_fields``) for LLM proposals.
    """
    required = {"schema_version", "proposal_id", "hypothesis", "intended_effect", "predicted_tradeoffs", "edits"}
    declared = {"diagnostic_justification", "max_modification_budget"}
    data = _object(data, required | (declared if require_declared_fields else set()),
                   set() if require_declared_fields else declared, "proposal")
    if data["schema_version"] != 1:
        raise ValueError("unsupported proposal schema_version")
    if not isinstance(data["edits"], list) or not data["edits"]:
        raise ValueError("edits must be a non-empty list")

    edits = []
    seen_coordinates: set[tuple[str, tuple[int, ...]]] = set()
    for position, raw in enumerate(data["edits"]):
        row = _object(raw, {"parameter", "operation", "indices", "values", "rationale"}, set(), f"edits[{position}]")
        parameter = _text(row["parameter"], f"edits[{position}].parameter")
        if not _PARAMETER_RE.fullmatch(parameter):
            raise ValueError(f"parameter is not intervention-eligible: {parameter}")
        if parameter.startswith("state_out.") and not allow_negative_control:
            raise ValueError("state_out edits require allow_negative_control=True")
        if row["operation"] not in {"add", "set"}:
            raise ValueError(f"unsupported operation: {row['operation']!r}")
        indices = row["indices"]
        values = row["values"]
        if not isinstance(indices, list) or not indices:
            raise ValueError(f"edits[{position}].indices must be a non-empty list")
        if not isinstance(values, list) or len(values) != len(indices):
            raise ValueError(f"edits[{position}] must have one value per index")

        parsed_indices = []
        parsed_values = []
        for index, value in zip(indices, values):
            if not isinstance(index, list) or not index or any(type(i) is not int or i < 0 for i in index):
                raise ValueError(f"edits[{position}] indices must be non-negative coordinate lists")
            coordinate = tuple(index)
            key = (parameter, coordinate)
            if key in seen_coordinates:
                raise ValueError(f"duplicate coordinate: {parameter}{coordinate}")
            seen_coordinates.add(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"edits[{position}] values must be finite numbers")
            parsed_indices.append(coordinate)
            parsed_values.append(float(value))
        edits.append(
            WeightEdit(
                parameter=parameter,
                operation=row["operation"],
                indices=tuple(parsed_indices),
                values=tuple(parsed_values),
                rationale=_text(row["rationale"], f"edits[{position}].rationale"),
            )
        )

    return EditProposal(
        schema_version=1,
        proposal_id=_text(data["proposal_id"], "proposal_id"),
        hypothesis=_text(data["hypothesis"], "hypothesis"),
        intended_effect=_text(data["intended_effect"], "intended_effect"),
        predicted_tradeoffs=_text(data["predicted_tradeoffs"], "predicted_tradeoffs"),
        edits=tuple(edits),
        diagnostic_justification=(
            _text(data["diagnostic_justification"], "diagnostic_justification")
            if "diagnostic_justification" in data else None
        ),
        max_modification_budget=(
            _declared_budget(data["max_modification_budget"]) if "max_modification_budget" in data else None
        ),
    )


def load_proposal(path: str | Path, *, allow_negative_control: bool = False) -> EditProposal:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read proposal JSON at {path}: {exc}") from exc
    return parse_proposal(data, allow_negative_control=allow_negative_control)


def mean_residual_bias_proposal(
    residuals: list[list[float]],
    *,
    partition: str,
    max_coordinates: int = 7,
    max_abs_delta: float = 0.01,
) -> EditProposal:
    """Create a deterministic development-only action-output bias calibration."""
    if partition != "development":
        raise ValueError("bias calibration may only be selected from the development partition")
    if not residuals or max_coordinates <= 0 or not math.isfinite(max_abs_delta) or max_abs_delta <= 0:
        raise ValueError("residuals, positive coordinate budget, and finite delta bound are required")
    width = len(residuals[0])
    if width == 0 or any(len(row) != width for row in residuals):
        raise ValueError("residual rows must have one consistent, non-empty action dimension")
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
        for row in residuals for value in row
    ):
        raise ValueError("residuals must contain finite numeric values")

    means = [sum(row[index] for row in residuals) / len(residuals) for index in range(width)]
    selected = sorted(range(width), key=lambda index: (-abs(means[index]), index))[:max_coordinates]
    selected = [index for index in selected if means[index] != 0]
    if not selected:
        raise ValueError("development residuals yield no non-zero bias edit")
    edits = [{
        "parameter": "action_out.1.bias",
        "operation": "add",
        "indices": [[index] for index in selected],
        "values": [max(-max_abs_delta, min(max_abs_delta, means[index])) for index in selected],
        "rationale": "mean per-action residual on the fixed development examples",
    }]
    residual_digest = hashlib.sha256(
        json.dumps(residuals, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()[:12]
    return parse_proposal({
        "schema_version": 1,
        "proposal_id": f"mean-residual-bias-{residual_digest}",
        "hypothesis": "A constant action-output correction reduces the mean development action residual.",
        "intended_effect": "Shift action-flow outputs toward the development targets by the clipped mean residual.",
        "predicted_tradeoffs": "A global bias may improve common actions and worsen state-dependent behavior.",
        "edits": edits,
    })
