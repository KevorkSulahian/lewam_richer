"""Build an explicit direction/dose/random grid; no model inference or selection."""
from __future__ import annotations

from pathlib import Path

from .wsp_directions import directional_edit,random_direction,match_delta_norm
from .wsp_io import atomic_json


def build_grid(store,output,*,parameter,direction,strengths,space="output",selected=None,seed=20261109):
    if store.edited():
        raise ValueError("dose controls must all start from the same unedited source")
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    base=store.load_original(parameter)
    size=base.shape[0] if space=="output" else base.shape[1]
    random=random_direction(size,seed)
    rows=[]
    for index,strength in enumerate(strengths):
        targeted=directional_edit(base,direction,strength,space=space,selected=selected)
        random_edit=directional_edit(base,random,strength,space=space,selected=selected)
        matched=match_delta_norm(base,targeted,random_edit)
        for label,value in (("targeted",targeted),("random_norm_matched",matched)):
            candidate=output/f"dose_{index:02d}_{label}"
            row=dict(candidate=candidate.name,strength=strength,kind=label,parameter=parameter,
                     space=space,selected=selected,random_seed=seed)
            try:
                store.save_edit(parameter,value)
                row.update(status="prepared",patch=store.export(candidate))
            except ValueError as exc:
                # A failed budget is retained; do not reduce strength or retry silently.
                row.update(status="rejected",error=str(exc))
            finally:
                store.drop_edit(parameter)
            rows.append(row)
    atomic_json(output/"grid.json",dict(candidates=rows,inference_calls=0,selection_performed=False,
        note="Support/count, source-dtype norm and maximum delta are recorded separately; norm matching alone is not full budget matching."))
    return rows
