"""Explicit new-study entrypoint over the verified native full-pass fitter."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.preservation_study import RUN_ID,LOCATION_RUN,ANCHOR_WEIGHT,canonical_fit_label
from scripts.rich.train_recovery_location import configure,fitting


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True)
    p.add_argument('--regime',choices=['preserve','expanded'],required=True);p.add_argument('--arm',choices=['recovery','combined'],required=True)
    p.add_argument('--seed',type=int,choices=[0,1,7],required=True);args=p.parse_args();configure()
    label=canonical_fit_label(args.regime,args.arm,args.seed);root=args.storage/'results/rich_supervision/modal'/RUN_ID
    prepared=(args.storage/'results/rich_supervision/modal'/LOCATION_RUN/'recovery_location/prepared' if args.regime=='preserve' else root/'prepared')
    fitting(args.storage,prepared,root/'fits'/label,args.arm,run_id=RUN_ID,fit_seed=args.seed,anchor_weight=ANCHOR_WEIGHT,
        expected_preparation_run_id=LOCATION_RUN if args.regime=='preserve' else RUN_ID,policy_name=f'preserve_expand_{label}_{RUN_ID}')


if __name__=='__main__':main()
