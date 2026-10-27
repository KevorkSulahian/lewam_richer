"""Score a previously reconstructed corrected-label artifact without rewriting it."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import file_sha256
from scripts.rich.corrected_label_evidence import EVIDENCE_ROOT, load_inputs, score


def main(output):
    evidence = EVIDENCE_ROOT/output.name
    contract = json.loads((output/'contract.json').read_text())
    for path, expected in contract['inputs'].items():
        assert file_sha256(path) == expected
    assert file_sha256(evidence/'contract.json') == file_sha256(output/'contract.json')
    data, _, split, _, _ = load_inputs()
    source_contract = json.loads((ROOT.parent/'artifacts/research_v2/information_cache_contract_v1.json').read_text())
    score(output, evidence, data, split, source_contract)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
