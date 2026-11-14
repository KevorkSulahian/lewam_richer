import json
import sys
from pathlib import Path

CORE = Path(__file__).resolve().parents[1] / 'paper2_core_20261113'
sys.path.insert(0, str(CORE))


def test_replication_budget_and_recipe():
    import run_pilot
    auth = json.loads((CORE / 'REPLICATION_AUTHORIZATION.json').read_text())
    pilot = json.loads((CORE / 'PILOT_AUTHORIZATION.json').read_text())
    cap = run_pilot.available_usd(auth)
    assert abs(cap - (50 - 1.0278375 - 19.5137875)) < 1e-6          # only the remainder of the $50 cap
    assert auth['unstarted_session_floor_usd'] * len(auth['order']) <= cap
    assert auth['setup_sha256'] == pilot['setup_sha256']            # byte-identical recipe
    for k in ('max_api_calls_per_session', 'max_output_tokens', 'initial_prompt_byte_cap', 'feedback_byte_cap'):
        assert auth[k] == pilot[k]
    assert auth['order'] == ['rich_E_r2', 'rich_F_r2', 'rich_E_r3', 'rich_F_r3']
    assert {auth['sessions'][n] for n in auth['order']} == {'rich_E', 'rich_F'}
    decl = run_pilot.ledger_declaration(auth, auth['order'])
    assert decl['aggregate_cap_usd'] == round(cap, 6) and decl['unstarted_floor_usd'] == 7.0
