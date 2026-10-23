"""Fail-closed submission claims for a restartable controller; no ML retries."""
def claim_submission(ledger, key, spawn, now, timeout):
    """Reattach by durable call ID; an ambiguous submission must never repeat.

    The small interval between spawn and recording the call ID cannot be made
    transactional across Modal services. If interrupted there, stop for audit.
    """
    inserted = ledger.put(key, {'state': 'claimed', 'created_at': now()}, skip_if_exists=True)
    if not inserted:
        record = ledger.get(key)
        if record.get('state') != 'submitted' or not record.get('call_id'):
            raise RuntimeError('Ambiguous prior submission; do not resubmit ' + key)
        return record
    call = spawn()
    record = {'state': 'submitted', 'call_id': call.object_id, 'created_at': now(), 'deadline': now()+timeout}
    ledger.put(key, record)
    return record
