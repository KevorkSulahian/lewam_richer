"""systemd ExecStopPost receipt; records only nonsecret service-exit fields."""
import argparse
import datetime
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--unit', required=True)
    args = parser.parse_args()
    value = dict(unit=args.unit, observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        service_result=os.environ.get('SERVICE_RESULT'), exit_code=os.environ.get('EXIT_CODE'),
        exit_status=os.environ.get('EXIT_STATUS'), invocation_id=os.environ.get('INVOCATION_ID'))
    with args.output.open('x') as handle:
        json.dump(value, handle, indent=2); handle.write('\n'); handle.flush(); os.fsync(handle.fileno())


if __name__ == '__main__':
    main()
