"""Check the current R10 trolley handle, replacing the old folding-basket check."""
import json
from validate_r10_clearance import ROOT, check_handle, runtime_r10


def main():
    with runtime_r10() as env:
        report = check_handle(env)
    output = ROOT / 'artifacts/r10_upright_handle'
    output.mkdir(exist_ok=True)
    (output / 'checks.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
