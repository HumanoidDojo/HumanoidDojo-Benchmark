"""Generate and compile workers using the selected model's Python version."""
import argparse
import json
from pathlib import Path

from run import materialize_workers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    bindings = json.loads((args.output / 'prepared-bindings.json').read_text())
    workers = materialize_workers(args.output, bindings)
    for path in workers.glob('*.py'):
        compile(path.read_text(), str(path), 'exec')


if __name__ == '__main__':
    main()
