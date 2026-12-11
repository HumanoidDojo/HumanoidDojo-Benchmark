"""Inspect all four suites and resolve existing, pinned dataset views."""
import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('dojo_suite_tasks', ROOT / 'benchmark/tasks/registry.py')
registry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(registry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=registry.SUITES)
    parser.add_argument('--task')
    parser.add_argument('--dataset-root', type=Path)
    parser.add_argument('--fps', type=int, choices=[30, 50])
    args = parser.parse_args()
    if args.task and not args.suite:
        parser.error('--task requires --suite; task IDs are namespaced by suite')
    if args.dataset_root and not (args.suite and args.task and args.fps):
        parser.error('--dataset-root requires --suite, --task and --fps')
    result = registry.catalog()
    if args.task:
        result = registry.resolve(args.suite, args.task)
    elif args.suite:
        result['tasks'] = [row for row in result['tasks'] if row['suite'] == args.suite]
    if args.dataset_root:
        result['local_data_path'] = str(registry.data_path(args.dataset_root, args.suite, args.task, args.fps))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
