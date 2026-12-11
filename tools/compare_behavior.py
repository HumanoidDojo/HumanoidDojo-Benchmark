"""Compare explicit pre/post migration numerical and scoring evidence.

An evidence directory contains evidence.json and NPZ/JSON files exported by
the two executions. Each pair must declare matching checkpoint, task, suite,
initial state, configuration and input identities. This program compares
evidence; it never manufactures rollouts or loads pickled model weights.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath

IDENTITY_FIELDS = ('suite', 'task', 'checkpoint_sha256', 'input_sha256',
                   'initial_state_sha256', 'config_sha256', 'protocol_sha256')


def strict_json(path):
    def reject(value):
        raise ValueError('Nonfinite JSON number: ' + value)
    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            reject(value)
        return number
    return json.loads(path.read_text(), parse_constant=reject, parse_float=finite_float)


def scoring_result(path):
    value = strict_json(path)
    if not isinstance(value, dict):
        raise ValueError('Scoring evidence must be an object')
    result = value.get('result', value.get('snapshot', value))
    if not isinstance(result, dict) or result.get('status') not in {
            'success', 'failed', 'failure', 'invalid', 'unmeasurable',
            'record_review', 'needs_full_rate', 'SUCCESS', 'FAILURE'}:
        raise ValueError('Scoring evidence requires an explicit recognized status')
    scores = [result[key] for key in ('official_score', 'score', 'progress_score', 'replay_score') if key in result]
    if not scores and type(result.get('success')) is not bool:
        raise ValueError('Scoring evidence requires a score or binary success field')
    for score in scores:
        if score is not None and (type(score) not in (int, float) or not math.isfinite(score)):
            raise ValueError('Scoring evidence contains an invalid score')
    # Main's public snapshot deliberately omits parts of the original runtime
    # evidence. Keep the complete envelope, including both numbering identities,
    # rather than allowing equal public scores to hide different raw evidence.
    if 'runtime_evidence' in value:
        runtime = value['runtime_evidence']
        if not isinstance(runtime, dict) or not isinstance(runtime.get('snapshot'), dict) or not runtime['snapshot']:
            raise ValueError('Main scoring evidence requires a nonempty runtime snapshot')
        return value
    # The gripper CLI adds an envelope around its unchanged original result.
    # Retain every result field, including phase and terminal distinctions.
    return result


def safe_file(root, relative):
    name = PurePosixPath(relative)
    path = root / name
    if name.is_absolute() or '..' in name.parts or not name.parts or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Evidence path escapes its directory: ' + relative)
    if not path.is_file():
        raise ValueError('Evidence file missing: ' + str(path))
    return path


def load(root):
    evidence = strict_json(safe_file(root, 'evidence.json'))
    if evidence.get('schema') != 'humanoiddojo-behavior-evidence-v1':
        raise ValueError('Unsupported evidence schema')
    for name in IDENTITY_FIELDS:
        if not isinstance(evidence.get(name), str) or not evidence[name]:
            raise ValueError('Missing execution identity: ' + name)
        if name.endswith('_sha256') and not re.fullmatch(r'[0-9a-f]{64}', evidence[name]):
            raise ValueError('Execution identity must be a lowercase SHA256 digest: ' + name)
    if not evidence.get('numerical') or not evidence.get('scoring'):
        raise ValueError('Both numerical and scoring evidence are required')
    return evidence


def compare(before, after, atol=1e-6, rtol=1e-5):
    import numpy as np
    if not np.isfinite(atol) or not np.isfinite(rtol) or atol < 0 or rtol < 0:
        raise ValueError('Tolerances must be finite and nonnegative')
    before, after = Path(before).resolve(strict=True), Path(after).resolve(strict=True)
    if before == after or before.is_relative_to(after) or after.is_relative_to(before):
        raise ValueError('Before and after evidence must be separate directories')
    left, right = load(before), load(after)
    mismatches = {key: [left[key], right[key]] for key in IDENTITY_FIELDS if left[key] != right[key]}
    if mismatches:
        raise ValueError('Executions do not have the same identities: ' + ', '.join(mismatches))
    reports = []
    for kind in ('numerical', 'scoring'):
        if set(left[kind]) != set(right[kind]):
            raise ValueError('Evidence artifact names differ: ' + kind)
        for name in sorted(left[kind]):
            lp = safe_file(before, left[kind][name])
            rp = safe_file(after, right[kind][name])
            item = dict(kind=kind, name=name,
                        before_sha256=hashlib.sha256(lp.read_bytes()).hexdigest(),
                        after_sha256=hashlib.sha256(rp.read_bytes()).hexdigest())
            if kind == 'scoring':
                # Export the canonical original scorer result, excluding only
                # host-specific paths/timestamps at evidence creation time.
                item['passed'] = scoring_result(lp) == scoring_result(rp)
            else:
                arrays = []
                with np.load(lp, allow_pickle=False) as a, np.load(rp, allow_pickle=False) as b:
                    if set(a.files) != set(b.files):
                        raise ValueError('Numerical array keys differ: ' + name)
                    if not a.files:
                        raise ValueError('Numerical artifact is empty: ' + name)
                    for key in sorted(a.files):
                        x, y = a[key], b[key]
                        if x.size == 0 or y.size == 0:
                            raise ValueError('Numerical evidence arrays must be nonempty: ' + key)
                        if x.shape != y.shape or x.dtype != y.dtype:
                            arrays.append(dict(array=key, passed=False, reason='shape_or_dtype_mismatch'))
                            continue
                        if x.dtype.kind not in 'biuf':
                            raise ValueError('Only real numerical arrays are accepted: ' + key)
                        finite = bool(np.isfinite(x).all() and np.isfinite(y).all())
                        exact = x.dtype.kind in 'biu'
                        passed = finite and bool(np.array_equal(x, y) if exact else
                                                 np.allclose(x, y, atol=atol, rtol=rtol))
                        delta = np.abs(x.astype(np.float64) - y.astype(np.float64))
                        arrays.append(dict(array=key, passed=passed, shape=list(x.shape),
                                           dtype=str(x.dtype), max_absolute_error=float(delta.max()) if x.size and finite else None))
                item.update(arrays=arrays, passed=all(row['passed'] for row in arrays))
            reports.append(item)
    return dict(schema='humanoiddojo-behavior-comparison-v1',
                identity={key: left[key] for key in IDENTITY_FIELDS},
                passed=all(row['passed'] for row in reports), atol=atol, rtol=rtol,
                artifacts=reports,
                scope='Only the explicitly supplied paired execution evidence; not an all-model or all-task certification.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--atol', type=float, default=1e-6)
    parser.add_argument('--rtol', type=float, default=1e-5)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        result = compare(args.before, args.after, args.atol, args.rtol)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, str(exc) + '\n')
    text = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        with args.output.open('x') as stream:
            stream.write(text)
    print(text, end='')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
