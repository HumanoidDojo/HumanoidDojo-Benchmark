"""Check preserved algorithm bytes and run before/after CPU regression suites.

This is deliberately not a claim of trained-model, GPU or hardware parity.
Use --baseline with a checkout/extracted archive of the recorded reference.
Logs and reports go outside the source inventory by default (runs/).
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

# One non-executable upstream README had two authentication query parameters.
# This is a fixed document/hash pair, not a user-configurable source exception.
DOC_REDACTION = dict(
    path='benchmark/sources/models/pi05/external/lerobot/README.md',
    before_sha256='04cb0f18066c8d591b81b88a8bc403c76f0493473a2eb5952aa822b37e1de4c5',
    after_sha256='e04aa10652db524b6236e1afb7e4d3dd59793363596f0f4f7aaae7fb6138517d',
    removed_parameters=[dict(name='token', count=1), dict(name='X-Amz-Signature', count=1)],
    non_executable_doc_only=True)
DOC_REDACTION_MANIFEST = dict(
    schema='humanoiddojo-publication-doc-redactions-v1',
    reference_commit='bbe7659c36217ceb8dddc7bd1b8e72df3f73090c',
    redactions=[DOC_REDACTION])


def documented_doc_redaction(root):
    """Accept only the fixed reviewed README edit, never arbitrary exceptions."""
    path = root/'resources/publication-redactions.json'
    if not path.is_file():
        return None
    if json.loads(path.read_text()) != DOC_REDACTION_MANIFEST:
        raise ValueError('Publication redaction manifest differs from the fixed reviewed document/hash pair')
    document = root/DOC_REDACTION['path']
    if document.is_symlink() or sha(document) != DOC_REDACTION['after_sha256']:
        raise ValueError('Reviewed publication document redaction identity differs')
    return dict(DOC_REDACTION)


def source_tree(root):
    excluded = {'.git', 'envs', 'data', 'models', 'runs', 'reports', 'videos', 'downloads'}
    rows = [[str(path.relative_to(root)), sha(path)] for path in sorted(root.rglob('*'))
            if path.is_file() and path.relative_to(root).parts[0] not in excluded
            and '__pycache__' not in path.parts and path.suffix != '.pyc']
    return dict(files=len(rows), sha256=hashlib.sha256(
        json.dumps(rows, separators=(',', ':')).encode()).hexdigest())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_digest(root, prefixes, *, normalize_documentation=False):
    files = set()
    for prefix in prefixes:
        path = root / prefix
        if path.is_file():
            files.add(path)
        elif path.is_dir():
            files.update(p for p in path.rglob('*') if p.is_file() and
                         '__pycache__' not in p.parts and p.suffix != '.pyc')
        else:
            raise ValueError('Preserved source missing: ' + str(path))
    rows = []
    for path in sorted(files):
        relative, digest = str(path.relative_to(root)), sha(path)
        if (normalize_documentation and relative == DOC_REDACTION['path']
                and digest == DOC_REDACTION['after_sha256']):
            digest = DOC_REDACTION['before_sha256']
        rows.append([relative, digest])
    return dict(files=len(rows), sha256=hashlib.sha256(
        json.dumps(rows, separators=(',', ':')).encode()).hexdigest())


def identities(root, reference, *, normalize_documentation=False):
    results = {}
    for name, group in reference['groups'].items():
        actual = group_digest(root, group['paths'])
        normalized = (group_digest(root, group['paths'], normalize_documentation=True)
                      if normalize_documentation else actual)
        results[name] = dict(expected=group['identity'], actual=actual,
                             passed=actual == group['identity'], normalized_actual=normalized,
                             algorithm_source_matched=normalized == group['identity'])
    return results


def run_suite(root, command, output, name):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MUJOCO_GL='disable')
    # Each suite is a fresh process, so old module names cannot contaminate
    # the refactored scorer or adapter imports.
    result = subprocess.run([sys.executable, '-B', *command], cwd=root, env=env,
                            capture_output=True, text=True)
    log = output / (name + '.log')
    log.write_text(result.stdout + result.stderr)
    summary = re.search(r'Ran (\d+) tests? in ', result.stdout + result.stderr)
    skipped = re.findall(r'skipped=(\d+)', result.stdout + result.stderr)
    tests_run = int(summary.group(1)) if summary else None
    requires_tests = name.startswith(('repository-', 'evaluation-'))
    return dict(command=command, returncode=result.returncode,
                passed=result.returncode == 0 and (not requires_tests or bool(tests_run)),
                tests_run=tests_run,
                skipped=int(skipped[-1]) if skipped else 0,
                log=str(log), log_sha256=sha(log))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, help='Unmodified reference checkout or archive directory')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/refactor-verification')
    parser.add_argument('--identity-only', action='store_true')
    args = parser.parse_args()
    output = args.output.absolute()
    if output.exists():
        parser.error('Use a new report output directory')
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / 'runs') and not output.is_relative_to(ROOT / 'reports'):
        parser.error('Keep generated reports under runs/, reports/ or outside the checkout')
    reference = json.loads((ROOT / 'resources/behavior-reference.json').read_text())
    redaction = documented_doc_redaction(ROOT)
    output.mkdir(parents=True)
    report = dict(schema='humanoiddojo-refactor-verification-v1',
                  reference_commit=reference['commit'],
                  timestamp_utc=datetime.now(timezone.utc).isoformat(),
                  python=sys.version, executable=sys.executable,
                  protected_source=identities(ROOT, reference, normalize_documentation=bool(redaction)),
                  documented_doc_redaction=redaction, tests={},
                  limits=['No real-weight model numerical parity is inferred from CPU tests.',
                          'No six-model GPU training acceptance or true-robot acceptance is inferred.',
                          'Preserved bytes do not prove compatibility with different dependencies.'])
    # test_source_reconstruction.py is a command-line acceptance program which
    # requires --source and parses argv at import time in the reference repo.
    # Do not import it as an ordinary discovery module in either checkout.
    cpu_discovery = ("import pathlib,unittest,sys; sys.path.insert(0,str(pathlib.Path('portable/psi0').absolute())); "
                     "loader=unittest.TestLoader(); "
                     "suite=unittest.TestSuite(loader.discover('tests',pattern=p.name) "
                     "for p in sorted(pathlib.Path('tests').glob('test_*.py')) "
                     "if p.name!='test_source_reconstruction.py'); "
                     "result=unittest.TextTestRunner(verbosity=2).run(suite); "
                     "raise SystemExit(not result.wasSuccessful())")
    report['source_reconstruction_cli'] = dict(status='not_run',
        reason='Requires a separately verified source snapshot and explicit --source; not an importable CPU discovery test.')
    suites = {'repository': ['-c', cpu_discovery],
              'evaluation': ['-m', 'unittest', 'discover', '-s', 'portable/evaluation/tests', '-v'],
              'dataset': ['tools/test_dataset.py']}
    if args.baseline:
        baseline = args.baseline.resolve(strict=True)
        if baseline == ROOT or baseline.is_relative_to(ROOT) or ROOT.is_relative_to(baseline):
            parser.error('Baseline and modified checkout must be separate directories')
        if source_tree(baseline) != reference['baseline_source_tree']:
            raise ValueError('Baseline source tree differs from the complete unmodified reference inventory')
        report['baseline_source'] = identities(baseline, reference)
        if not all(row['passed'] for row in report['baseline_source'].values()):
            raise ValueError('Baseline directory does not match the recorded algorithm source')
    if not args.identity_only:
        for name, command in suites.items():
            if args.baseline:
                report['tests'][name + '_before'] = run_suite(baseline, command, output, name + '-before')
            report['tests'][name + '_after'] = run_suite(ROOT, command, output, name + '-after')
    report['protected_source_unchanged'] = all(row['passed'] for row in report['protected_source'].values())
    report['algorithm_source_matched'] = all(row['algorithm_source_matched'] for row in report['protected_source'].values())
    report['source_identity_scope'] = ('source with documented doc redaction'
                                      if redaction else 'unchanged protected source bytes')
    report['cpu_checks_passed'] = bool(report['tests']) and all(row['passed'] for row in report['tests'].values())
    report['full_behavior_equivalence_confirmed'] = False
    report['status'] = ('source_identity_passed_with_documented_doc_redaction'
                        if args.identity_only and redaction and report['algorithm_source_matched'] else
                        'cpu_and_source_checks_passed_with_documented_doc_redaction'
                        if redaction and report['algorithm_source_matched'] and report['cpu_checks_passed'] else
                        'source_identity_passed' if args.identity_only and report['protected_source_unchanged'] else
                        'cpu_and_source_checks_passed' if report['protected_source_unchanged'] and report['cpu_checks_passed'] else
                        'checks_incomplete_or_failed')
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(status=report['status'], report=str(output / 'report.json'),
                         protected_source_unchanged=report['protected_source_unchanged'],
                         algorithm_source_matched=report['algorithm_source_matched'],
                         source_identity_scope=report['source_identity_scope'],
                         cpu_checks_passed=report['cpu_checks_passed'],
                         full_behavior_equivalence_confirmed=False), indent=2))
    return 0 if report['algorithm_source_matched'] and (args.identity_only or report['cpu_checks_passed']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
