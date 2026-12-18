"""Isolated native scorer worker; physical and stage rules remain unchanged."""
import argparse
import json
from pathlib import Path
import platform
import sys

PACKAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE / 'python'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True, type=Path)
    args = parser.parse_args()
    if not sys.flags.isolated:
        raise ValueError('Scoring worker requires Python -I isolation')
    request = json.loads(args.request.read_text())
    output = Path(request['output'])
    try:
        from sources import availability
        source_status = availability(request['suite'], request.get('variant'))
        if not source_status['available']:
            raise ValueError(source_status['reason'])
        import scoring
        if request['suite'] in ('main', 'full40') or (request['suite']=='tac' and request.get('variant')=='gripper'):
            seen, protocols = set(), set()
            target = output / 'scores.jsonl'
            partial = target.with_suffix('.jsonl.partial')
            try:
                with (Path(request['input']) / 'observations.jsonl').open() as stream, partial.open('x') as destination:
                    for line in stream:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        if row['episode_id'] in seen:
                            raise ValueError('Duplicate episode ID: ' + str(row['episode_id']))
                        seen.add(row['episode_id'])
                        result = (scoring.score_gripper(row) if request['suite']=='tac'
                                  else scoring.score_full40(row))
                        protocols.add(result.get('protocol', source_status['protocol']))
                        destination.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
                if not seen:
                    raise ValueError('Empty observer evidence input')
                partial.replace(target)
            except BaseException:
                partial.unlink(missing_ok=True)
                raise
            result = dict(status='completed', episodes=len(seen),
                          protocol=next(iter(protocols)) if len(protocols) == 1 else 'mixed',
                          protocols=sorted(protocols))
        else:
            result = scoring.score_archive(request['input'], request['task'], request['trial'],
                                           request['checkpoint'], output)
            result.update(requested_suite=request['suite'], variant='fivefinger')
            (output / 'score.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        result.update(python=platform.python_version(), backend='conda', docker_used=False,
                      sources=source_status, formal_policy_rollout=False,
                      scope='Existing physical observer evidence only; no policy or hardware execution certified')
        (output / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    except BaseException as error:
        (output / 'verification.json').write_text(json.dumps(dict(status='error', error=str(error)), ensure_ascii=False) + '\n')
        raise


if __name__ == '__main__':
    main()
