"""Standard-library configuration and public-task resolution."""
import hashlib
import json
import math
from pathlib import Path

SCHEMA = 'humanoiddojo-eval-model-v1'
CONTROL_HZ = 50
ACTION_DIM = 78
HAND_JOINT_NAMES = [side + '_hand_' + name + '_joint' for side in ('left', 'right')
                    for name in ('thumb_0', 'thumb_1', 'thumb_2', 'index_0', 'index_1', 'middle_0', 'middle_1')]


def model_fingerprint(model, policy_image, adapter_files=None):
    content = dict(model=model, policy_image=policy_image, adapter_files=adapter_files or {})
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verify(path, row):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
        raise ValueError('Missing or changed resource: ' + str(path))


def validate_model(model):
    if model.get('schema') != SCHEMA:
        raise ValueError('Expected model schema ' + SCHEMA)
    for key in ('name', 'factory'):
        if not isinstance(model.get(key), str) or not model[key].strip():
            raise ValueError('Missing model field: ' + key)
    suite = model.get('suite', 'Main')
    if not isinstance(suite, str) or suite.lower() != 'main':
        raise ValueError('This worker implements Main only; Dex/Tac/Real require their native suite adapters')
    for key in ('image', 'policy_python'):
        if key in model and (not isinstance(model[key], str) or not model[key].strip()):
            raise ValueError('Invalid model field: ' + key)
    module, sep, factory = model['factory'].partition(':')
    if not sep or not factory.isidentifier() or not all(x.isidentifier() for x in module.split('.')):
        raise ValueError('factory must be an importable module:function')
    if model.get('action_space') != 'sonic64+hands14':
        raise ValueError('Adapter must return physical sonic64+hands14 actions, not raw joint angles')
    rate, horizon = model.get('action_rate_hz'), model.get('action_horizon')
    if type(rate) is not int or not 1 <= rate <= CONTROL_HZ:
        raise ValueError('action_rate_hz must be an integer in [1, 50]')
    if type(horizon) is not int or horizon < 1 or horizon > 1000:
        raise ValueError('action_horizon must be an integer in [1, 1000]')
    if horizon * CONTROL_HZ // rate < 10:
        raise ValueError('Action chunk must cover at least 10 control ticks (0.2 seconds)')
    names = model.get('state_joint_names')
    if not isinstance(names, list) or len(names) != 43 or not all(isinstance(n, str) for n in names) or len({n.removeprefix('g1_') for n in names}) != 43:
        raise ValueError('state_joint_names must name exactly 43 distinct body/hand joints in model order')
    if model.get('state_dim') not in (43, 46):
        raise ValueError('state_dim must be 43, or 46 with gravity direction appended')
    if not isinstance(model.get('parameters', {}), dict):
        raise ValueError('parameters must be an object')
    if model.get('checkpoint_format') is not None and model['checkpoint_format'] not in ('XR1', 'Psi0', 'GR00T', 'pi05', 'XiaomiXR1', 'FastWAM'):
        raise ValueError('Unknown checkpoint_format; omit it for a custom adapter')
    for name, path in model.get('resources', {}).items():
        if not name.isidentifier() or not isinstance(path, str) or not Path(path).is_absolute() or ',' in path:
            raise ValueError('resources must map identifiers to absolute paths without commas')
    source = model.get('source')
    if source and (Path(source).is_absolute() or '..' in Path(source).parts):
        raise ValueError('source must be relative to the repository')
    for name, value in model.get('environment', {}).items():
        if not name.isidentifier() or not isinstance(value, str):
            raise ValueError('environment must map identifiers to strings')
    return model


def validate_selection(task, trial, mapping):
    if task not in mapping:
        raise ValueError('Unknown public task: ' + task)
    if type(trial) is not int or trial not in range(20):
        raise ValueError('trial must be a frozen initial-state index from 0 to 19')
    return mapping[task]


def validate_deadline(seconds):
    if not math.isfinite(seconds) or not 0 < seconds <= 180:
        raise ValueError('max_seconds must be finite and in (0, 180]')
    ticks = round(seconds * CONTROL_HZ)
    if ticks < 1 or abs(ticks / CONTROL_HZ - seconds) > 1e-8:
        raise ValueError('max_seconds must align to a 50 Hz control tick')
    return ticks


def validate_fastwam_timebase(spec, native_horizon, stride):
    """Keep original stride5 and the actual stride1 native training contract."""
    if type(stride) is not int or stride not in (1, 5) or native_horizon != 32:
        raise ValueError('FastWAM requires 32 native actions with declared training stride 1 or 5')
    if (spec['action_rate_hz'], spec['action_horizon'], spec['state_dim']) != (50, 32*stride, 43):
        raise ValueError('FastWAM action horizon must equal 32 times its saved training stride')
    return stride


def native_training_contract(manifest):
    """Read the actual training clock; never infer it from a historical preset."""
    name, fps, horizon = manifest.get('model'), manifest.get('fps'), manifest.get('action_horizon')
    rates = {'XR1': (50,), 'Psi0': (30,), 'pi05': (50,), 'GR00T': (50,),
             'FastWAM': (50,), 'XiaomiXR1': (30, 50)}
    if name not in rates or type(fps) is not int or fps not in rates[name]:
        raise ValueError('Unsupported saved native training frame rate for '+str(name))
    if type(horizon) is not int or not 1 <= horizon <= 1000:
        raise ValueError('Training manifest must declare its action_horizon')
    fixed = {'XR1': 30, 'Psi0': 30, 'XiaomiXR1': 30, 'GR00T': 40, 'FastWAM': 32}
    if name in fixed and horizon != fixed[name]:
        raise ValueError(str(name)+' evaluator requires the native saved horizon '+str(fixed[name]))
    return fps, horizon


def action_indices(rate, horizon, ticks=10):
    """Zero-order hold on action time, independent of inference wall time."""
    if type(rate) is not int or not 1 <= rate <= CONTROL_HZ or horizon * CONTROL_HZ // rate < ticks:
        raise ValueError('Action chunk does not cover requested control ticks')
    return [i * rate // CONTROL_HZ for i in range(ticks)]


def aggregate(results, requested_count):
    valid = [r for r in results if r.get('status') in ('SUCCESS', 'FAILURE')]
    successes = sum(r['status'] == 'SUCCESS' for r in valid)
    report = dict(requested=requested_count, completed=len(results), valid_attempts=len(valid),
                successes=successes, failures=sum(r['status'] == 'FAILURE' for r in valid),
                invalid_or_review=len(results)-len(valid),
                success_rate_valid=successes/len(valid) if valid else None,
                success_rate_all_requested=successes/requested_count if requested_count else None,
                scope='Selected cases only; not an aggregate benchmark result', results=results)
    protocols = {r.get('scoring_protocol') for r in results}
    if len(protocols) == 1 and None not in protocols and not any(r.get('preflight_only') for r in results):
        scores = [r['stage_score'] for r in valid]
        report.update(scoring_protocol=next(iter(protocols)),
                      sr=100*successes/len(valid) if valid else None,
                      ps=math.fsum(s['official_score'] for s in scores)/len(scores) if scores else None,
                      judged=len(scores))
        # Phase indices have meaning only within the same task.
        if len({r['public_task'] for r in results}) == 1:
            phases = [s['phases'] for s in scores]
            if len({len(row) for row in phases}) > 1:
                raise ValueError('Inconsistent phase counts')
            columns = [[v for v in col if v is not None] for col in zip(*phases)]
            report.update(stage_rates=[100*sum(c)/len(c) if c else None for c in columns],
                          stage_counts=[len(c) for c in columns])
    return report


def grouped_summary(results):
    """Compare like-for-like runs, retaining the latest attempt of each case."""
    groups = {}
    excluded_preflights = 0
    for row in results:
        if row.get('preflight_only') or row.get('status') == 'PREFLIGHT_PASSED':
            excluded_preflights += 1
            continue
        # Older/unidentified runs cannot be attributed to a checkpoint reliably.
        if not row.get('checkpoint_sha256'):
            continue
        key = (row['model'], row['checkpoint_sha256'], row.get('model_configuration_sha256'),
               row.get('max_seconds'), row.get('rules_sha256'), row.get('scoring_protocol'),
               row['public_task'], row.get('initial_state_selection'), row.get('observer_revision'))
        cases = groups.setdefault(key, {})
        case = (row['public_task'], 'fresh', row['random_seed']) if row.get('initial_state_selection') == 'fresh_spatial_randomization' else (row['public_task'], row['trial'])
        if case not in cases or row['run'] > cases[case]['run']:
            cases[case] = row
    reports = []
    for key, cases in sorted(groups.items(), key=lambda item: str(item[0])):
        report = aggregate(list(cases.values()), len(cases))
        report.update(model=key[0], checkpoint_sha256=key[1], model_configuration_sha256=key[2],
                      max_seconds=key[3], rules_sha256=key[4], scoring_protocol=key[5],
                      public_task=key[6], initial_state_selection=key[7], observer_revision=key[8])
        reports.append(report)
    return dict(scope='Local selected cases; fresh random seeds counted separately; saved cases retain latest attempt',
                preflights_excluded=excluded_preflights, groups=reports)
