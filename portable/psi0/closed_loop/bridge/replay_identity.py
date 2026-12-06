"""Identity checks shared by dense replay and dependency-free contract tests."""


def validate(manifest, task_spec, case, checkpoint, allow_legacy=False):
    identity = manifest.get('identity', {})
    if identity.get('project') != 'HumanoidDojo' or identity.get('task') != 'H01':
        raise ValueError('Capture project/task identity differs')
    if type(identity.get('trial')) is not int or identity['trial'] != 0:
        raise ValueError('Capture trial differs')
    if manifest.get('task_spec', {}).get('model_sha256') != task_spec['model_sha256']:
        raise ValueError('Capture source scene identity differs')
    if manifest.get('case', {}).get('sha256') != case['sha256']:
        raise ValueError('Capture initial-state identity differs')
    if identity.get('checkpoint_kind') != checkpoint['checkpoint_kind']:
        raise ValueError('Capture checkpoint kind differs')
    missing = []
    for name in ['checkpoint_sha256', 'checkpoint_binding_sha256']:
        if name not in identity:
            missing.append(name)
        elif identity[name] != checkpoint[name]:
            raise ValueError('Capture checkpoint identity differs: ' + name)
    if missing and not allow_legacy:
        raise ValueError('Legacy capture lacks intrinsic policy binding; explicit diagnostic opt-in required')
    return {'scene_and_initial_identity_verified': True,
            'intrinsic_policy_identity_verified': not missing,
            'legacy_missing_fields': missing,
            'formal_denominator': 0}
