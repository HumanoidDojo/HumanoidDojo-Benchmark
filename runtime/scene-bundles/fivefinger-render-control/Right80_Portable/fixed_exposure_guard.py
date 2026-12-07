"""Keep preview lighting fixed for the lifetime of this USD stage."""
import builtins

_KEY = '_new_store_fixed_exposure_guard'


def install(camera_paths, assert_profile):
    import carb
    import omni.kit.app
    import omni.usd

    previous = getattr(builtins, _KEY, None)
    if previous:
        previous['subscription'].unsubscribe()
    stage = omni.usd.get_context().get_stage()
    settings = carb.settings.get_settings()
    guard = {'stage': stage, 'updates': 0, 'corrections': 0}
    locked = {'/rtx/post/histogram/enabled': False,
              '/rtx/useViewLightingMode': False}

    def enforce(_event=None):
        if omni.usd.get_context().get_stage() != stage:
            guard['subscription'].unsubscribe()
            if getattr(builtins, _KEY, None) is guard:
                delattr(builtins, _KEY)
            return
        for key, value in locked.items():
            if settings.get(key) != value:
                settings.set(key, value)
                guard['corrections'] += 1
        assert_profile(camera_paths)
        guard['updates'] += 1

    enforce()
    guard['subscription'] = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
        enforce, name='new_store fixed exposure / stage lighting')
    setattr(builtins, _KEY, guard)
    return guard
