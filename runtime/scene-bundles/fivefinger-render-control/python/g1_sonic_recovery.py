"""Recover the collection session without applying stale SONIC motor commands."""
from g1_physics_archive import PhysicsWriterBackpressure


class BodyCommandTimeout(RuntimeError):
    def __init__(self, age_s):
        self.age_s = float(age_s)
        super().__init__(f'SONIC body command timed out ({self.age_s:.3f}s > 0.250s)')


def exchange_and_apply(session):
    try:
        command = session.adapter.exchange()
    except (TimeoutError, ConnectionError) as exc:
        raise BodyCommandTimeout(float('inf')) from exc
    except RuntimeError as exc:
        if str(exc).startswith('SONIC exited; see '):
            raise BodyCommandTimeout(float('inf')) from exc
        raise
    session.adapter.apply_command(command)


def preserve_interrupted(session, reason):
    if not getattr(session.recorder, 'active', False):
        return
    result = session.recorder.interrupt(reason)
    session.event('interrupted_clip_saving', result=result, reason=reason)


def recover(session, error):
    """Run loop catches this only after startup; restart waits for an explicit S."""
    preserve_interrupted(session, str(error))
    age = getattr(error, 'age_s', None)
    if age == float('inf'):
        age = None
    session.event('control_recovery_requested', reason=str(error), command_age_s=age,
                  recovery='save interrupted clip for review; restart SONIC and simulation; wait for S / ABXY')
    session.capture_at = None
    if getattr(session, 'sweep', None) is not None:
        session.sweep.finish('control_interruption')
        session.sweep.finalize()
        session.sweep = None
    print('Control or recording connection interrupted: saved data is retained and the current segment is saved as interrupted. Reinitializing; please wait, then press S / ABXY to start.', flush=True)
