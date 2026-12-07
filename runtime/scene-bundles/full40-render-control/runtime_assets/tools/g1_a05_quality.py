"""Deterministic, configuration-versioned quality scores, independent of MuJoCo."""
import math


def low_is_good(value, band):
    if value is None or not math.isfinite(float(value)):
        return None
    good, bad = band
    if not bad > good:
        raise ValueError('Quality bands must have bad > good')
    return 100.0 * max(0.0, min(1.0, (bad - float(value)) / (bad - good)))


def weighted(values, weights):
    if any(values.get(key) is None for key in weights):
        return None
    return sum(values[key] * weight for key, weight in weights.items())


def sample_quality(measurement, stage, config):
    bands = config['quality_bands']
    def score(key):
        return low_is_good(measurement.get(key), bands[key])
    op = {key: score(key) for key in config['operation_weights'][stage] if key in bands}
    op['contact_continuity'] = 100.0 if measurement.get('hand_contact') else 0.0
    op['release_cleanliness'] = 0.0 if measurement.get('recontact', False) else 100.0
    # No-motion search time is not a good grasp: score grasp stability only
    # while a hand is physically holding the unsupported object.
    if stage in ('grasp_lift', 'carry') and not measurement.get('holding_window'):
        op = {key: None for key in config['operation_weights'][stage]}
    robot = {
        'balance': weighted({'tilt': score('tilt_rad'), 'sway': score('body_sway_rad_s')},
                            {'tilt': .7, 'sway': .3}),
        'feet': weighted({'slip': score('foot_slip_m_s'), 'support': score('unsupported_s')},
                         {'slip': .7, 'support': .3}),
        'joints': weighted({'limit': score('joint_limit_pressure'), 'smooth': score('joint_acceleration')},
                           {'limit': .7, 'smooth': .3}),
        'workspace': weighted({'reach': score('arm_extension_m'),
                               'collision': score('robot_furniture_penetration_m')},
                              {'reach': .5, 'collision': .5}),
    }
    return op, robot


class QualityAccumulator:
    """Time-weighted score/measurement summaries over the entire phase window."""
    def __init__(self, stage, config):
        self.stage, self.config = stage, config
        self.stats = {}

    def add(self, measurement, dt):
        if dt <= 0:
            return
        op, robot = sample_quality(measurement, self.stage, self.config)
        values = {**{'operation.' + k: v for k, v in op.items()},
                  **{'robot.' + k: v for k, v in robot.items()},
                  **{'raw.' + k: v for k, v in measurement.items()
                     if isinstance(v, (int, float)) and not isinstance(v, bool)}}
        for key, value in values.items():
            if value is None or not math.isfinite(float(value)):
                continue
            stat = self.stats.get(key)
            if stat is None:
                stat = self.stats[key] = {'weighted_sum': 0., 'duration_s': 0.,
                                         'min': float(value), 'max': float(value)}
            stat['weighted_sum'] += float(value) * dt
            stat['duration_s'] += dt
            stat['min'] = min(stat['min'], float(value))
            stat['max'] = max(stat['max'], float(value))

    def result(self, *, include_details=True):
        def mean(key):
            value = self.stats.get(key)
            return value['weighted_sum']/value['duration_s'] if value is not None else None
        def group(prefix, weights):
            return weighted({key: mean(prefix+key) for key in weights}, weights)
        operation = group('operation.', self.config['operation_weights'][self.stage])
        robot = group('robot.', self.config['robot_weights'])
        result = {'operation_quality': operation, 'robot_quality': robot,
                  'quality_valid': operation is not None and robot is not None}
        if include_details:
            result['metric_details'] = {key: {**value, 'mean': mean(key)}
                                        for key,value in self.stats.items()}
        return result


def stage_points(passed, operation, robot, index, config):
    if not passed:
        return 0.0
    if operation is None or robot is None:
        return None
    weights = config['dimension_weights']
    return 100 * config['stage_weights'][index] * (
        weights['completion'] + weights['operation_quality'] * operation / 100
        + weights['robot_quality'] * robot / 100)
