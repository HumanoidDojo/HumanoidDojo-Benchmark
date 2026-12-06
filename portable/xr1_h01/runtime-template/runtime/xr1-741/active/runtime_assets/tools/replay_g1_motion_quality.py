"""Recompute automatic quality from sealed evidence without stepping physics."""
import argparse
import json
from pathlib import Path

from g1_motion_quality import load_reference_bank, replay_quality_trace
from g1_motion_quality_io import atomic_json, read_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--mode', choices=('teleop', 'autonomous'))
    parser.add_argument('--quality-reference', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    header, _, _, final = read_trace(args.trace)
    # Select from recorded provenance, never reinterpret old I01-I03 traces.
    from g1_motion_quality import load_reference_bank, replay_quality_trace
    if header.get('scoring_backend') == 'factory_scoring_20261123.g1_motion_quality':
        from factory_scoring_20261123.g1_motion_quality import load_reference_bank, replay_quality_trace
    references = (load_reference_bank(args.quality_reference, header['task_id'])
                  if args.quality_reference else None)
    result = replay_quality_trace(args.trace, mode=args.mode, reference=references)
    provenance = result.pop('replay_provenance', {})
    same_mode = args.mode is None or args.mode == header['mode']
    same_reference = args.quality_reference is None
    original = final.get('quality')
    exact = (result == original if same_mode and same_reference
             and provenance.get('same_implementation') is True else None)
    atomic_json(args.output, {'quality': result, 'original_quality': original,
                             'replay_provenance': provenance,
                             'same_configuration_replay_equal': exact,
                             'trace': str(args.trace.resolve())})
    print(json.dumps({'output': str(args.output), 'same_configuration_replay_equal': exact},
                     ensure_ascii=False))
    if exact is False:
        raise SystemExit('Replay differs from the original sealed quality evidence')


if __name__ == '__main__':
    main()
