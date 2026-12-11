"""Prepare isolated before/after Main CPU preflights from verified cached assets."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from core import read, write, sha, verify
from prepare import prepare


def materialize(repo, bundle, output):
    manifest = read(repo/'resources/scene-bundles'/f'{bundle}.json')
    for row in manifest['code_files']:
        source = repo/row['source']
        verify(source, row)
        target = output/row['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--cache-repo', type=Path, required=True)
    parser.add_argument('--sonic-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume-preparation', action='store_true')
    args = parser.parse_args()
    if args.resume_preparation and (args.output/'requests.json').exists():
        raise ValueError('Preparation already completed; do not overwrite its requests')
    args.output.mkdir(parents=True, exist_ok=args.resume_preparation)
    common = args.output/'common'; bundle = common/'bundle'; (bundle/'resources').mkdir(parents=True, exist_ok=args.resume_preparation)
    archive = args.cache_repo/'benchmark/resources/scenes/full40.tar.zst'
    verify(archive, read(args.before/'benchmark/manifests/scene-archive.json'))
    if not (bundle/'resources/full40.tar.zst').exists():
        os.link(archive, bundle/'resources/full40.tar.zst')
    for source, target in [(args.cache_repo/'benchmark/sources/scenes/assets-manifest.json', bundle/'assets-manifest.json'),
                           (args.before/'benchmark/manifests/task-numbering.json', bundle/'task-numbering.json'),
                           (args.before/'benchmark/manifests/scene-files.json', bundle/'resources/scene-files.json'),
                           (args.before/'benchmark/manifests/scene-archive.json', bundle/'scene-archive.json')]:
        shutil.copyfile(source, target)
    numbering = read(bundle/'task-numbering.json')['public_to_runtime']
    reference = args.output/'before/reference'
    reference.mkdir(parents=True, exist_ok=args.resume_preparation)
    prepare(dict(scene_bundle=str(bundle), reference_runtime=str(reference), workspace=str(common/'prepared')), list(numbering))
    assets = read(common/'prepared/assets-manifest.json')
    controller_rows = read(args.before/'portable/xr1_h01/release.json')['controllers']
    for row in controller_rows:
        # Official checkouts may symlink weights to their explicit model store.
        # Verify the resolved source bytes; never relax output-file validation.
        verify((args.sonic_root/'gear_sonic_deploy/policy/release'/row['filename']).resolve(strict=True), row)
    requests = []
    for version, repo in [('before', args.before), ('after', args.after)]:
        root = args.output/version
        reference = root/'reference'
        reference.mkdir(parents=True, exist_ok=True)
        materialize(repo, 'xr1-h01-741-v1', reference)
        shutil.copytree(repo/'portable/xr1_h01/runtime-template', reference, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        original = read(reference/'runtime/xr1-741/deployment/config.json')
        capture = json.loads(json.dumps(original).replace('@WORKSPACE@', str(reference)))
        capture['sonic_root'] = str(args.sonic_root)
        service = reference/'runtime/xr1-741/active/releases/outcome_compact_v2_20261202'
        for index, (public, internal) in enumerate(sorted(numbering.items())):
            run = root/'runs'/public; run.mkdir(parents=True)
            selected = dict(protocol=assets['protocol'], tasks={internal: copy.deepcopy(assets['tasks'][internal])})
            selected['tasks'][internal]['cases'] = []
            write(run/'assets-manifest.json', selected)
            config = dict(capture, assets_manifest=str(run/'assets-manifest.json'), master_seed=73001+index)
            write(run/'capture-config.json', config)
            write(run/'provenance.json', dict(probe='native reset/controller only', version=version))
            request = dict(run_dir=str(run), public_task=public, internal_task=internal, trial=0,
                random_seed=73001+index, service_dir=str(service), capture_config=str(run/'capture-config.json'),
                batch_dir=config['batch_dir'], assets_manifest=str(run/'assets-manifest.json'))
            write(run/'request.json', request)
            requests.append(dict(version=version, public_task=public, request=str(run/'request.json'),
                                 toolkit=str(repo/'portable/evaluation')))
    write(args.output/'requests.json', dict(requests=requests, scene_archive_sha256=sha(archive),
        task_numbering_sha256=sha(bundle/'task-numbering.json'), controllers=controller_rows,
        scope='Main CPU reset/controller, no renderer or policy, not task acceptance'))
    print(json.dumps(dict(requests=len(requests), output=str(args.output))))


if __name__ == '__main__':
    main()
