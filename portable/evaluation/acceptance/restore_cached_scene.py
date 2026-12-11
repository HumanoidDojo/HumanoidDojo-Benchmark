"""Restore pinned scene files from an already owned, pinned legacy archive.

This acceptance helper does not claim that a legacy cache is the newer HF
asset-only archive. Every restored asset is checked against the current Git
inventory; current algorithms always come from Git. Source caches stay intact.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools'))
from assemble_scene_bundle import check, digest, regenerate_manifests, safe


def restore(bundle, archive, output, supplement=None, allow_partial=False):
    spec = json.loads((ROOT / 'resources/scene-bundles' / (bundle + '.json')).read_text())
    archive = archive.resolve(strict=True)
    output = output.absolute()
    if output.resolve().is_relative_to(ROOT) or archive.is_relative_to(output.resolve()):
        raise ValueError('Use a cache workspace outside the checkout and source archive')
    legacy = spec['legacy_archive']
    if archive.stat().st_size != legacy['bytes'] or digest(archive) != legacy['sha256']:
        raise ValueError('Legacy source archive differs from its frozen pin')
    output.mkdir(parents=True, exist_ok=True)
    assets = {r['path']: r for r in spec['asset_files']}
    codes = {r['path']: r for r in spec['code_files']}
    for name, row in codes.items():
        source = check(ROOT, row, 'source')
        target = safe(output, name)
        if target.exists():
            check(output, row)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    external = json.loads((ROOT / 'resources/controller-acquisition.json').read_text())['bundles'].get(bundle, [])
    controllers = {('bundle/' + r['path']): r for r in external}
    expected = dict(assets)
    for name, row in controllers.items():
        expected[name] = dict(row, path=name)
    present = set()
    for name, row in expected.items():
        if safe(output, name).exists():
            check(output, row)
            present.add(name)

    origins = []
    rejected = []
    def extract(source, frozen_archive):
        restored = []
        with tarfile.open(source, 'r|gz') as tar:
            for member in tar:
                name = member.name
                if name not in expected or name in present:
                    continue
                row = expected[name]
                if not member.isfile() or member.size != row['bytes']:
                    rejected.append(dict(source=str(source), path=name, reason='candidate type/size differs from current pin'))
                    continue
                target = safe(output, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                h = hashlib.sha256()
                try:
                    with tar.extractfile(member) as src, target.open('xb') as dst:
                        while block := src.read(8 << 20):
                            dst.write(block)
                            h.update(block)
                    if h.hexdigest() != row['sha256']:
                        target.unlink()
                        rejected.append(dict(source=str(source), path=name, reason='candidate SHA differs from current pin'))
                        continue
                except BaseException:
                    target.unlink(missing_ok=True)
                    raise
                restored.append(name)
                present.add(name)
                if present == expected.keys():
                    break
        origins.append(dict(path=str(source), frozen_archive_sha256=frozen_archive,
                            restored_files=restored, every_restored_file_pin_verified=True))

    extract(archive, legacy['sha256'])
    if present != expected.keys() and supplement:
        # For example the asset-only pack's tiny wrapper README. A supplement
        # is never accepted wholesale: each selected member needs its Git pin.
        extract(supplement.resolve(strict=True), None)
    missing = sorted(expected.keys() - present)
    for name in present:
        check(output, expected[name])
    for row in codes.values():
        check(output, row)
    if not missing:
        regenerate_manifests(output)
    receipt = dict(schema='humanoiddojo-verified-cache-scene-restore-v1', bundle=bundle,
                   legacy_archive_sha256=legacy['sha256'],
                   status='partial' if missing else 'complete', missing_pinned_files=missing,
                   rejected_candidates=rejected, current_asset_archive_used=False,
                   current_asset_file_pins_verified=len(present & assets.keys()),
                   git_code_file_pins_verified=len(codes), external_controller_pins_verified=len(present & controllers.keys()),
                   sources=origins, algorithms_changed=False, assets_changed=False)
    (output / 'CACHE_RESTORE.json').write_text(json.dumps(receipt, indent=2) + '\n')
    if missing and not allow_partial:
        raise ValueError('Pinned files unavailable in caches: ' + ', '.join(missing[:12]))
    return receipt


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', default='full40-render-control')
    p.add_argument('--legacy-archive', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--supplement', type=Path)
    p.add_argument('--allow-partial', action='store_true', help='Restore available exact files and report remaining pins; never claim a complete bundle')
    args = p.parse_args()
    print(json.dumps(restore(args.bundle, args.legacy_archive, args.output, args.supplement, args.allow_partial), indent=2))
