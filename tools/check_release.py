"""Read-only resource binding and publication-gate check. Never uploads or changes permissions."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def inside(root, relative):
    path = root / relative
    if Path(relative).is_absolute() or '..' in Path(relative).parts or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Unsafe resource manifest path')
    return path


def valid_public_url(value):
    if not isinstance(value, str):
        return False
    p = urlsplit(value)
    return p.scheme == 'https' and bool(p.hostname) and p.username is None and p.password is None and not p.fragment


def inspect(root):
    errors, gates, verified = [], [], []
    catalog = json.loads((root / 'resources/catalog.json').read_text())
    for row in catalog['resources']:
        ident = row['id']
        base = root if row['manifest_location'] == 'candidate_root' else root / 'resources'
        try:
            target = inside(base, row['manifest'])
            if digest(target) != row['manifest_sha256']:
                errors.append({'id': ident, 'error': 'manifest_sha256_mismatch'})
            else:
                verified.append(ident)
            if 'delivery_manifest' in row:
                target = inside(root / 'resources', row['delivery_manifest'])
                if digest(target) != row['delivery_manifest_sha256']:
                    errors.append({'id': ident, 'error': 'delivery_manifest_sha256_mismatch'})
        except (OSError, ValueError, KeyError) as exc:
            errors.append({'id': ident, 'error': type(exc).__name__})
        if row.get('delivery_role') == 'external_dependency_reference_only':
            if row.get('distribute_weight_payloads') is not False:
                errors.append({'id': ident, 'error': 'weight_distribution_policy_not_explicit'})
        elif ident == 'dataset-v4':
            if not row.get('anonymous_access_verified', False):
                gates.append({'id': ident, 'gate': 'anonymous_fixed_revision_download_not_verified'})
        elif 'archive_filename' in row and not valid_public_url(row.get('download_url')):
            gates.append({'id': ident, 'gate': 'public_archive_url_missing'})
        elif ident == 'isaac-install-materials' and not row.get('external_acquisition_verified', False):
            gates.append({'id': ident, 'gate': 'external_vendor_acquisition_and_terms_require_review'})
    for field in ['publication_scope', 'weight_exclusions']:
        try:
            if digest(inside(root / 'resources', catalog[field])) != catalog[field + '_sha256']:
                errors.append({'id': field, 'error': 'manifest_sha256_mismatch'})
        except (OSError, ValueError, KeyError) as exc:
            errors.append({'id': field, 'error': type(exc).__name__})
    rights = json.loads((root / 'resources/redistribution-status.json').read_text())
    for row in rights['items']:
        if row['status'] == 'download_and_training_confirmed_by_owner':
            gates.append({'id': row['id'], 'gate': 'data_license_scope_beyond_download_training_unrecorded'})
        elif row['status'] != 'confirmed' or not row.get('basis'):
            gates.append({'id': row['id'], 'gate': 'distribution_basis_unconfirmed'})
    # Separate checks prevent a correct local hash from being presented as public readiness.
    access = json.loads((root / 'resources/public-access.json').read_text())
    if access.get('status') != 'passed' or not access.get('evidence'):
        gates.append({'id': 'public-access', 'gate': 'code_lfs_and_resource_anonymous_acceptance_missing'})
    return {'technical_status': 'failed' if errors else 'passed',
            'release_ready': not errors and not gates, 'errors': errors, 'open_gates': gates,
            'resource_manifests_verified': verified,
            'scope': 'resource bindings and explicit gates; no GPU, network, license or end-to-end certification',
            'published_by_this_tool': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--technical-only', action='store_true', help='Exit successfully for consistent metadata while still reporting all publication gates')
    a = p.parse_args()
    try:
        result = inspect(Path(__file__).resolve().parents[1])
    except (OSError, ValueError, KeyError) as exc:
        print(json.dumps({'technical_status': 'failed', 'error': type(exc).__name__, 'release_ready': False}))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result['errors']:
        return 1
    return 0 if a.technical_only or result['release_ready'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
