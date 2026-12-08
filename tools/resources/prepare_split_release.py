#!/usr/bin/env python3
"""Prepare HF release metadata after all four split bundles have been verified.

This only writes a staging directory; publication is a separate operation.
"""
import argparse,json
from pathlib import Path
from audit_hf_archives import write_json


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--output',type=Path,required=True);p.add_argument('--previous-readme',type=Path,required=True);p.add_argument('--code-commit',required=True);a=p.parse_args()
 specs=[json.loads(path.read_text()) for path in sorted((a.repo/'resources/scene-bundles').glob('*.json'))]
 assert len(specs)==4,'Build all four bundles before publishing'
 output=a.output;release=output/'scenes/v1.0';release.mkdir(parents=True,exist_ok=True)
 rows=[];table=[];sums=[]
 descriptions={'full40-render-control':'40-task OpenUSD and MuJoCo assets for Apartment, Office, Factory and Retail','fivefinger-cpu':'S01–S04 Wuji-hand MuJoCo models, geometry and 80 initial states','fivefinger-render-control':'Store_Right80 OpenUSD, materials, textures and visual robot assets','xr1-h01-741-v1':'H01/01 reproduction scene, tokenizer assets and recorded reference data'}
 for spec in specs:
  ident=spec['id'];artifact=spec['asset_archive'];filename=artifact['filename'];hub_path='scenes/v1.0/'+filename
  row=dict(id=ident,path=hub_path,bytes=artifact['bytes'],sha256=artifact['sha256'],asset_files=len(spec['asset_files']),code_inventory='resources/scene-bundles/'+ident+'.json')
  rows.append(row);sums.append(artifact['sha256']+'  '+filename)
  table.append(f"| [{filename}]({hub_path}) | {descriptions[ident]} | {artifact['bytes']/1024**2:,.1f} MiB | `{artifact['sha256'][:16]}…` |")
  write_json(release/'manifests'/f'{ident}-assets.json',dict(schema='humanoiddojo-hf-asset-inventory-v1',bundle_id=ident,archive=row,files=spec['asset_files']))
 index=dict(schema='humanoiddojo-asset-release-v1',version='1.1',code_repository='https://github.com/HumanoidDojo/HumanoidDojo-Benchmark',code_revision=a.code_commit,assets_only=True,resources=rows)
 write_json(release/'scene-bundles.json',index);(release/'SHA256SUMS').write_text('\n'.join(sums)+'\n')
 old=a.previous_readme.read_text();prefix=old.split('## Scene Bundles')[0];suffix=old[old.index('## External Dependencies'):]
 prefix=prefix.replace('simulation, rendering, and control scene bundles','simulation and rendering scene assets').replace('**weight-free scene archives**','**asset-only, weight-free scene archives**')
 section='''## Scene Assets (`scenes/v1.0/`)

Algorithms, control, tactile generation, scoring, rendering scripts and runtime
configuration are maintained in GitHub. HF archives contain resource files and
attribution only. Install by combining these assets with the verified Git source.

| Archive | Resource contents | Size | SHA256 prefix |
| --- | --- | ---: | --- |
'''+ '\n'.join(table)+f'''

Code version: [`{a.code_commit[:12]}`](https://github.com/HumanoidDojo/HumanoidDojo-Benchmark/tree/{a.code_commit}).
Complete identities are recorded in [scene-bundles.json](scenes/v1.0/scene-bundles.json)
and [SHA256SUMS](scenes/v1.0/SHA256SUMS). All geometry, initial states and algorithm
bytes are preserved by this separation; training datasets are unchanged.

## Download and assemble

```sh
hf download HumanoidLab/HumanoidDojo-Scenes --repo-type dataset \\
  --include "scenes/v1.0/*" --local-dir /absolute/downloads/dojo-scenes
```

From the pinned GitHub checkout:

```sh
python tools/assemble_scene_bundle.py --bundle fivefinger-cpu \\
  --archive /absolute/downloads/dojo-scenes/scenes/v1.0/fivefinger-cpu-assets.tar.gz \\
  --output /absolute/workspaces/fivefinger-cpu
```

Extracting an asset archive alone does not install runtime code. Follow
[Scene Asset Installation](https://github.com/HumanoidDojo/HumanoidDojo-Benchmark/blob/{a.code_commit}/docs/SCENE-ASSET-INSTALLATION.md)
for Full40 and five-finger bundles. The H01 reproduction's Git-managed installer
also assembles its split assets and code.

## Repository layout

- `scenes/v1.0/`: four asset-only archives, asset inventories and checksums.
- `LICENSES/` and `THIRD_PARTY_NOTICES.md`: retained asset and upstream notices.
- [HumanoidDojo-Benchmark](https://github.com/HumanoidDojo/HumanoidDojo-Benchmark):
  algorithms, runtime configuration, installers and tests.
- [HumanoidDojo dataset](https://huggingface.co/datasets/HumanoidLab/HumanoidDojo):
  demonstration data, videos, TacMaps and dataset metadata.

The previous mixed archives are retained in immutable HF history. Their fixed
references are recorded in GitHub's `resources/legacy/`; removing their paths
from the current tree does not delete those historical revisions.

'''
 suffix=suffix.replace('[`scenes/v1.0/manifests/controller-acquisition.json`](scenes/v1.0/manifests/controller-acquisition.json)',f'[GitHub controller acquisition](https://github.com/HumanoidDojo/HumanoidDojo-Benchmark/blob/{a.code_commit}/resources/controller-acquisition.json)')
 suffix=suffix.replace('inside the `full40` bundle','in the assembled Full40 runtime').replace('removed from `scenes/v1.0/`; install online using the bundled','excluded; install using the Git-managed')
 (output/'README.md').write_text(prefix+section+suffix)
 (release/'README.md').write_text('# Asset-only scene release v1.1\n\nCode is maintained in GitHub at commit `'+a.code_commit+'`.\n\nUse `tools/assemble_scene_bundle.py` from that checkout to combine assets with code.\nSee the repository-root README for the complete resource table and commands.\n')
 print(json.dumps(index,indent=2))


if __name__=='__main__':main()
