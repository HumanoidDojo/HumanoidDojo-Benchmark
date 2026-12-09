# HumanoidDojo Dataset (v1.0): Pinned Download & Checksum Verification

- `files.json` seals all **10,618 files (`20,251,307,179` bytes)** of the HumanoidDojo demonstration dataset.
- `manifest.json` binds the official Hugging Face dataset repository ([`HumanoidLab/HumanoidDojo`](https://huggingface.co/datasets/HumanoidLab/HumanoidDojo)), pinned revision `40ac5eceae431d9e6c55fd044b380a146c682b39`, full manifest digest, and sample bundle definitions.
- Standard training uses all **50 demonstrations per task** (`30 Hz` and `50 Hz` directories are derived multi-rate views of the same 50 episodes, not independent demonstrations).

## 1. Verify & Download the `H01` Sample Bundle (`h01-episode0`)

The `h01-episode0` bundle downloads `Main / Apartment / H01 / 30 Hz / episode 0` (**6 files, `2,192,793` bytes**: `info.json`, `episodes.jsonl`, `tasks.jsonl`, `modality.json`, 1 Parquet trajectory, and 1 MP4 video) into a fresh directory outside the repository:

```bash
DOWNLOAD='/srv/dojo-downloads/h01-episode0'
/usr/bin/python3 -I -B tools/dataset.py download   --bundle h01-episode0 --output "$DOWNLOAD"
/usr/bin/python3 -I -B tools/dataset.py verify   --bundle h01-episode0 --output "$DOWNLOAD"
```

If accessing while the repository is private or gated, pass `--token-file /secure/path/huggingface-token` (credentials are sent over HTTPS to `huggingface.co` only and stripped across cross-origin redirects).

## 2. Local Path Encoding

Because the upstream `Humanoid-Main ` directory name contains a trailing space that some filesystems (such as exFAT) disallow, `tools/dataset.py` applies reversible percent-encoding per path segment on disk (`Humanoid-Main%20`) while keeping every file's bytes identical to the upstream SHA-256:

```text
<DOWNLOAD>/dataset/Humanoid-Main%20/Apartment/H01/30hz
```

## 3. Full Dataset Download (`~20.25 GB`)

```bash
/usr/bin/python3 -I -B tools/dataset.py download   --bundle full --output /srv/dojo-downloads/v1.0-full
/usr/bin/python3 -I -B tools/dataset.py verify   --bundle full --output /srv/dojo-downloads/v1.0-full
```

For isolated offline conversion into the `Psi0` training view, proceed to [`docs/PSI0-QUICKSTART.md`](../../docs/PSI0-QUICKSTART.md).

## 4. License

The dataset on [`HumanoidLab/HumanoidDojo`](https://huggingface.co/datasets/HumanoidLab/HumanoidDojo) is released under the **Apache-2.0 License**, separate from the repository's MIT code license.
