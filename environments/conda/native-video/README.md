# Original native-v4 video runtime (Conda)

The original Dex/Tac/Real native-v4 trainers use FFmpeg6 and a specific `libstdc++.so.6`.
Install their original Conda package builds with the following command, without the old training-server directories or Docker:

```bash
python3 tools/setup_training_runtime.py
```

The result is `envs/native-video/`, a separate Conda prefix containing native runtime libraries only.
Each policy continues to use its own `envs/<model>/bin/python`, without importing another Python environment.
Add this resource to training commands:

```bash
--resource runtime="$PROJECT/envs/native-video"
```

`runtime-lock.json` traces 71 original runtime files back to their Conda package records, covering the full 74-package dependency closure,
pinned builds, upstream URLs, and SHA256 values. Original package archives total approximately 69.4 MB; download/extraction caches are stored in
`runs/.cache/native-video/`. Each archive hash is verified before Conda installs from the local archives.
The installer neither resolves alternative versions nor copies old environment binaries. Original licenses and Conda records remain in the new prefix.

To choose another project directory or use an offline cache:

```bash
python3 tools/setup_training_runtime.py --project /path/to/project
python3 tools/setup_training_runtime.py --project /path/to/another-new-project \
  --cache /path/to/downloaded-native-video-cache --offline
```

Use `--resume` for an interrupted attempt owned by this installer; unrelated environments are not overwritten.
`--dry-run` previews paths and download size without installing.

Conda relocates the original library prefix, so the 71 old/new files cannot all be claimed byte-identical.
The actual installation verified all 74 original builds and the presence of 71 files, recording each old/new SHA.
The original/current FFmpeg6 decoders produced byte-identical RGB for 36 first/middle/last frames from four actual videos per five-finger, gripper, and Real group.
This validates the sampled video-runtime path, not all six policy environments, training runs, or model decoders.
See the [installation and decoding evidence](../../../validation/simplification/native-video-conda-provisioning.json).

The first Conda 24 attempt did not match its package cache when the local x264 URL encoded `!` as `%21`. The installer now preserves
the safe `!` character while continuing to escape spaces, and successfully retried with the same 74 package archives. The original failure record remains;
FFmpeg, x264, compiler libraries, and data were not replaced.
