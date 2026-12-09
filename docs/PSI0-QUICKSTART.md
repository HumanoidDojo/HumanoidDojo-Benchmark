# Psi0 CPU Sample Download and Offline View Conversion

This workflow downloads a single verified `H01` demonstration episode and converts it into the `Psi0` training view inside an isolated, network-disabled CPU container (no GPU or pretrained weights required).

Install the `humanoiddojo` CLI outside the repository (see [`README.md`](../README.md)), then run with fresh absolute workspace paths:

```bash
DOJO_REPO="$PWD"
DOJO_WORK=/srv/dojo-work
DOJO_CLI=/srv/dojo-work/cli-env/bin/humanoiddojo

docker --context default pull python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

"$DOJO_CLI" --repo "$DOJO_REPO" conversion-deps download --output "$DOJO_WORK/cpu-deps-001"
"$DOJO_CLI" --repo "$DOJO_REPO" conversion-deps verify --output "$DOJO_WORK/cpu-deps-001"

# Omit --token-file once the dataset repository is public; pass a private token file only for gated/private access:
"$DOJO_CLI" --repo "$DOJO_REPO" data download --bundle h01-episode0 --output "$DOJO_WORK/sample-001"
"$DOJO_CLI" --repo "$DOJO_REPO" data verify --bundle h01-episode0 --output "$DOJO_WORK/sample-001"

"$DOJO_CLI" --repo "$DOJO_REPO" convert --model psi0   --source "$DOJO_WORK/sample-001/dataset/Humanoid-Main%20/Apartment/H01/30hz"   --dependencies "$DOJO_WORK/cpu-deps-001"   --output "$DOJO_WORK/converted-001"   --task-id H01 --numbering-version user-reordered-20261128-v2 --episodes 0
```

- `Humanoid-Main%20` is a reversible path encoding of the upstream directory name; file bytes are unaltered.
- Conversion dependencies consist solely of pinned `NumPy 2.2.5`, `PyArrow 25.0.1`, and `PyAV 16.0.1` Linux x86_64 wheels (`106,787,562` bytes total) verified against [`portable/psi0/cpu/dependencies.json`](../portable/psi0/cpu/dependencies.json).
- Outputs are written to `converted-001/view/` and `converted-001/conversion.json` (`702` frames, `43`-D state, `78`-D action).
