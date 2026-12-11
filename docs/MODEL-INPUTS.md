# Prepare initial weights for the six methods from upstream inputs

Run commands from the repository root after setting `export PROJECT="$PWD"`. Install each model environment separately with `tools/setup_training.py MODEL`. The downloaders below use the standard library; converters use the corresponding model's Conda Python. Weights are not stored in Git.

Reuse inputs of the same version. Pinned downloaders check revision, size, and SHA256, preserve valid files, and refuse to overwrite different files. Retry the same download command after interruption. Each `--receipt` must use a new filename. For authentication, append `--token-file /private/path/outside-checkout/hf-token` after obtaining access on the upstream model page. Replace all placeholder paths before running commands.

## 1. XR1, Psi0, π0.5

Follow [step 6 of the main guide](../README.md#6-prepare-initial-model-weights) for XR1 Stage2/tokenizer, Psi0 foundation/CLIP, or π0.5 params/tokenizer. Each has its own frozen download inventory; initial weights and normalization are not interchangeable.

## 2. GR00T

Obtain access to [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B), then run:

```bash
python3 tools/fetch_model_inputs.py download gr00t \
  --output "$PROJECT/models/gr00t/weights" \
  --receipt "$PROJECT/models/gr00t/weights-receipt.json"
python3 tools/fetch_model_inputs.py download cosmos \
  --output "$PROJECT/models/gr00t/Cosmos-Reason2-2B" \
  --hub-cache "$PROJECT/models/hub" \
  --receipt "$PROJECT/models/gr00t/cosmos-receipt.json" \
  --token-file /private/path/outside-checkout/hf-token
```

The two payloads are approximately 6.93 GB and 4.89 GB. `--hub-cache` creates local links for offline native-v4 resolution of the pinned snapshot without downloading another weight copy. Native-v4 training uses `--resource weights="$PROJECT/models/gr00t/weights" --resource hub="$PROJECT/models/hub"`. Main uses its own JSON resource configuration.

## 3. FastWAM

Download the Wan2.2 TI2V 5B inputs used by the original training recipe, approximately 34.20 GB including DiT, VAE, T5, and tokenizer:

```bash
python3 tools/fetch_model_inputs.py download wan \
  --output "$PROJECT/models/fastwam/foundation" \
  --receipt "$PROJECT/models/fastwam/foundation-receipt.json"
```

Select a free GPU and invoke the retained original ActionDiT converter. `0` below is a GPU index, not a GPU count:

```bash
python3 tools/prepare_model_inputs.py FastWAM \
  --env-prefix "$PROJECT/envs/fastwam" \
  --source-input "$PROJECT/models/fastwam/foundation" \
  --output "$PROJECT/models/fastwam/action-weights" --gpu 0
```

The output contains `preparation.json`, `prepare.log`, and `ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt`. Choose a new output directory. The command retains original BF16, linear interpolation, and alpha scaling; it only binds model/tokenizer sources to local inputs and disables common-file network redirection to use the original local components. It does not start training.

Main reads the two directories above by default. Native-v4 additionally requires its own action expansion and text-cache preparation; follow the [native-v4 guide](../portable/conda_training/specialized/native_v4/README.md). Main's action contract is not the five-finger contract.

## 4. XiaomiXR1

Download the pinned official base checkpoint and the Qwen configuration/tokenizer actually used by the original model:

```bash
python3 tools/fetch_model_inputs.py download xiaomi-base \
  --output "$PROJECT/models/xiaomi/base" \
  --receipt "$PROJECT/models/xiaomi/base-receipt.json"
python3 tools/fetch_model_inputs.py download qwen \
  --output "$PROJECT/models/xiaomi/Qwen3-VL-4B-Instruct" \
  --hub-cache "$PROJECT/models/hub" \
  --receipt "$PROJECT/models/xiaomi/qwen-receipt.json"
python3 tools/prepare_model_inputs.py XiaomiXR1 \
  --env-prefix "$PROJECT/envs/xiaomixr1" \
  --source-input "$PROJECT/models/xiaomi/base/model_states.pt" \
  --output "$PROJECT/models/xiaomi/weights"
```

The Qwen download contains only the nine configuration/tokenizer files read by the original implementation, approximately 11.50 MB, rather than another full Qwen model. The last command runs the original `widen_action_dim.py` on the CPU, zero-expands base action 60 to SONIC80 under the original rules, retains `n_choices=5`, and writes `model_states_sonic80.pt`. Main requires this adapted checkpoint. Conversion needs sufficient host memory and storage and does not use a GPU.

Main's FusedAdam is compiled by the model environment installer. **The historical native-v4 trainer additionally checks the original binary SHA.** A newly compiled file cannot stand in for that pinned artifact. Install this branch's fixed extension as described next.

## 5. Original native-v4 video libraries and pinned Xiaomi extension

First install the separate Conda libraries from the original FFmpeg6/C++ builds:

```bash
python3 tools/setup_training_runtime.py
```

The resulting prefix is `$PROJECT/envs/native-video`. Native-v4 methods use `--resource runtime="$PROJECT/envs/native-video"`. This installs original Conda package builds without importing another training environment's `site-packages`.

Xiaomi native-v4 also requires `humanoiddojo-xiaomi-native-adam-cp311-cu128-v1.zip` from this project's [pinned runtime release](https://github.com/GuoErXing/Humanoid_clear/releases/tag/conda-runtime-v1). Install it below; the installer checks the original binary SHA without substituting another version:

```bash
python3 tools/install_xiaomi_native_extension.py \
  --artifact /actual/download/directory/humanoiddojo-xiaomi-native-adam-cp311-cu128-v1.zip \
  --env-prefix "$PROJECT/envs/xiaomixr1" \
  --runtime "$PROJECT/envs/native-video" \
  --output "$PROJECT/envs/xiaomi-native-v4-adam"
```

The installer verifies the ZIP, all member hashes, and original binary identity, then performs a CPU ABI import in the Xiaomi environment. It requires Python 3.11.18, Torch 2.8.0+cu128, and DeepSpeed 0.18.9; CUDA targets remain the original sm80/compute80. It does not create a GPU optimizer. Add `--resource fused_adam="$PROJECT/envs/xiaomi-native-v4-adam"` to native-v4 training. Main still uses the resource name `adam`; keep them distinct.

This project-derived ZIP retains original binaries with corresponding source and licenses, including DeepSpeed, PyTorch, and NVIDIA Apex attribution. It contains no model weights, CUDA/Torch libraries, data, or environments. See the [native-v4 extension lock](../environments/conda/XiaomiXR1/native-v4-extension-lock.json).

## 6. Checks and acceptance boundaries

Replace `download` with `verify` to inspect an existing input directory, for example:

```bash
python3 tools/fetch_model_inputs.py verify wan \
  --output "$PROJECT/models/fastwam/foundation" \
  --receipt "$PROJECT/models/fastwam/foundation-verify.json"
```

This round verified 27 GR00T files, ten Cosmos files, and 12 Wan files, redownloaded nine Qwen files and the π0.5 tokenizer, and ran the original FastWAM/Xiaomi conversions. All 820 FastWAM backbone tensors and 1,135 Xiaomi tensors are bitwise identical to the original training inputs. File acquisition, initial-weight conversion, environment imports, training, and closed-loop scoring have separate acceptance scopes; these checks do not establish full evaluation acceptance for every method/suite. See the [input acquisition evidence](../validation/simplification/fixed-model-input-acquisition.json) and [initial-weight conversion evidence](../validation/simplification/original-initial-weight-preparation.json).
