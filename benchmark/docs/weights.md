# Upstream Base Checkpoint Acquisition and Identity Verification

HumanoidDojo does **not** redistribute third-party foundation or fine-tuned policy checkpoints. Upstream sources, pinned revisions, and recorded SHA-256 digests are indexed in `manifests/base-weights.json`:

| Policy | Official Upstream Source | Verification Notes |
| :--- | :--- | :--- |
| `Psi0` | [`USC-PSI-Lab/psi-model`](https://huggingface.co/USC-PSI-Lab/psi-model) (`psi0/postpre.sonic1.0.unifolm.2609092156.40k`) | Pinned commit `74d7abaa61b51dfe4e95f539a83738c276ce27b2` + CLIP (`portable/psi0/weights/README.md`) |
| `XR-1` | [`X-Humanoid/XR-1-Stage2`](https://modelscope.cn/models/X-Humanoid/XR-1-Stage2) | Use `XR-1-Stage2` (not `Stage1-UVMC`); verify per-file SHA-256 via `portable/xr1/fetch_inputs.py` |
| `pi05` | `gs://openpi-assets/checkpoints/pi05_base/params` | Download complete Orbax directory (`portable/pi05/weights-files.json`) |
| `GR00T` | [`nvidia/GR00T-N1.7-3B`](https://huggingface.co/nvidia/GR00T-N1.7-3B) | Pinned revision `2fc962b973bccdd5d8ce4f67cc63b264d6886495` (safetensors + config/tokenizer) |
| `FastWAM` | [`yuanty/fastwam`](https://huggingface.co/yuanty/fastwam) (`ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt`) | Paired with upstream `Wan2.2-TI2V-5B` backbone |
| `Xiaomi-Robotics-1` | [`XiaomiRobotics/Xiaomi-Robotics-1-5B`](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-5B) | Pinned revision `ee21d524b5c52ac961d941e1bc7d6d92836c3d5e` (`widen_action_dim.py` widens 60-D → 80-D SONIC) |
| `StarVLA` | [`StarVLA`](https://huggingface.co/StarVLA) / [`github.com/starVLA/starVLA`](https://github.com/starVLA/starVLA) | Upstream foundation checkpoint per `StarVLA` instructions |
| `OpenWAM` | [`OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model`](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model) | Pinned revision `52df4e66c82c5c8b480adcc8d01f4db7415dfb56` |

## Example Pinned Downloads

Run in a dedicated networked download workspace outside any scoring container:

```bash
hf download nvidia/GR00T-N1.7-3B   --revision 2fc962b973bccdd5d8ce4f67cc63b264d6886495   --local-dir ./weights/GR00T-N1.7-3B

hf download XiaomiRobotics/Xiaomi-Robotics-1-5B   --revision ee21d524b5c52ac961d941e1bc7d6d92836c3d5e   --local-dir ./weights/Xiaomi-Robotics-1-official

hf download OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model   --revision 52df4e66c82c5c8b480adcc8d01f4db7415dfb56   --local-dir ./weights/OpenWAM-Alpha
```
