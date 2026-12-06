# Build only after fetch_environment.py has verified the fixed artifact manifest.
ARG BASE_IMAGE=sha256:e58293f55579039b4890182774bcdccf8a5797df3438a2a4b69e2fb75d17f459
FROM ${BASE_IMAGE}
ENV PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
COPY wheelhouse /xr1-wheels
COPY requirements.lock deepspeed.lock environment-files.json system-files.json verify_artifacts.py /xr1-build/
RUN python3 -I -B /xr1-build/verify_artifacts.py --manifest /xr1-build/environment-files.json --root /xr1-wheels
RUN python3 -I -B -m pip uninstall -y lerobot peft flash_attn && python3 -I -B -m pip install --no-index --no-deps --no-compile --require-hashes --find-links=/xr1-wheels --report=/xr1-build/install.json -r /xr1-build/requirements.lock
RUN DS_BUILD_OPS=0 python3 -I -B -m pip install --no-index --no-deps --no-build-isolation --no-compile --require-hashes --find-links=/xr1-wheels --report=/xr1-build/deepspeed-install.json -r /xr1-build/deepspeed.lock
COPY system-packages /xr1-system-packages
RUN python3 -I -B /xr1-build/verify_artifacts.py --manifest /xr1-build/system-files.json --root /xr1-system-packages && DEBIAN_FRONTEND=noninteractive dpkg -i /xr1-system-packages/*.deb
COPY patch_deepspeed.py /xr1-build/
RUN python3 -I -B /xr1-build/patch_deepspeed.py
RUN python3 -I -B -m pip check && python3 -I -B -m pip freeze --all > /xr1-build/environment.txt
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
