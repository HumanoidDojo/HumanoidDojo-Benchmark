ARG BASE_IMAGE=sha256:629602686465979d9fe88afa63dce1484fd1843b6b5a65e968883d3d5084f5c8
FROM ${BASE_IMAGE}
ENV PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
COPY wheelhouse /pi05-wheels
COPY requirements.lock environment-files.json verify_artifacts.py /pi05-build/
RUN python3 -I -B /pi05-build/verify_artifacts.py --manifest /pi05-build/environment-files.json --root /pi05-wheels
RUN python3 -I -B -m pip install --no-index --no-deps --no-compile --require-hashes --find-links=/pi05-wheels --report=/pi05-build/install.json -r /pi05-build/requirements.lock
RUN python3 -I -B -m pip check && python3 -I -B -m pip freeze --all > /pi05-build/environment.txt
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
