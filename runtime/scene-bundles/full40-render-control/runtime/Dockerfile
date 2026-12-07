FROM python@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34
ENV DEBIAN_FRONTEND=noninteractive
COPY debs/ /tmp/debs/
RUN dpkg -i /tmp/debs/*.deb && rm -rf /tmp/debs
COPY wheels/ /tmp/wheels/
COPY requirements.lock /tmp/requirements.lock
RUN python -I -B -m pip install --no-index --no-compile --require-hashes --find-links /tmp/wheels --target /opt/control -r /tmp/requirements.lock && rm -rf /tmp/wheels /root/.cache
COPY driver-data/nvoptix.bin /usr/share/nvidia/nvoptix.bin
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display
