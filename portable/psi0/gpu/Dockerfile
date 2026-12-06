FROM python@sha256:7489d7e0542e9e5548fb1b0a8689ae7dfefc10bae31c21aa11f1046a2e5bc37f
ENV PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_INDEX=1
COPY wheels /opt/wheels
COPY requirements.lock wheels-manifest.json /opt/dojo-build/
RUN python -I -m pip install --no-index --no-compile --require-hashes \
    --find-links /opt/wheels -r /opt/dojo-build/requirements.lock \
    && python -I -m pip check \
    && rm -r /opt/wheels
WORKDIR /tmp
