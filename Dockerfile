# Linux/amd64 only. The application and game data are never a build input.
ARG OS_IMAGE=ubuntu:22.04
FROM ${OS_IMAGE} AS runtime
ARG UBUNTU_MIRROR=http://archive.ubuntu.com/ubuntu
RUN sed -i -e "s|http://archive.ubuntu.com/ubuntu|${UBUNTU_MIRROR}|g" \
           -e "s|http://security.ubuntu.com/ubuntu|${UBUNTU_MIRROR}|g" /etc/apt/sources.list \
 && apt-get -o Acquire::Retries=2 -o APT::Update::Error-Mode=any update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3 ca-certificates ffmpeg xvfb xauth libgl1-mesa-dri libgl1 libglu1-mesa libopenal1 \
    libx11-6 libxi6 libxrandr2 libxxf86vm1 libxtst6 libxinerama1 libxcursor1 \
 && rm -rf /var/lib/apt/lists/*

FROM runtime AS builder
RUN apt-get -o Acquire::Retries=2 -o APT::Update::Error-Mode=any update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    gcc libc6-dev python3-pip python3-wheel python3-setuptools
ARG PYPI_URL=https://pypi.org/simple
ENV PIP_INDEX_URL=${PYPI_URL} PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
RUN python3 -m pip install --timeout 45 --retries 2 --only-binary=:all: --target=/opt/python \
    pillow==11.3.0 numpy==1.26.4 gymnasium==1.2.3 cloudpickle==3.1.2 Farama-Notifications==0.0.6 typing-extensions==4.15.0

WORKDIR /build
COPY sdk/engine/ ./
RUN mkdir -p /opt/abp/tools \
 && gcc -shared -fPIC -O2 -o /opt/abp/tools/libabp_turbo.so abp_turbo.c -ldl \
 && install -m 755 run_instance.sh /opt/abp/tools/ \
 && install -m 644 *.txt /opt/abp/tools/

FROM runtime AS sdk
COPY --from=builder /opt/ /opt/
ENV PYTHONPATH=/opt/python HOME=/tmp/isaac ABP_HOME=/tmp/isaac/isaac-abplus \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY sdk/isaac_bridge/ /opt/python/isaac_bridge/
COPY sdk/examples/ /opt/examples/
COPY sdk/container.sh /usr/local/bin/abp-run
COPY LICENSE docs/gym.md /opt/abp/
RUN chmod 755 /usr/local/bin/abp-run && python3 /opt/examples/check_api.py
WORKDIR /opt/examples
USER 10001:10001
ENTRYPOINT ["/usr/local/bin/abp-run"]
CMD ["python3", "check_api.py"]
