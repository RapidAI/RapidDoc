ARG PYTHON_IMAGE=python:3.12-slim-bookworm
FROM --platform=$BUILDPLATFORM ${PYTHON_IMAGE} AS wheel
WORKDIR /src
COPY pyproject.toml setup.py README.md LICENSE MANIFEST.in ./
COPY rapid_doc/ rapid_doc/
RUN RAPIDDOC_PURE_WHEEL=1 python -m pip wheel --no-deps --wheel-dir /wheels .

FROM ${PYTHON_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive

# Install libgl for opencv support & Noto fonts for Chinese characters
ARG DEBIAN_MIRROR=https://mirrors.tuna.tsinghua.edu.cn
RUN sed -i "s|http://deb.debian.org/|$DEBIAN_MIRROR/|g" /etc/apt/sources.list.d/debian.sources && \
    apt-get -o Acquire::Retries=5 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 update && \
    apt-get -o Acquire::Retries=5 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 install -y --no-install-recommends \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        fonts-noto-core \
        fonts-noto-cjk \
        fontconfig \
        curl \
        ca-certificates \
        libgl1 && \
    fc-cache -fv && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 配置 pip 国内镜像与超时，降低大包下载超时概率
ENV PIP_INDEX_URL=https://pypi.org/simple
ENV PIP_DEFAULT_TIMEOUT=300
ENV PIP_RETRIES=10

# Install the same portable wheel on amd64 and arm64.
# RapidDoc 0.9.14 uses Tokenizer.from_buffer, removed in tokenizers 1.x.
RUN --mount=type=bind,from=wheel,source=/wheels,target=/wheels \
    set -eu; set -- /wheels/*-py3-none-any.whl; \
    python -m pip install --no-cache-dir --prefer-binary "$1[cpu,api]" "tokenizers==0.22.2" && \
    python -m pip check && \
    python -c "import onnxruntime as ort; from rapid_doc.model.common.registry import defaults; assert 'orientation' in defaults()"

# 复制配置文件和脚本（优先复制，利用Docker缓存）
COPY docker/.env.example /app/
COPY docker/start_with_env.sh /app/

# 设置启动脚本权限
RUN sed -i 's/\r$//' /app/start_with_env.sh && chmod +x /app/start_with_env.sh

# 复制应用代码（最后复制，避免频繁变更影响缓存）
COPY docker/app.py docker/file_converter.py docker/download_file.py docker/download_models.py docker/models_download_utils.py /app/

# 设置基础环境变量
ENV PYTHONPATH=/app

# 设置默认运行时环境变量（与 start_with_env.sh 保持一致）
ENV API_PORT=8888
ENV STARTUP_WAIT_TIME=15
ENV LOG_LEVEL=INFO
ENV MINERU_DEVICE_MODE=cpu
ENV RAPID_MODELS_DIR=/app/models
# 下载默认模型文件实现离线部署
RUN python3 download_models.py && \
    python3 -c "from rapid_doc.model.common.registry import model_path; from rapid_doc.backend.ort_runtime import create_model_session; create_model_session(model_path('orientation'), device='cpu')"

# 暴露端口（默认端口，可通过环境变量在运行时修改）
EXPOSE 8888 8888

# 添加健康检查（检查API服务）
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -f http://localhost:$API_PORT/health || exit 1

# 使用支持环境变量的启动脚本（默认）
# 用户可以通过 docker run 命令覆盖为 ./start_services.sh 使用简单模式
CMD ["./start_with_env.sh"]
