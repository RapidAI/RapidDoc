# RapidDoc 镜像部署指南

已发布的镜像及各标签支持的架构见 [Docker Hub](https://hub.docker.com/r/hzkitty/rapid-doc/tags)。

## 拉取 Auto 镜像

Compose 默认固定版本。Docker 会按主机架构选择 linux/amd64 或 linux/arm64。

```bash
# 固定版本
docker pull hzkitty/rapid-doc:0.9.15
# 或跟随最新 Auto 版本
docker pull hzkitty/rapid-doc:latest
```

Docker Auto 的 `0.9.15` 标签复用 `0.9.14` 镜像，容器内为 `rapid-doc 0.9.14` 和 `tokenizers 0.22.2`。使用 Compose 时可通过 `RAPID_DOC_VERSION=latest` 选择滚动标签。

## 本地构建 Auto 镜像

在项目根目录构建时，`docker/Dockerfile` 默认使用 Auto。Linux 下通过 WebGPU 和 Vulkan 访问显卡，首次推理会按模型校准，没有可用 GPU 时回退到 CPU。

```bash
docker build -f docker/Dockerfile -t hzkitty/rapid-doc:0.9.15-auto .
cd docker
RAPID_DOC_VERSION=0.9.15-auto docker compose up -d
```

Compose 默认使用版本标签 `0.9.15`。上面的命令指定本地 Auto 标签。要在 Linux 上使用 NVIDIA 显卡，请先配置 NVIDIA Container Toolkit，并在启动前取消 `docker/docker-compose.yml` 中从 `NVIDIA_DRIVER_CAPABILITIES` 到两个只读挂载的注释。

也可直接运行容器。

```bash
docker run --rm --gpus all -p 127.0.0.1:8888:8888 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
  --mount type=bind,src=/etc/vulkan/icd.d/nvidia_icd.json,dst=/etc/vulkan/icd.d/nvidia_icd.json,readonly \
  --mount type=bind,src=/usr/share/glvnd/egl_vendor.d/10_nvidia.json,dst=/usr/share/glvnd/egl_vendor.d/10_nvidia.json,readonly \
  hzkitty/rapid-doc:0.9.15-auto
```

挂载源路径以宿主机实际安装位置为准。请求解析后查看日志中的 `selected gpu`、`selected cpu` 或 `using CPU`，仅看到显卡名称无法证明模型已加速。Windows Docker Desktop 下仅传入 `/dev/dxg` 仍可能缺少 Linux Vulkan 硬件驱动。Windows 原生安装 `rapid-doc[auto]` 可使用 DirectML。

## 镜像构建

如果需要自己构建镜像

Dockerfile 已移除本机 LibreOffice，六种 Office 格式（DOC/DOCX、XLS/XLSX、PPT/PPTX）由原生解析器处理；其他格式转 PDF 仍需外部 Gotenberg 服务。Auto 镜像从当前源码构建通用 wheel，支持 linux/amd64 和 linux/arm64。GPU 镜像仍使用 DockerfileGPU 指定的 PyPI 版本。

### 执行构建命令

```bash
# 如默认构建器报 exec format error，创建独立构建器并在后续 buildx 命令中指定它
# docker buildx create --name rapid-builder --driver docker-container --bootstrap
# export BUILDX_BUILDER=rapid-builder

# 单独验证 ARM64（跨架构运行需要 QEMU 或原生 ARM64 构建节点）
docker buildx build --platform linux/arm64 --load -f docker/Dockerfile -t rapid-doc:arm64 .
# 宿主机能运行 ARM64 时，可启动容器检查架构
docker run --rm --platform linux/arm64 rapid-doc:arm64 python -c "import platform, onnxruntime; print(platform.machine())"

# 维护者发布双架构 Auto 镜像（需 Docker Hub 推送权限和双架构运行能力）
# 逐架构断网检查模型哈希、CPU 加载和 API 解析，均通过后同时推送版本标签和 latest，并验证清单摘要一致
sh docker/push.sh auto

# GPU 模式
docker build -f docker/DockerfileGPU -t hzkitty/rapid-doc:0.9.13-gpu .
```


## 运行部署

以下命令在 `docker/` 目录执行。

### 默认部署

默认不挂载显卡，使用 CPU 推理。
```bash
docker compose pull
docker compose up -d
```
### GPU 模式
```bash
docker-compose -f docker-compose-gpu.yml up -d
```

## 服务端口

- **8888**: RapidDoc Web API 服务端口

## API 使用

### 健康检查

```bash
curl http://localhost:8888/health
```

### 文档解析 API

```bash
# 上传文档进行解析
curl -X POST "http://localhost:8888/parse" \
     -F "file=@document.pdf" \
     -F "mode=pipeline"
```

## 配置文件详解

### .env 环境变量配置文件

`.env` 文件用于配置服务器和系统运行参数，支持以下配置项：

#### 基础配置

| 变量名                                | 默认值      | 说明                   |
|------------------------------------|----------|----------------------|
| `API_PORT`                         | `8888`   | RapidDoc Web API 端口  |
| `PADDLEOCRVL_VERSION`              |          | PaddleOCR-VL 服务版本，支持 v1、v1.5、v1.6、v1.8 |
| `PADDLEOCRVL_VL_REC_BACKEND`       |          | paddleocr-vl backend |
| `PADDLEOCRVL_VL_VL_REC_SERVER_URL` |          | paddleocr-vl url     |


### 系统配置

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `STARTUP_WAIT_TIME` | `15` | 启动等待时间（秒） |
| `LOG_LEVEL` | `INFO` | 日志级别 |
| `RAPID_MODELS_DIR` | `/app/models` | 模型文件存储目录 |
