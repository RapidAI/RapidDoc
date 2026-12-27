# RapidDoc 镜像部署指南

已发布的镜像及各标签支持的架构见 [Docker Hub](https://hub.docker.com/r/hzkitty/rapid-doc/tags)。

## 镜像构建

如果需要自己构建镜像

Dockerfile 已移除本机 LibreOffice，六种 Office 格式（DOC/DOCX、XLS/XLSX、PPT/PPTX）由原生解析器处理；其他格式转 PDF 仍需外部 Gotenberg 服务。CPU 镜像从当前源码构建通用 wheel，支持 linux/amd64 和 linux/arm64。GPU 镜像仍使用 DockerfileGPU 指定的 PyPI 版本。

### 执行构建命令

```bash
# 直接拉取 CPU 镜像，Docker 自动选择 amd64 或 arm64
docker pull hzkitty/rapid-doc:0.9.14

# 在项目根目录构建当前架构。Compose 默认使用 0.9.14
docker build -f docker/Dockerfile -t hzkitty/rapid-doc:0.9.14 .

# 如默认构建器报 exec format error，创建独立构建器并在后续 buildx 命令中指定它
# docker buildx create --name rapid-builder --driver docker-container --bootstrap
# export BUILDX_BUILDER=rapid-builder

# 单独验证 ARM64（跨架构运行需要 QEMU 或原生 ARM64 构建节点）
docker buildx build --platform linux/arm64 --load -f docker/Dockerfile -t rapid-doc:arm64 .
# 宿主机能运行 ARM64 时，可启动容器检查架构
docker run --rm --platform linux/arm64 rapid-doc:arm64 python -c "import platform, onnxruntime; print(platform.machine())"

# 维护者发布双架构 CPU 镜像（需 Docker Hub 推送权限和双架构运行能力）
# 逐架构断网检查模型哈希、CPU 加载和 API 解析，均通过后再推送
sh docker/push.sh cpu

# GPU 模式
docker build -f docker/DockerfileGPU -t hzkitty/rapid-doc:0.9.13-gpu .
```


## 运行部署

以下命令在 `docker/` 目录执行。

### 1. CPU 模式

仅CPU推理，资源占用较少：
```bash
docker-compose -f docker-compose.yml up -d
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
