#!/bin/bash
# 构建 inference-service Docker 镜像
# 
# 用法:
#   ./build.sh              # CPU 版本
#   ./build.sh --gpu        # GPU 版本  
#   ./build.sh --nocache    # 不使用缓存重建
#
# 如果构建时下载模型失败，尝试:
#   ./build.sh --build-arg HTTP_PROXY=http://127.0.0.1:10792 --build-arg HTTPS_PROXY=http://127.0.0.1:10792

set -e

DOCKERFILE="Dockerfile.cpu"
TAG="agent-platform/inference-service:latest"
BUILD_ARGS=""
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu)
            DOCKERFILE="Dockerfile"
            TAG="agent-platform/inference-service:gpu"
            shift
            ;;
        --nocache)
            EXTRA_ARGS="$EXTRA_ARGS --no-cache"
            shift
            ;;
        --build-arg)
            BUILD_ARGS="$BUILD_ARGS --build-arg $2"
            shift 2
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================"
echo "构建 inference-service Docker 镜像"
echo "  Dockerfile: $DOCKERFILE"
echo "  Tag:        $TAG"
echo "============================================"

docker build \
    -f "$DOCKERFILE" \
    -t "$TAG" \
    $BUILD_ARGS \
    $EXTRA_ARGS \
    .

echo ""
echo "构建完成! 运行:"
echo "  docker run -p 8004:8004 -p 8005:8005 $TAG"
