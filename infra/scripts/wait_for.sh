#!/bin/bash
# 等待服务就绪
# 用法: ./wait_for.sh host port max_retries

host=$1
port=$2
max_retries=${3:-30}
retry=0

while ! nc -z $host $port 2>/dev/null; do
    retry=$((retry + 1))
    if [ $retry -ge $max_retries ]; then
        echo "Service $host:$port not available after $max_retries retries"
        exit 1
    fi
    echo "Waiting for $host:$port... ($retry/$max_retries)"
    sleep 2
done

echo "Service $host:$port is available"
