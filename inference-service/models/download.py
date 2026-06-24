#!/usr/bin/env python3
"""模型下载脚本 — 从 ModelScope 下载模型到本地"""

import os
import sys
import argparse

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")

MODELS = {
    "embedding": "BAAI/bge-m3",
    "reranker": "BAAI/bge-reranker-v2-m3",
}


def download_from_modelscope(model_name: str, cache_dir: str):
    from modelscope import snapshot_download
    print(f"Downloading {model_name} ...")
    path = snapshot_download(model_name, cache_dir=cache_dir)
    print(f"  -> {path}")
    return path


def download_from_huggingface(model_name: str, cache_dir: str):
    from huggingface_hub import snapshot_download
    print(f"Downloading {model_name} ...")
    path = snapshot_download(model_name, cache_dir=cache_dir)
    print(f"  -> {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="Download inference models")
    parser.add_argument("--source", choices=["modelscope", "huggingface"], default="modelscope")
    parser.add_argument("--cache-dir", default=CACHE_DIR)
    parser.add_argument("--model", choices=["all", "embedding", "reranker"], default="all")
    args = parser.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)

    download_fn = download_from_modelscope if args.source == "modelscope" else download_from_huggingface

    if args.model in ("all", "embedding"):
        download_fn(MODELS["embedding"], args.cache_dir)

    if args.model in ("all", "reranker"):
        download_fn(MODELS["reranker"], args.cache_dir)

    print(f"\nAll models downloaded to: {args.cache_dir}")
    print(f"\nSet environment variable for the service:")
    print(f'  export INF_MODELSCOPE_CACHE={args.cache_dir}')


if __name__ == "__main__":
    main()
