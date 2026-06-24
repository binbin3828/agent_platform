#!/usr/bin/env python3
"""gRPC 接口测试脚本 — 测试 inference-service 的 Embedding 和 Reranker 接口"""

import argparse
import sys
import os
import time

# 确保可以 import 生成的 proto 代码
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "shared", "proto", "generated", "python"))

import grpc
import retrieval_pb2 as pb
import retrieval_pb2_grpc as pb_grpc

# 默认 gRPC 地址
DEFAULT_HOST = "localhost"
DEFAULT_PORT = 8005


def connect(host: str, port: int):
    channel = grpc.insecure_channel(f"{host}:{port}")
    stub = pb_grpc.InferenceServiceStub(channel)
    return stub, channel


def test_embed(stub: pb_grpc.InferenceServiceStub):
    """测试 Embedding 接口"""
    print("=" * 60)
    print("测试 1: Embed — 单文本向量化")
    print("=" * 60)

    texts = ["你好世界", "微服务架构是一种软件设计风格", "今天天气不错"]
    print(f"输入文本 ({len(texts)} 条):")
    for i, t in enumerate(texts):
        print(f"  [{i}] {t}")

    start = time.time()
    request = pb.EmbeddingRequest(texts=texts)
    response = stub.Embed(request)
    elapsed = time.time() - start

    if response.HasField("error") and response.error.code != 0:
        print(f"  ✗ 失败: [{response.error.code}] {response.error.message}")
        return False

    print(f"  ✓ 成功 ({elapsed:.3f}s)")
    for i, r in enumerate(response.results):
        dim = len(r.vector)
        preview = r.vector[:5]
        print(f"  [{i}] 维度={dim}, 前5维=[{', '.join(f'{v:.4f}' for v in preview)}...]")
    print()
    return True


def test_embed_batch(stub: pb_grpc.InferenceServiceStub):
    """测试 EmbedBatch 接口"""
    print("=" * 60)
    print("测试 2: EmbedBatch — 批量文本向量化")
    print("=" * 60)

    texts = ["批量测试文本-%d" % i for i in range(10)]
    print(f"输入文本 ({len(texts)} 条)")

    start = time.time()
    request = pb.EmbeddingRequest(texts=texts)
    response = stub.EmbedBatch(request)
    elapsed = time.time() - start

    if response.HasField("error") and response.error.code != 0:
        print(f"  ✗ 失败: [{response.error.code}] {response.error.message}")
        return False

    print(f"  ✓ 成功 ({elapsed:.3f}s)")
    for i, r in enumerate(response.results[:3]):
        print(f"  [{i}] 维度={len(r.vector)}")
    print(f"  ... (共 {len(response.results)} 条结果)")
    print()
    return True


def test_rerank(stub: pb_grpc.InferenceServiceStub):
    """测试 Rerank 接口"""
    print("=" * 60)
    print("测试 3: Rerank — 文档精排")
    print("=" * 60)

    query = "微服务架构的优缺点"
    documents = [
        "微服务架构将应用拆分为多个小型独立服务，每个服务独立部署和扩展",
        "今天天气不错，适合出去郊游踏青",
        "微服务架构的主要缺点包括分布式系统的复杂性、网络延迟和数据一致性挑战",
        "数据库连接池调优需要根据业务负载合理设置最大连接数",
    ]

    print(f"查询: {query}")
    print(f"候选文档 ({len(documents)} 条):")
    for i, d in enumerate(documents):
        print(f"  [{i}] {d[:40]}...")

    start = time.time()
    request = pb.RerankRequest(query=query, documents=documents, top_k=3)
    response = stub.Rerank(request)
    elapsed = time.time() - start

    if response.HasField("error") and response.error.code != 0:
        print(f"  ✗ 失败: [{response.error.code}] {response.error.message}")
        return False

    print(f"  ✓ 成功 ({elapsed:.3f}s)")
    print("  排序结果:")
    for r in response.results:
        doc_preview = r.document[:50]
        print(f"    [{r.index}] score={r.score:.6f}  {doc_preview}...")
    print()
    return True


def test_empty_input(stub: pb_grpc.InferenceServiceStub):
    """测试空输入边界情况"""
    print("=" * 60)
    print("测试 4: 边界 — 空输入")
    print("=" * 60)

    # 空文本 Embedding
    request = pb.EmbeddingRequest(texts=[])
    response = stub.Embed(request)
    print(f"  Embed(空): results={len(response.results)} ✓")

    # 空文档 Rerank
    request2 = pb.RerankRequest(query="test", documents=[], top_k=5)
    response2 = stub.Rerank(request2)
    print(f"  Rerank(空): results={len(response2.results)} ✓")
    print()
    return True


def main():
    parser = argparse.ArgumentParser(description="inference-service gRPC 接口测试")
    parser.add_argument("--host", default=DEFAULT_HOST, help="gRPC 服务地址")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="gRPC 服务端口")
    parser.add_argument("--embed", action="store_true", help="仅测试 Embedding 接口")
    parser.add_argument("--rerank", action="store_true", help="仅测试 Reranker 接口")
    parser.add_argument("--all", action="store_true", default=True, help="测试全部接口（默认）")
    args = parser.parse_args()

    print(f"连接 inference-service gRPC: {args.host}:{args.port}")
    stub, channel = connect(args.host, args.port)

    try:
        # 快速连通性检查
        try:
            grpc.channel_ready_future(channel).result(timeout=5)
            print("  ✓ gRPC 连接成功\n")
        except grpc.FutureTimeoutError:
            print("  ✗ gRPC 连接超时，请确认服务已启动")
            sys.exit(1)

        all_passed = True

        if args.embed:
            all_passed &= test_embed(stub)
            all_passed &= test_embed_batch(stub)
        elif args.rerank:
            all_passed &= test_rerank(stub)
        else:
            all_passed &= test_embed(stub)
            all_passed &= test_embed_batch(stub)
            all_passed &= test_rerank(stub)
            all_passed &= test_empty_input(stub)

        print("=" * 60)
        if all_passed:
            print("全部测试通过 ✓")
        else:
            print("部分测试失败 ✗")
        print("=" * 60)

    finally:
        channel.close()


if __name__ == "__main__":
    main()
