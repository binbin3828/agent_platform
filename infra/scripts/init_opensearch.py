#!/usr/bin/env python3
"""OpenSearch 索引初始化脚本"""

import time
from opensearchpy import OpenSearch, exceptions

OPENSEARCH_HOST = "localhost"
OPENSEARCH_PORT = 9200
INDEX_BASE_NAME = "knowledge_base"


def connect():
    client = OpenSearch(
        hosts=[{"host": OPENSEARCH_HOST, "port": OPENSEARCH_PORT}],
        http_auth=("admin", "admin"),
        use_ssl=False,
        verify_certs=False,
        ssl_show_warn=False,
    )
    # 等待 OpenSearch 就绪
    for i in range(30):
        try:
            health = client.cluster.health()
            print(f"OpenSearch ready: {health['status']}")
            return client
        except Exception:
            print(f"Waiting for OpenSearch... ({i+1}/30)")
            time.sleep(2)
    raise RuntimeError("OpenSearch not available after 60 seconds")


INDEX_MAPPING = {
    "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 0,
        "index.knn": True,
        "index.knn.space_type": "cosinesimil",
    },
    "mappings": {
        "properties": {
            "content": {
                "type": "text",
                "analyzer": "standard",
            },
            "embedding": {
                "type": "knn_vector",
                "dimension": 1024,
                "method": {
                    "name": "hnsw",
                    "space_type": "cosinesimil",
                    "engine": "nmslib",
                    "parameters": {"ef_construction": 256, "m": 16},
                },
            },
            "title": {"type": "text"},
            "source_type": {"type": "keyword"},
            "doc_type": {"type": "keyword"},
            "project_id": {"type": "keyword"},
            "version": {"type": "integer"},
            "status": {"type": "keyword"},
            "parent_doc_id": {"type": "keyword"},
            "uploader_id": {"type": "keyword"},
            "upload_time": {"type": "date"},
            "expires_at": {"type": "date"},
            "created_at": {"type": "date"},
            "metadata": {"type": "object", "dynamic": True},
        }
    },
}


def create_index(client: OpenSearch, project_id: str):
    index_name = f"{INDEX_BASE_NAME}_{project_id}"
    if client.indices.exists(index=index_name):
        print(f"Index '{index_name}' already exists, skipping")
        return
    client.indices.create(index=index_name, body=INDEX_MAPPING)
    print(f"Index '{index_name}' created successfully")


def main():
    client = connect()

    # 为默认项目创建索引
    projects = ["default", "ops_project_001", "finance_project_001", "cs_project_001"]
    for pid in projects:
        create_index(client, pid)

    print("OpenSearch initialization complete")


if __name__ == "__main__":
    main()
