#!/usr/bin/env python3
"""NebulaGraph Schema 初始化脚本"""

import time
import sys

try:
    from nebula3.gclient.net import ConnectionPool
    from nebula3.Config import Config
except ImportError:
    print("nebula3-python not installed, please run: pip install nebula3-python")
    sys.exit(1)

NEBULA_HOST = "localhost"
NEBULA_PORT = 9669
NEBULA_USER = "root"
NEBULA_PASSWORD = "nebula"

# IT运维模板的 Schema 定义
IT_OPS_TAGS = [
    "CREATE TAG IF NOT EXISTS Service(name string, language string, team string, status string)",
    "CREATE TAG IF NOT EXISTS Database(name string, type string, connections int, max_connections int, status string)",
    "CREATE TAG IF NOT EXISTS Person(name string, role string)",
    "CREATE TAG IF NOT EXISTS Department(name string)",
    "CREATE TAG IF NOT EXISTS Incident(id string, title string, severity string, created_at string, status string)",
    "CREATE TAG IF NOT EXISTS Solution(id string, description string, applied_at string)",
]

IT_OPS_EDGES = [
    "CREATE EDGE IF NOT EXISTS depends_on(since string)",
    "CREATE EDGE IF NOT EXISTS connects_to(since string)",
    "CREATE EDGE IF NOT EXISTS belongs_to(since string)",
    "CREATE EDGE IF NOT EXISTS caused_by(detected_at string)",
    "CREATE EDGE IF NOT EXISTS resolved_by(applied_at string)",
    "CREATE EDGE IF NOT EXISTS owns(since string)",
    "CREATE EDGE IF NOT EXISTS monitors(since string)",
]

IT_OPS_INDEXES = [
    "CREATE TAG INDEX IF NOT EXISTS idx_service_name ON Service(name)",
    "CREATE TAG INDEX IF NOT EXISTS idx_database_name ON Database(name)",
    "CREATE TAG INDEX IF NOT EXISTS idx_incident_id ON Incident(id)",
]


def connect():
    config = Config()
    config.max_connection_pool_size = 10
    pool = ConnectionPool()
    # 等待 NebulaGraph 就绪
    for i in range(30):
        try:
            pool.init([(NEBULA_HOST, NEBULA_PORT)], config)
            session = pool.get_session(NEBULA_USER, NEBULA_PASSWORD)
            resp = session.execute("SHOW SPACES")
            if resp.is_succeeded():
                print("NebulaGraph ready")
                return pool, session
            session.release()
        except Exception as e:
            print(f"Waiting for NebulaGraph... ({i+1}/30) - {e}")
            time.sleep(2)
    raise RuntimeError("NebulaGraph not available after 60 seconds")


def init_space(session, space_name: str):
    """创建图空间并初始化 Schema"""
    # 检查空间是否存在
    resp = session.execute(f"DESCRIBE SPACE {space_name}")
    if resp.is_succeeded():
        print(f"Space '{space_name}' already exists, skipping")
        return

    # 创建图空间
    resp = session.execute(
        f"CREATE SPACE IF NOT EXISTS {space_name}(vid_type=FIXED_STRING(256))"
    )
    if not resp.is_succeeded():
        print(f"Failed to create space '{space_name}': {resp.error_msg()}")
        return

    print(f"Space '{space_name}' created")

    # 等待 space 就绪
    time.sleep(3)
    session.execute(f"USE {space_name}")

    # 创建 Tag
    for tag_sql in IT_OPS_TAGS:
        resp = session.execute(tag_sql)
        status = "OK" if resp.is_succeeded() else resp.error_msg()
        print(f"  Tag: {status}")

    # 创建 Edge
    for edge_sql in IT_OPS_EDGES:
        resp = session.execute(edge_sql)
        status = "OK" if resp.is_succeeded() else resp.error_msg()
        print(f"  Edge: {status}")

    # 创建索引
    for idx_sql in IT_OPS_INDEXES:
        resp = session.execute(idx_sql)
        status = "OK" if resp.is_succeeded() else resp.error_msg()
        print(f"  Index: {status}")

    print(f"Space '{space_name}' initialized successfully")


def main():
    pool, session = connect()

    # 为每个项目创建独立的图空间
    spaces = ["knowledge_graph_default", "knowledge_graph_ops_project_001",
              "knowledge_graph_finance_project_001", "knowledge_graph_cs_project_001"]

    for space_name in spaces:
        init_space(session, space_name)

    session.release()
    pool.close()
    print("NebulaGraph initialization complete")


if __name__ == "__main__":
    main()
