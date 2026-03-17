from py2neo import Graph
import torch
import numpy as np
from tqdm import tqdm

# ========= 配置 =========
BATCH_SIZE = 2048   # 3060 非常安全，可调到 4096
NEO4J_URI = "bolt://localhost:7687"
NEO4J_AUTH = ("neo4j", "18090336269lin")

# ========= 设备检查 =========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if device.type != "cuda":
    raise RuntimeError("❌ CUDA 不可用，这个脚本就是为 GPU 写的")

# ========= 连接 Neo4j =========
graph = Graph(NEO4J_URI, auth=NEO4J_AUTH)

# ========= 读取所有 embedding =========
records = graph.run("""
MATCH (n)
WHERE n.embedding IS NOT NULL
RETURN id(n) AS id, n.embedding AS embedding
""").data()

print(f"需要归一化 {len(records)} 个向量")

# ========= 批量处理 =========
for i in tqdm(range(0, len(records), BATCH_SIZE), desc="GPU 归一化"):
    batch = records[i:i + BATCH_SIZE]

    ids = [r["id"] for r in batch]
    vectors = [r["embedding"] for r in batch]

    # → GPU
    x = torch.tensor(vectors, dtype=torch.float32, device=device)

    # L2 norm
    norms = torch.norm(x, dim=1, keepdim=True)
    norms = torch.where(norms == 0, torch.ones_like(norms), norms)
    x = x / norms

    # → CPU
    x = x.cpu().tolist()

    # ========= 批量写回 Neo4j =========
    graph.run("""
    UNWIND $rows AS row
    MATCH (n)
    WHERE id(n) = row.id
    SET n.embedding = row.embedding
    """, rows=[
        {"id": id_, "embedding": emb}
        for id_, emb in zip(ids, x)
    ])

print("✅ 所有向量已在 GPU 上完成归一化")
