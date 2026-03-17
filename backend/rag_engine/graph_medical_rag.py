import faiss
import numpy as np
import torch
from py2neo import Graph
from sentence_transformers import SentenceTransformer

# 医学 NLP 模块
from nlp.model_cws.medical_cws import medical_seg
from nlp.model_ner.medical_ner import medical_ner
from nlp.model_re import medical_re


class GraphMedicalRAG:
    """
    医学 GraphRAG 系统

    功能：
    1. CWS 分词
    2. NER 实体识别
    3. RE 关系抽取
    4. FAISS 向量检索
    5. Neo4j 图谱关联
    """

    def __init__(
        self,
        neo4j_uri="bolt://localhost:7687",
        neo4j_auth=("neo4j", "password"),
        faiss_index_path="neo4j_embeddings.index",
        ids_path="neo4j_ids.npy",
        model_name="shibing624/text2vec-base-chinese"
    ):

        # =============================
        # 1. Neo4j
        # =============================
        self.graph = Graph(neo4j_uri, auth=neo4j_auth)

        # =============================
        # 2. FAISS
        # =============================
        self.index = faiss.read_index(faiss_index_path)
        self.ids = np.load(ids_path)

        # =============================
        # 3. Embedding 模型
        # =============================
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.embedding_model = SentenceTransformer(
            model_name,
            device=self.device
        )

        # =============================
        # 4. NLP 模型加载
        # =============================

        print("加载 CWS...")
        self.cws = medical_seg()

        print("加载 NER...")
        self.ner = medical_ner()

        print("加载 RE...")
        medical_re.load_schema("nlp/model_re/predicate.json")
        self.re_model_s, self.re_model_po = medical_re.load_model()

        print(
            f"\nGraphMedicalRAG 初始化完成"
            f"\n设备: {self.device}"
            f"\n向量数: {self.index.ntotal}"
        )


    # ==========================================================
    # 纯向量检索（完全保留你的原始逻辑）
    # ==========================================================

    def vector_search(self, query_text, top_k=5):

        query_emb = self.embedding_model.encode(
            query_text,
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype(np.float32)

        query_emb = np.expand_dims(query_emb, axis=0)

        distances, indices = self.index.search(query_emb, top_k)

        top_ids = self.ids[indices[0]]
        top_scores = distances[0]

        results = []

        for node_id, score in zip(top_ids, top_scores):

            node_data = {
                "id": int(node_id),
                "score": float(score),
                "name": "未知节点",
                "relations": []
            }

            cypher = """
            MATCH (n)
            WHERE id(n) = $node_id
            OPTIONAL MATCH (n)-[r]->(m)
            RETURN n.name AS name, type(r) AS rel, m.name AS target
            """

            records = self.graph.run(
                cypher,
                node_id=int(node_id)
            ).data()

            if records:

                node_data["name"] = records[0]["name"]

                for rec in records:

                    if rec["rel"]:
                        node_data["relations"].append({
                            "type": rec["rel"],
                            "target": rec["target"]
                        })

            results.append(node_data)

        return results


    # ==========================================================
    # 医学理解层
    # ==========================================================

    def medical_ner(self, text):

        entities = self.ner.predict_sentence(text)

        return entities


    def medical_re(self, text):

        triples = medical_re.get_triples(
            text,
            self.re_model_s,
            self.re_model_po
        )

        return triples


    def medical_seg(self, text):

        return self.cws.predict_sentence(text)


    # ==========================================================
    # GraphRAG 主入口
    # ==========================================================

    def search(self, query, top_k=20):

        print("\n================ 查询信息 ================")
        print("原始问题:", query)

        # 分词
        seg = self.medical_seg(query)
        print("分词:", seg)

        # NER
        entities = self.medical_ner(query)
        print("识别实体:", entities)

        # RE
        triples = self.medical_re(query)
        print("关系:", triples)

        # 向量检索（保持原始逻辑）
        results = self.vector_search(query, top_k)

        return {
            "query": query,
            "seg": seg,
            "entities": entities,
            "triples": triples,
            "results": results
        }


# ==========================================================
# 测试代码
# ==========================================================

if __name__ == "__main__":

    rag = GraphMedicalRAG(
        neo4j_auth=("neo4j", "18090336269lin")
    )

    result = rag.search(
        "高血压不能吃什么药",
        top_k=20
    )

    print("\n================ 检索结果 ================\n")

    for i, r in enumerate(result["results"], 1):

        print(f"Rank {i}")
        print("节点:", r["name"])
        print("相似度:", r["score"])

        if r["relations"]:
            for rel in r["relations"]:
                print(f"关系: {rel['type']} -> {rel['target']}")
        else:
            print("关系: 无")

        print()
