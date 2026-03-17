from rag_engine.graph_medical_rag import GraphMedicalRAG

class RAGService:
    """
    医学 GraphRAG 检索服务
    """

    def __init__(self):
        self.engine = GraphMedicalRAG(
            neo4j_auth=("neo4j", "18090336269lin")
        )

    def retrieve(self, query: str) -> str:

        print("\n===== RAG 检索开始 =====")
        print("用户问题:", query)

        # 1. 调用 GraphMedicalRAG 检索
        result = self.engine.search(query, top_k=5)

        print("\n检索到的原始节点和相似度：")
        for i, r in enumerate(result["results"], 1):
            print(f"Rank {i}: 节点={r['name']}, 相似度={r['score']}")
            if r["relations"]:
                for rel in r["relations"]:
                    print(f"  关系: {rel['type']} -> {rel['target']}")
            else:
                print("  关系: 无")

        # 2. 构造最终给 LLM 的 context
        context_parts = []
        for r in result["results"]:
            node = r["name"]
            context_parts.append(f"疾病或药物：{node}")
            for rel in r["relations"]:
                context_parts.append(f"{node} {rel['type']} {rel['target']}")

        context = "\n".join(context_parts)

        print("\n===== 最终传给 LLM 的 context =====")
        print(context)
        print("===== RAG 检索结束 =====\n")

        return context