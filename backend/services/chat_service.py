from typing import Generator

from services.llm import QwenLLM
from services.rag import RAGService
from services.memory import MemoryService


class ChatService:

    def __init__(
        self,
        llm: QwenLLM,
        rag: RAGService,
        memory: MemoryService
    ):
        self.llm = llm
        self.rag = rag
        self.memory = memory

        # session池
        self.sessions = {}

    def stream_chat(
        self,
        session_id: str,
        query: str
    ) -> Generator[str, None, None]:

        print("\n================ Chat 开始 ================")
        print("Session:", session_id)
        print("用户问题:", query)

        # 1 获取或创建 session
        if session_id not in self.sessions:
            self.sessions[session_id] = self.llm.create_session()

        session = self.sessions[session_id]

        # 2 RAG 检索
        print("\n========== RAG 检索 ==========")

        context = self.rag.retrieve(query)

        print("\n========== RAG Context ==========")
        print(context)

        # 3 LLM生成
        print("\n========== LLM生成 ==========\n")

        full_response = ""

        for chunk in self.llm.stream_chat(
            session=session,
            query=query,
            context=context
        ):
            full_response += chunk
            yield chunk

        # 4 存入memory（用于长期存储）
        print("\n========== 保存 Memory ==========")

        self.memory.save_turn(
            session_id,
            query,
            full_response
        )

        print("\n================ Chat 结束 ================")