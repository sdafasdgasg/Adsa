from openai import OpenAI
from typing import List, Dict, Optional, Generator
import uuid


class ChatSession:
    """
    单个用户会话
    负责维护 messages 历史
    """

    def __init__(self, system_prompt: str, session_id: str = None):

        # 会话ID
        self.session_id = session_id or str(uuid.uuid4())

        # 系统prompt
        self.system_prompt = system_prompt

        # 消息历史
        self.messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt}
        ]

        # 最大历史
        self.max_history = 20

    def add_user(self, content: str):

        if not content:
            return

        self.messages.append({
            "role": "user",
            "content": content
        })

        self._trim_history()

    def add_assistant(self, content: str):

        if not content:
            return

        self.messages.append({
            "role": "assistant",
            "content": content
        })

        self._trim_history()

    def add_system(self, content: str):

        if not content:
            return

        self.messages.append({
            "role": "system",
            "content": content
        })

    def _trim_history(self):
        """
        防止token爆炸
        保留 system + 最近对话
        """

        if len(self.messages) <= self.max_history:
            return

        system_msg = self.messages[0]

        history = self.messages[-self.max_history:]

        self.messages = [system_msg] + history


class QwenLLM:
    """
    LLM服务层

    支持：
    - session记忆
    - 流式输出
    - RAG context
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        system_prompt: str
    ):
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )

        self.model = model
        self.system_prompt = system_prompt

    def create_session(self) -> ChatSession:
        """
        创建新session
        """
        return ChatSession(self.system_prompt)

    def stream_chat(
        self,
        session: ChatSession,
        query: str,
        context: Optional[str] = None
    ) -> Generator[str, None, None]:

        # 注入RAG知识
        if context:
            session.add_system(
                f"以下是可参考的医学知识，如果相关请结合使用：\n{context}"
            )

        # 添加用户问题
        session.add_user(query)

        try:

            stream = self.client.chat.completions.create(
                model=self.model,
                messages=session.messages,
                stream=True,
                temperature=0.7
            )

            full_response = ""

            for chunk in stream:

                if not chunk.choices:
                    continue

                choice = chunk.choices[0]

                content = None

                if hasattr(choice, "delta") and choice.delta:
                    content = getattr(choice.delta, "content", None)

                if not content and hasattr(choice, "message") and choice.message:
                    content = getattr(choice.message, "content", None)

                if content:
                    full_response += content
                    yield content

            # 保存assistant回复
            session.add_assistant(full_response)

        except Exception as e:

            error_msg = f"\n[LLM ERROR]: {str(e)}"
            yield error_msg