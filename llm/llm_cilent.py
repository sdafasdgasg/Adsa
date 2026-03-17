from typing import Generator, List, Dict, Optional
from openai import OpenAI


class QwenLLM:
    """
    Qwen / DashScope LLM 客户端封装
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        default_model: str = "qwen3-0.6b",
        system_prompt: str = "You are a helpful assistant."
    ):
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        self.default_model = default_model
        self.system_prompt = system_prompt

    # ---------- 基础能力 ----------

    def _build_messages(
        self,
        user_prompt: str,
        context: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None
    ) -> List[Dict[str, str]]:
        """
        构造 messages，支持 RAG / 多轮对话
        """
        messages = [{"role": "system", "content": self.system_prompt}]

        if context:
            messages.append({
                "role": "system",
                "content": f"以下是可供参考的背景知识：\n{context}"
            })

        if history:
            messages.extend(history)

        messages.append({"role": "user", "content": user_prompt})
        return messages
    def chat(
        self,
        prompt: str,
        model: Optional[str] = None,
        context: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.7
    ) -> Dict:
        """
        普通对话（非流式）
        """
        messages = self._build_messages(prompt, context, history)

        response = self.client.chat.completions.create(
            model=model or self.default_model,
            messages=messages,
            temperature=temperature,
        )

        return {
            "content": response.choices[0].message.content,
            "usage": response.usage
        }
    def stream_chat(
        self,
        prompt: str,
        model: Optional[str] = None,
        context: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.7
    ) -> Generator[str, None, None]:
        """
        流式对话（生成器）
        """
        messages = self._build_messages(prompt, context, history)

        completion = self.client.chat.completions.create(
            model=model or self.default_model,
            messages=messages,
            temperature=temperature,
            stream=True,
            stream_options={"include_usage": True}
        )

        for chunk in completion:
            # 文本流
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

            # Token 统计（最后一帧）
            if hasattr(chunk, "usage") and chunk.usage:
                yield f"\n\n[USAGE]{chunk.usage}"
