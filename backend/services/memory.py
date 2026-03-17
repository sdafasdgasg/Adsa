from typing import Dict, List


class MemoryService:
    """
    工业级 Memory 管理（带 LLM 压缩）

    结构：
    session_id -> {
        summary: str,
        recent: List[messages]
    }
    """

    def __init__(self, llm, max_recent_turns=3):

        self.llm = llm
        self.sessions: Dict[str, Dict] = {}
        self.max_recent_turns = max_recent_turns

    # ------------------------------------------------
    # 获取 session
    # ------------------------------------------------

    def get_session(self, session_id: str):

        if session_id not in self.sessions:

            self.sessions[session_id] = {
                "summary": "",
                "recent": []
            }

        return self.sessions[session_id]

    # ------------------------------------------------
    # 获取历史
    # ------------------------------------------------

    def get_history(self, session_id: str):

        session = self.get_session(session_id)

        history = []

        # summary 作为长期记忆
        if session["summary"]:

            history.append({
                "role": "system",
                "content": f"历史对话摘要：{session['summary']}"
            })

        history.extend(session["recent"])

        return history

    # ------------------------------------------------
    # 保存一轮对话
    # ------------------------------------------------

    def save_turn(self, session_id: str, user: str, assistant: str):

        session = self.get_session(session_id)

        session["recent"].append({
            "role": "user",
            "content": user
        })

        session["recent"].append({
            "role": "assistant",
            "content": assistant
        })

        print("\n========== Memory Debug ==========")
        print("当前 recent 条数:", len(session["recent"]))

        # 超过窗口 -> 压缩
        if len(session["recent"]) > self.max_recent_turns * 2:

            print("触发 Memory 压缩")
            self._summarize(session)

    # ------------------------------------------------
    # LLM 压缩历史
    # ------------------------------------------------

    def _summarize(self, session):

        """
        使用 LLM 压缩 recent 对话
        """

        print("\n========== Memory Summarize ==========")

        # 拼接 recent
        recent_text = ""

        for msg in session["recent"]:

            role = msg["role"]

            recent_text += f"{role}: {msg['content']}\n"

        prompt = (
            "请把下面的对话总结成简短摘要，保留关键医学信息、症状、结论：\n\n"
            f"{recent_text}"
        )

        # 创建临时 session（关键）
        temp_session = self.llm.create_session()

        full_summary = ""

        for chunk in self.llm.stream_chat(
                session=temp_session,
                query=prompt,
                context=None
        ):
            full_summary += chunk

        full_summary = full_summary.strip()

        print("生成摘要：", full_summary)

        # 追加 summary
        if session["summary"]:
            session["summary"] += "\n" + full_summary
        else:
            session["summary"] = full_summary

        # 清空 recent
        session["recent"] = []

        print("Memory 压缩完成")