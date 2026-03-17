from flask import Blueprint, request, Response, stream_with_context
from services.init_services import chat_service

chat_bp = Blueprint("chat", __name__)


@chat_bp.route("/chat/stream")
def chat_stream():

    query = request.args.get("q", "").strip()
    session_id = request.args.get("session_id", "default")

    if not query:
        return "Empty query", 400

    def generate():

        for chunk in chat_service.stream_chat(
            session_id=session_id,
            query=query
        ):
            yield chunk

    return Response(
        stream_with_context(generate()),
        mimetype="text/plain; charset=utf-8"
    )
