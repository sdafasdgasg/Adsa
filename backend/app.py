from flask import Flask, send_from_directory
from routes.chat import chat_bp

app = Flask(__name__)
app.register_blueprint(chat_bp)


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


if __name__ == "__main__":
    app.run(debug=True)
