// 全局 session_id（页面级记忆）
let sessionId = crypto.randomUUID();

function send() {
  const inputEl = document.getElementById("input");
  const outputEl = document.getElementById("output");

  const query = inputEl.value.trim();
  if (!query) return;

  inputEl.value = "";

  // 显示用户输入
  outputEl.textContent += `\n\n[你] ${query}\n[AI] `;

  fetch(`/chat/stream?q=${encodeURIComponent(query)}&session_id=${sessionId}`)
    .then(response => {
      if (!response.ok) {
        throw new Error("HTTP " + response.status);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");

      function readStream() {
        reader.read().then(({ done, value }) => {
          if (done) {
            outputEl.textContent += "\n";
            outputEl.scrollTop = outputEl.scrollHeight;
            return;
          }

          const chunk = decoder.decode(value, { stream: true });
          outputEl.textContent += chunk;

          // 自动滚动
          outputEl.scrollTop = outputEl.scrollHeight;

          readStream();
        }).catch(err => {
          console.error(err);
          outputEl.textContent += "\n[流读取失败]\n";
        });
      }

      readStream();
    })
    .catch(err => {
      console.error(err);
      outputEl.textContent += "\n[请求失败]\n";
    });
}

// 回车发送
document.getElementById("input").addEventListener("keydown", function(e) {
  if (e.key === "Enter") send();
});

// 新对话按钮
function newChat() {
  sessionId = crypto.randomUUID();
  const outputEl = document.getElementById("output");
  outputEl.textContent += "\n[系统] 已开启新对话\n";
  outputEl.scrollTop = outputEl.scrollHeight;
}
