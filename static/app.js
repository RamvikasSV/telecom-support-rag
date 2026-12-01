const state = {
  messages: [],
  isStreaming: false,
  samples: [],
};

const els = {
  sidebar: document.getElementById("sidebar"),
  backdrop: document.getElementById("sidebar-backdrop"),
  openSidebarBtn: document.getElementById("open-sidebar-btn"),
  closeSidebarBtn: document.getElementById("close-sidebar-btn"),
  kbStatus: document.getElementById("kb-status"),
  sampleList: document.getElementById("sample-list"),
  quickChips: document.getElementById("quick-chips"),
  clearBtn: document.getElementById("clear-btn"),
  messages: document.getElementById("messages"),
  emptyState: document.getElementById("empty-state"),
  form: document.getElementById("chat-form"),
  input: document.getElementById("question-input"),
  sendBtn: document.getElementById("send-btn"),
};

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderMarkdown(raw) {
  const escaped = escapeHtml(raw);
  const lines = escaped.split(/\r?\n/);
  const out = [];
  let listType = null;

  const closeList = () => {
    if (listType) {
      out.push(`</${listType}>`);
      listType = null;
    }
  };

  const formatInline = (str) =>
    str
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");

  for (const line of lines) {
    const bulletMatch = line.match(/^\s*[-*]\s+(.+)$/);
    const orderedMatch = line.match(/^\s*\d+[.)]\s+(.+)$/);

    if (bulletMatch) {
      if (listType !== "ul") {
        closeList();
        listType = "ul";
        out.push("<ul>");
      }
      out.push(`<li>${formatInline(bulletMatch[1])}</li>`);
    } else if (orderedMatch) {
      if (listType !== "ol") {
        closeList();
        listType = "ol";
        out.push("<ol>");
      }
      out.push(`<li>${formatInline(orderedMatch[1])}</li>`);
    } else {
      closeList();
      const trimmed = line.trim();
      if (!trimmed) {
        continue;
      }
      const headingMatch = trimmed.match(/^#{1,4}\s+(.+)$/);
      if (headingMatch) {
        out.push(`<p><strong>${formatInline(headingMatch[1])}</strong></p>`);
      } else {
        out.push(`<p>${formatInline(trimmed)}</p>`);
      }
    }
  }
  closeList();
  return out.join("") || "<p></p>";
}

function toggleSidebar(open) {
  els.sidebar.classList.toggle("open", open);
  els.backdrop.hidden = !open;
}

function setBusy(busy) {
  state.isStreaming = busy;
  els.sendBtn.disabled = busy;
  els.input.disabled = busy;
  document.querySelectorAll(".sample-btn, .chip-btn").forEach((btn) => {
    btn.disabled = busy;
  });
}

function scrollToBottom() {
  els.messages.scrollTop = els.messages.scrollHeight;
}

function createMessageElement(role, content = "") {
  if (els.emptyState) {
    els.emptyState.style.display = "none";
  }

  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  const avatar = document.createElement("div");
  avatar.className = "msg-avatar";
  avatar.textContent = role === "user" ? "🧑" : "📡";

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";

  const body = document.createElement("div");
  body.className = "msg-body";
  body.innerHTML = role === "user" ? `<p>${escapeHtml(content)}</p>` : renderMarkdown(content);

  bubble.appendChild(body);
  row.appendChild(avatar);
  row.appendChild(bubble);
  els.messages.appendChild(row);
  scrollToBottom();

  return { row, bubble, body };
}

function attachSources(bubble, sources) {
  if (!Array.isArray(sources) || sources.length === 0) return;

  const details = document.createElement("details");
  details.className = "sources-box";

  const summary = document.createElement("summary");
  summary.textContent = `View ${sources.length} retrieved knowledge sources`;
  details.appendChild(summary);

  const grid = document.createElement("div");
  grid.className = "sources-grid";

  for (const src of sources) {
    const card = document.createElement("div");
    card.className = "source-card";

    const tagClass =
      src.collection === "faq"
        ? "faq"
        : src.collection === "tickets"
        ? "ticket"
        : "guide";

    const metaParts = [];
    if (src.metadata?.faq_id) metaParts.push(`FAQ #${src.metadata.faq_id}`);
    if (src.metadata?.ticket_id) metaParts.push(`Ticket ${src.metadata.ticket_id}`);
    if (src.metadata?.page !== undefined) metaParts.push(`Page ${Number(src.metadata.page) + 1}`);
    if (src.metadata?.category) metaParts.push(src.metadata.category);
    if (typeof src.score === "number") metaParts.push(`score ${src.score.toFixed(2)}`);

    const head = document.createElement("div");
    head.className = "source-head";
    head.innerHTML = `
      <span class="source-tag ${tagClass}">${escapeHtml(src.source || src.collection)}</span>
      <span class="source-meta">${escapeHtml(metaParts.join(" · "))}</span>
    `;

    const snippet = document.createElement("p");
    snippet.className = "source-snippet";
    snippet.textContent = src.snippet || "";

    card.appendChild(head);
    card.appendChild(snippet);
    grid.appendChild(card);
  }

  details.appendChild(grid);
  bubble.appendChild(details);
}

async function sendQuestion(question) {
  const trimmed = question.trim();
  if (!trimmed || state.isStreaming) return;

  toggleSidebar(false);
  setBusy(true);
  els.input.value = "";

  const historySnapshot = state.messages.slice(-6);
  state.messages.push({ role: "user", content: trimmed });
  createMessageElement("user", trimmed);

  const assistantUi = createMessageElement("assistant", "");
  assistantUi.body.classList.add("typing-cursor");
  assistantUi.body.innerHTML = "<p>Searching knowledge base…</p>";

  let fullAnswer = "";
  let retrievedSources = [];

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: trimmed, history: historySnapshot }),
    });

    if (!resp.ok || !resp.body) {
      throw new Error(`Server returned HTTP ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const handleEventBlock = (block) => {
      const lines = block.split("\n");
      let eventName = "message";
      const dataLines = [];

      for (const line of lines) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }

      if (!dataLines.length) return;
      const payload = JSON.parse(dataLines.join("\n"));

      if (eventName === "sources") {
        retrievedSources = payload.sources || [];
      } else if (eventName === "token") {
        fullAnswer += payload.token || "";
        assistantUi.body.innerHTML = renderMarkdown(fullAnswer);
        scrollToBottom();
      } else if (eventName === "error") {
        throw new Error(payload.message || "Streaming error");
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let sepIndex;
      while ((sepIndex = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, sepIndex).trim();
        buffer = buffer.slice(sepIndex + 2);
        if (block) {
          handleEventBlock(block);
        }
      }
    }

    assistantUi.body.classList.remove("typing-cursor");
    if (!fullAnswer.trim()) {
      fullAnswer = "I couldn't generate an answer. Please call 611 or check the MyTelecom app.";
      assistantUi.body.innerHTML = renderMarkdown(fullAnswer);
    }
    attachSources(assistantUi.bubble, retrievedSources);
    state.messages.push({ role: "assistant", content: fullAnswer });
  } catch (err) {
    assistantUi.body.classList.remove("typing-cursor");
    assistantUi.body.innerHTML = `<p class="msg-error">${escapeHtml(err.message || "Request failed.")}</p>`;
  } finally {
    setBusy(false);
    els.input.focus();
    scrollToBottom();
  }
}

function clearConversation() {
  if (state.isStreaming) return;
  state.messages = [];
  els.messages.querySelectorAll(".msg-row").forEach((el) => el.remove());
  if (els.emptyState) {
    els.emptyState.style.display = "block";
  }
  toggleSidebar(false);
}

async function init() {
  try {
    const [healthResp, samplesResp] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/samples"),
    ]);

    if (healthResp.ok) {
      const h = await healthResp.json();
      const c = h.collections || {};
      els.kbStatus.innerHTML = `
        <span class="kb-pill"><strong>${c.faq || 0}</strong> FAQs</span>
        <span class="kb-pill"><strong>${c.tickets || 0}</strong> Tickets</span>
        <span class="kb-pill"><strong>${c.guides || 0}</strong> Guide chunks</span>
      `;
    }

    if (samplesResp.ok) {
      const s = await samplesResp.json();
      state.samples = s.samples || [];

      els.sampleList.innerHTML = "";
      state.samples.forEach((q) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-btn";
        btn.textContent = q;
        btn.addEventListener("click", () => sendQuestion(q));
        els.sampleList.appendChild(btn);
      });

      els.quickChips.innerHTML = "";
      state.samples.slice(0, 4).forEach((q) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "chip-btn";
        chip.textContent = q;
        chip.addEventListener("click", () => sendQuestion(q));
        els.quickChips.appendChild(chip);
      });
    }
  } catch {
    els.kbStatus.innerHTML = `<span class="kb-pill">Knowledge base ready</span>`;
  }
}

els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  sendQuestion(els.input.value);
});

els.clearBtn.addEventListener("click", clearConversation);
els.openSidebarBtn.addEventListener("click", () => toggleSidebar(true));
els.closeSidebarBtn.addEventListener("click", () => toggleSidebar(false));
els.backdrop.addEventListener("click", () => toggleSidebar(false));

init();
