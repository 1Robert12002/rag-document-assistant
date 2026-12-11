const $ = (id) => document.getElementById(id);
const history = [];
const selected = new Set();
let readOnly = false;

function esc(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch {}
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.status === 204 ? null : res.json();
}

// ---------------------------------------------------------------- documents
async function loadDocs() {
  const docs = await api("/api/documents");
  const ul = $("docs");
  ul.innerHTML = docs.length ? "" : '<li class="muted">No documents yet.</li>';
  for (const d of docs) {
    const li = document.createElement("li");
    li.innerHTML = `
      <input type="checkbox" ${selected.has(d.id) ? "checked" : ""} aria-label="Search only this document">
      <span class="name" title="${esc(d.filename)}">${esc(d.filename)}</span>
      <span class="muted small">${d.pages} p.</span>
      ${readOnly ? "" : `<button title="Delete" aria-label="Delete ${esc(d.filename)}">×</button>`}`;
    li.querySelector("input").onchange = (e) => e.target.checked ? selected.add(d.id) : selected.delete(d.id);
    const del = li.querySelector("button");
    if (del) del.onclick = async () => {
      if (!confirm(`Delete ${d.filename}?`)) return;
      await api(`/api/documents/${d.id}`, { method: "DELETE" });
      selected.delete(d.id);
      loadDocs();
    };
    ul.appendChild(li);
  }
}

async function upload(files) {
  for (const file of files) {
    $("upload-status").textContent = `Indexing ${file.name}…`;
    const body = new FormData();
    body.append("file", file);
    try {
      const d = await api("/api/documents", { method: "POST", body });
      $("upload-status").textContent = `Indexed ${d.filename}: ${d.pages} pages, ${d.chunks} chunks.`;
    } catch (e) {
      $("upload-status").textContent = `${file.name}: ${e.message}`;
    }
    await loadDocs();
  }
}

$("file").onchange = (e) => upload(e.target.files);
const drop = $("drop");
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); upload(e.dataTransfer.files); };

// --------------------------------------------------------------------- chat
function addMessage(role, html) {
  $("empty")?.remove();
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.innerHTML = `<div class="bubble">${html}</div>`;
  $("messages").appendChild(div);
  div.scrollIntoView({ behavior: "smooth", block: "end" });
  return div;
}

function renderAnswer(data) {
  const byId = Object.fromEntries(data.sources.map((s) => [s.id, s]));
  const text = esc(data.answer).replace(/\[(\d+)\]/g, (m, n) => {
    const s = byId[n];
    return s ? `<span class="cite" title="${esc(s.filename)}, page ${s.page}">${esc(s.filename)} p.${s.page}</span>` : m;
  });
  const sources = data.citations.map((s) =>
    `<div class="source"><b>${esc(s.filename)} · page ${s.page}</b><br>${esc(s.snippet)}</div>`).join("");
  return text + (sources ? `<div class="sources">${sources}</div>` : "");
}

$("ask").onsubmit = async (e) => {
  e.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  $("question").value = "";
  $("send").disabled = true;
  addMessage("user", esc(question));
  const pending = addMessage("assistant", '<span class="typing">Searching the documents…</span>');
  try {
    const data = await api("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        history: history.slice(-6),
        document_ids: selected.size ? [...selected] : null,
      }),
    });
    pending.querySelector(".bubble").innerHTML = renderAnswer(data);
    history.push({ role: "user", content: question }, { role: "assistant", content: data.answer });
  } catch (err) {
    pending.classList.add("error");
    pending.querySelector(".bubble").textContent = err.message;
  } finally {
    $("send").disabled = false;
    $("question").focus();
  }
};

$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("ask").requestSubmit(); }
});

api("/api/health")
  .then((h) => {
    $("llm").textContent = h.llm;
    readOnly = h.read_only;
    if (readOnly) {
      $("drop").hidden = true;
      $("upload-status").textContent =
        "Public demo: uploads are off. Ask about the sample TX-200 manual, or run the app locally to use your own PDFs.";
    }
  })
  .catch(() => ($("llm").textContent = "offline"))
  .finally(loadDocs);
