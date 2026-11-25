"use strict";

const $ = (sel, el = document) => el.querySelector(sel);
const GROUPS = [
  ["docs", "Docs @ release"],
  ["threads", "Past issues & discussions"],
  ["release_notes", "Release notes"],
];
const EXAMPLES = [
  { q: "AttributeError: 'PosixPath' object has no attribute 'startswith' when loading a model", v: "0.8.5" },
  { q: "How do I limit how much GPU memory vLLM uses?", v: "" },
  { q: "Why does Qwen2.5-VL crash with --enforce-eager?", v: "0.9.0" },
  { q: "The vLLM docs site loads slowly", v: "" },
];
const state = { status: null, recorded: {}, recRun: null, recItems: [], recSel: null, results: null };

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}
function h(tag, attrs = {}, html = "") {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    el.setAttribute(k, v === true ? "" : v);
  }
  el.innerHTML = html;
  return el;
}
const pct = (x) => (x === null || x === undefined ? "–" : x.toFixed(2));

/* ---------- a small, safe markdown renderer (escape first, then format) ---------- */
function inline(s) {
  let out = esc(s);
  const codes = [];
  out = out.replace(/`([^`]+)`/g, (_, c) => { codes.push(c); return `\u0000${codes.length - 1}\u0000`; });
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/(?<!\w)\[(\d+(?:\s*[-–,]\s*\d+)*)\]/g, (m, inner) => {
    const nums = [];
    for (const part of inner.split(/\s*,\s*/)) {
      const b = part.split(/\s*[-–]\s*/).map(Number);
      const lo = b[0], hi = b[b.length - 1];
      if (hi - lo >= 0 && hi - lo < 20) for (let n = lo; n <= hi; n++) nums.push(n);
      else nums.push(lo, hi);
    }
    return nums.map((n) => `<a class="cite" href="#src-${n}" data-n="${n}">${n}</a>`).join("");
  });
  out = out.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[+i]}</code>`);
  return out;
}
function markdown(text) {
  const parts = String(text).split(/```[^\n]*\n?/);
  let html = "";
  parts.forEach((part, i) => {
    if (i % 2 === 1) { html += `<pre><code>${esc(part.replace(/\n$/, ""))}</code></pre>`; return; }
    const blocks = part.split(/\n{2,}/);
    for (const block of blocks) {
      const lines = block.split("\n").filter((l) => l.trim() !== "");
      if (!lines.length) continue;
      if (lines.every((l) => /^\s*([-*]|\d+\.)\s+/.test(l))) {
        const ordered = /^\s*\d+\./.test(lines[0]);
        html += `<${ordered ? "ol" : "ul"}>` + lines.map((l) => `<li>${inline(l.replace(/^\s*([-*]|\d+\.)\s+/, ""))}</li>`).join("") + `</${ordered ? "ol" : "ul"}>`;
      } else if (lines.some((l) => /^\s*([-*]|\d+\.)\s+/.test(l))) {
        // a lead-in line followed by a list
        let buf = [], list = [];
        const flush = () => { if (buf.length) html += `<p>${buf.map(inline).join("<br>")}</p>`; buf = []; };
        const flushList = () => { if (list.length) html += "<ul>" + list.map((l) => `<li>${inline(l)}</li>`).join("") + "</ul>"; list = []; };
        for (const l of lines) {
          if (/^\s*([-*]|\d+\.)\s+/.test(l)) { flush(); list.push(l.replace(/^\s*([-*]|\d+\.)\s+/, "")); }
          else { flushList(); buf.push(l); }
        }
        flush(); flushList();
      } else {
        html += `<p>${lines.map((l) => inline(l.replace(/^#+\s*/, ""))).join("<br>")}</p>`;
      }
    }
  });
  return html;
}

/* ---------- tabs ---------- */
function showTab(name) {
  for (const b of document.querySelectorAll(".tabs button")) b.setAttribute("aria-selected", String(b.dataset.tab === name));
  for (const s of document.querySelectorAll(".tab")) s.hidden = s.id !== `tab-${name}`;
  if (name === "recorded" && !state.recRun) initRecorded();
  if (name === "results" && !state.results) loadResults();
  try { localStorage.setItem("vllm-rag-tab", name); } catch (e) { /* storage may be off */ }
}
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));

/* ---------- status ---------- */
async function loadStatus() {
  const r = await fetch("/api/status");
  const s = await r.json();
  state.status = s;
  const line = $("#status-line");
  const bits = [];
  if (s.index.ready) {
    const docs = s.docs_versions || [];
    const rel = s.release_versions || [];
    bits.push(`<span class="dot on"></span>Index ready: docs for ${docs.length} releases (${esc(docs[docs.length - 1])}–${esc(docs[0])}), ${rel.length} release notes` +
      (s.corpus && s.corpus.snapshot_date ? `, snapshot ${esc(s.corpus.snapshot_date)}` : ""));
  } else {
    bits.push(`<span class="dot off"></span>No index: ${esc(s.index.error)}`);
  }
  bits.push(s.llm.available
    ? `answers by <b>${esc(s.llm.model)}</b>${s.llm.selector ? ` with ${esc(s.llm.selector)} choosing sources` : ""}`
    : `answers off`);
  line.innerHTML = bits.join(" · ");

  const dl = $("#versions");
  const docs = new Set(s.docs_versions || []);
  dl.innerHTML = (s.release_versions || []).map((v) => `<option value="${esc(v)}">${docs.has(v) ? "docs + release notes" : "release notes"}</option>`).join("");

  const toggle = $("#use-llm");
  if (!s.llm.available) {
    toggle.checked = false;
    toggle.disabled = true;
    $("#llm-toggle").classList.add("disabled");
    $("#llm-toggle-text").textContent = "Generate an answer (needs an LLM)";
    const note = $("#llm-note");
    note.hidden = false;
    const keyHint = /ANTHROPIC_API_KEY/.test(s.llm.reason || "")
      ? ` Set <code>ANTHROPIC_API_KEY</code> (in the environment or the repo's <code>.env</code>) and restart <code>vllm-rag serve</code> to stream answers.`
      : "";
    note.innerHTML = `${esc(s.llm.reason || "No LLM configured.")}${keyHint} ` +
      `Meanwhile, <a href="#" data-goto="recorded">Recorded examples</a> shows full answers replayed from the evals.`;
  } else {
    $("#llm-toggle-text").textContent = `Generate an answer with ${s.llm.model} (uses the API)`;
  }
  if (!s.index.ready) $("#ask-btn").disabled = true;
}
document.addEventListener("click", (e) => {
  const g = e.target.closest("[data-goto]");
  if (g) { e.preventDefault(); showTab(g.dataset.goto); }
  const c = e.target.closest("a.cite");
  if (c) {
    e.preventDefault();
    const scope = c.closest(".tab");
    const el = scope && scope.querySelector(`[data-src="${c.dataset.n}"]`);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
      el.classList.add("flash");
      setTimeout(() => el.classList.remove("flash"), 1200);
    }
  }
});

/* ---------- sources ---------- */
function sourceCard(s, userVersion) {
  const badges = [];
  if (s.cited) badges.push(`<span class="badge cited">cited</span>`);
  if (s.type === "docs" && s.version_span) badges.push(`<span class="badge v">docs ${esc(s.version_span)}</span>`);
  if (s.type === "release_notes" && s.versions.length) badges.push(`<span class="badge v">v${esc(s.versions[0])}</span>`);
  if ((s.type === "issue" || s.type === "discussion") && s.versions.length) badges.push(`<span class="badge v">reported on ${esc(s.versions.slice(0, 3).join(", "))}</span>`);
  if (s.fixed_in && s.fixed_in.length) {
    const rel = s.fixed_in.map((v) => "v" + v).join(", ");
    if (s.fix_status === "upgrade") badges.push(`<span class="badge fix-upgrade" title="The fix shipped after ${esc(userVersion)}">fixed in ${esc(rel)}: upgrade</span>`);
    else if (s.fix_status === "included") badges.push(`<span class="badge fix-included" title="Your version already includes the fix">fixed in ${esc(rel)} (you have it)</span>`);
    else badges.push(`<span class="badge fix">fixed in ${esc(rel)}</span>`);
  }
  if (s.score !== null && s.score !== undefined) badges.push(`<span class="badge" title="BM25 score in its own source list">score ${s.score.toFixed(1)}</span>`);
  if (s.type === "discussion") badges.push(`<span class="badge">discussion</span>`);
  const excerpt = s.text
    ? `<details><summary>${s.type === "release_notes" ? "Best-matching bullets" : "Excerpt the model sees"}</summary><pre class="excerpt">${esc(s.text)}</pre></details>`
    : "";
  return h("div", { class: `src card${s.cited ? " cited" : ""}`, id: null, "data-src": s.n },
    `<div class="src-top"><span class="num">${s.n}</span><a class="title" href="${esc(s.url || "#")}" target="_blank" rel="noopener">${esc(s.title)}</a></div>` +
    `<div class="badges">${badges.join("")}</div>${excerpt}`);
}
function renderSources(container, sources, userVersion) {
  container.innerHTML = "";
  for (const [g, label] of GROUPS) {
    const col = h("div", { class: `group ${g}` }, `<h3><span class="sw"></span>${label}</h3>`);
    const items = sources.filter((s) => s.group === g);
    if (!items.length) col.appendChild(h("div", { class: "empty" }, "None"));
    items.forEach((s) => col.appendChild(sourceCard(s, userVersion)));
    container.appendChild(col);
  }
}

/* ---------- ask (Server-Sent Events over a POST) ---------- */
let current = null;
async function ask(question, version, useLlm) {
  if (current) current.abort();
  const ctrl = new AbortController();
  current = ctrl;
  const btn = $("#ask-btn");
  btn.disabled = true;
  btn.textContent = "Searching…";
  $("#ask-out").hidden = false;
  $("#version-note").textContent = "";
  $("#sources").innerHTML = "";
  $("#sources-stage").textContent = "retrieving…";
  $("#timings").textContent = "";
  const ans = $("#answer");
  ans.hidden = !useLlm;
  ans.classList.remove("declined");
  const body = $("#answer-body");
  body.className = "md thinking";
  body.textContent = useLlm ? "Choosing sources…" : "";
  setPill("Waiting", "live");
  $("#answer-meta").textContent = "";

  let text = "", raf = 0, userVersion = version;
  const paint = () => { raf = 0; body.className = "md"; body.innerHTML = markdown(text) + '<span class="caret"></span>'; };
  const handlers = {
    sources(d) {
      userVersion = d.version;
      $("#version-note").textContent = d.version_note;
      renderSources($("#sources"), d.sources, d.version);
      $("#sources-stage").textContent = d.stage === "selected"
        ? `the ${d.sources.length} sources the answer model reads, after LLM source selection`
        : d.llm ? `retrieved by BM25 in ${d.ms} ms; the selector is now choosing from a deeper pool…` : `retrieved by BM25 in ${d.ms} ms (retrieval only, no LLM)`;
      if (d.stage === "selected") { body.textContent = "Thinking…"; setPill("Thinking", "live"); }
      btn.textContent = useLlm ? "Answering…" : "Ask";
    },
    reset() { text = ""; },
    token(d) {
      if (!text) setPill("Streaming", "live");
      text += d.text;
      if (!raf) raf = requestAnimationFrame(paint);
    },
    answer(d) {
      if (raf) cancelAnimationFrame(raf);
      renderAnswer(d, body);
      renderSources($("#sources"), d.sources, d.version);
      $("#sources-stage").textContent = `${d.citations.length} of ${d.sources.length} cited`;
      const m = d.llm || {};
      $("#answer-meta").textContent = [m.model && `${m.model}${d.selector ? ` · sources chosen by ${d.selector}` : ""}`, m.cached ? "served from the response cache (asked before)" : m.seconds ? `${m.seconds}s` : null].filter(Boolean).join(" · ");
    },
    error(d) {
      if (!$("#ask-out").hidden) {
        ans.hidden = false;
        body.className = "md";
        body.innerHTML = `<div class="declined-box"><b>Error.</b> ${esc(d.message)}</div>`;
        setPill("Error", "bad");
      }
    },
    done(d) {
      const t = d.timings || {};
      const parts = [];
      if (t.sources_ms != null) parts.push(`sources ${t.sources_ms} ms`);
      if (t.selected_ms != null) parts.push(`selected sources ${(t.selected_ms / 1000).toFixed(1)} s`);
      if (t.first_token_ms != null) parts.push(`first token ${(t.first_token_ms / 1000).toFixed(1)} s`);
      if (t.total_ms != null) parts.push(`total ${(t.total_ms / 1000).toFixed(1)} s`);
      $("#timings").textContent = parts.join(" · ");
    },
  };
  try {
    const r = await fetch("/api/ask", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, version, use_llm: useLlm }), signal: ctrl.signal,
    });
    if (!r.ok || !r.body) {
      const err = await r.json().catch(() => ({ error: r.statusText }));
      handlers.error({ message: err.error || r.statusText });
      return;
    }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const raw = buf.slice(0, i);
        buf = buf.slice(i + 2);
        let ev = "message", data = "";
        for (const line of raw.split("\n")) {
          if (line.startsWith("event: ")) ev = line.slice(7);
          else if (line.startsWith("data: ")) data += line.slice(6);
        }
        if (handlers[ev]) handlers[ev](JSON.parse(data || "{}"));
      }
    }
  } catch (e) {
    if (e.name !== "AbortError") handlers.error({ message: String(e) });
  } finally {
    if (current === ctrl) { current = null; btn.disabled = false; btn.textContent = "Ask"; }
  }
}
function setPill(text, cls) {
  const p = $("#answer-state");
  p.textContent = text;
  p.className = `pill ${cls || ""}`;
}
function renderAnswer(d, body) {
  const ans = body.closest(".answer");
  body.className = "md";
  if (d.abstained) {
    ans && ans.classList.add("declined");
    const reason = String(d.text || "").replace(/^\W*INSUFFICIENT_CONTEXT:?\s*/m, "");
    body.innerHTML = `<div class="declined-box"><b>Declined:</b> the sources don't contain an answer. ${inline(reason)}</div>`;
    if (body.id === "answer-body") setPill("Declined", "warn");
  } else {
    body.innerHTML = markdown(d.text || "");
    if (body.id === "answer-body") setPill(d.invalid_citations && d.invalid_citations.length ? "Answered (invalid citations)" : "Answered", "ok");
  }
}

$("#ask-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("#question").value.trim();
  if (!q) return;
  ask(q, $("#version").value.trim(), $("#use-llm").checked);
});
$("#question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) $("#ask-form").requestSubmit();
});
for (const ex of EXAMPLES) {
  const b = h("button", { type: "button", class: "chip", title: ex.q }, esc(ex.q) + (ex.v ? ` <span class="muted">· ${esc(ex.v)}</span>` : ""));
  b.addEventListener("click", () => {
    $("#question").value = ex.q;
    $("#version").value = ex.v;
    if (!$("#ask-btn").disabled) $("#ask-form").requestSubmit();
  });
  $("#examples").appendChild(b);
}

/* ---------- recorded examples ---------- */
const VERDICT = {
  correct: ["Correct", "ok"], partial: ["Partial", "warn"], incorrect: ["Incorrect", "bad"],
  abstained: ["Declined an answerable question", "warn"],
  declined_ok: ["Correctly declined (not answerable)", "ok"],
  answered_unanswerable: ["Answered an unanswerable question", "bad"],
};
async function initRecorded() {
  const runs = (state.status && state.status.recorded) || [];
  const sel = $("#rec-run");
  sel.innerHTML = runs.map((r) => `<option value="${esc(r.name)}">${esc(r.label)}${r.available ? "" : " (not built)"}</option>`).join("");
  const first = runs.find((r) => r.available) || runs[0];
  if (first) { sel.value = first.name; await loadRun(first.name); }
}
$("#rec-run").addEventListener("change", (e) => loadRun(e.target.value));
$("#rec-filter").addEventListener("input", renderRecList);
$("#rec-verdict").addEventListener("change", renderRecList);
async function loadRun(name) {
  state.recRun = name;
  const d = await (await fetch(`/api/recorded?run=${encodeURIComponent(name)}`)).json();
  const missing = $("#rec-missing");
  if (!d.available) {
    missing.hidden = false;
    $("#rec-layout").hidden = true;
    missing.innerHTML = `This run's recorded answers aren't built yet. They are rebuilt offline (no API key) from the committed model responses by <code>OFFLINE=1 scripts/reproduce.sh</code>, after the corpus and index exist. See the README's Web UI section.`;
    $("#rec-count").textContent = "";
    return;
  }
  missing.hidden = true;
  $("#rec-layout").hidden = false;
  state.recItems = d.items;
  // a good first impression: the README's example if present, else the first correct answer
  const pick = d.items.find((i) => i.id === "labelled:issue:19173") || d.items.find((i) => i.verdict === "correct") || d.items[0];
  renderRecList();
  if (pick) selectRec(pick.id);
}
function renderRecList() {
  const f = $("#rec-filter").value.trim().toLowerCase();
  const v = $("#rec-verdict").value;
  const items = state.recItems.filter((i) => (!v || i.verdict === v) && (!f || i.title.toLowerCase().includes(f) || i.id.includes(f)));
  $("#rec-count").textContent = `${items.length} of ${state.recItems.length}`;
  const ul = $("#rec-list");
  ul.innerHTML = "";
  for (const i of items) {
    const li = h("li", { "data-id": i.id, "aria-selected": String(i.id === state.recSel), title: VERDICT[i.verdict] ? VERDICT[i.verdict][0] : "" },
      `<span class="vd ${esc(i.verdict || "")}"></span><span class="t">${esc(i.title)}</span>`);
    li.addEventListener("click", () => selectRec(i.id));
    ul.appendChild(li);
  }
}
async function selectRec(id) {
  state.recSel = id;
  for (const li of document.querySelectorAll("#rec-list li")) li.setAttribute("aria-selected", String(li.dataset.id === id));
  const d = await (await fetch(`/api/recorded/item?run=${encodeURIComponent(state.recRun)}&id=${encodeURIComponent(id)}`)).json();
  const box = $("#rec-detail");
  const q = d.question || "";
  const title = q.split("\n")[0];
  const rest = q.slice(title.length).trim();
  const num = id.split(":").pop();
  const v = VERDICT[d.verdict] || ["Not judged", ""];
  box.innerHTML = "";
  box.appendChild(h("div", { class: "rec-q card" },
    `<h2>${esc(title)}</h2><div class="badges">` +
    (d.issue_url ? `<a class="badge" href="${esc(d.issue_url)}" target="_blank" rel="noopener">issue #${esc(num)}</a>` : "") +
    `<span class="badge v">user on ${esc(d.version || "unknown version")}</span>` +
    `<span class="badge">${d.answerable ? "answerable from the corpus" : "not answerable from the corpus"}</span></div>` +
    (rest ? `<details><summary class="muted">Full question as asked</summary><pre>${esc(rest)}</pre></details>` : "")));
  const ans = h("article", { class: `answer card${d.answer.abstained ? " declined" : ""}` },
    `<div class="answer-head"><h2>Recorded answer</h2><span class="pill ${v[1]}">${d.judge ? "Judge: " : ""}${esc(v[0])}</span></div><div class="md"></div>` +
    `<div class="meta-line">${esc(d.answer.model || "")}${d.answer.selector ? ` · sources chosen by ${esc(d.answer.selector)}` : ""} · replayed from the recorded eval run</div>`);
  box.appendChild(ans);
  renderAnswer(d.answer, $(".md", ans));
  if (d.judge || d.gold_answer) {
    box.appendChild(h("div", { class: "judge card" },
      (d.gold_answer ? `<div class="gold"><b>Gold answer (label):</b> ${esc(d.gold_answer)}</div>` : "") +
      (d.judge && d.judge.reason ? `<div class="muted" style="margin-top:8px"><b>Judge (${esc(d.judge.model || "")}):</b> ${esc(d.judge.reason.replace(/^VERDICT:.*\n?/m, "").replace(/^REASON:\s*/m, ""))}</div>` : "")));
  }
  box.appendChild(h("div", { class: "sources-head" }, `<h2>Sources the model saw</h2><span class="muted">${d.answer.citations.length} of ${d.sources.length} cited</span>`));
  const groups = h("div", { class: "groups" });
  box.appendChild(groups);
  renderSources(groups, d.sources, d.version);
}

/* ---------- results ---------- */
function metricCell(m) {
  if (!m) return "<td>–</td>";
  const ci = m.ci95 ? `<span class="ci">[${pct(m.ci95[0])}, ${pct(m.ci95[1])}]</span>` : "";
  return `<td>${pct(m.mean)}${ci}<div class="bar"><i style="width:${Math.round(m.mean * 100)}%"></i></div></td>`;
}
const shortModel = (m) => String(m || "").replace(/^mlx-community\//, "").replace(/-Instruct-\d+-4bit$/, " (local, 4-bit)");
async function loadResults() {
  const d = await (await fetch("/api/results")).json();
  state.results = d;
  const out = $("#results");
  out.className = "results";
  const cols = [
    ["judge_score", "Judge score (answerable)"],
    ["gold_in_context", "Right source in context"],
    ["cited_gold", "Cited a right source"],
    ["abstained_unanswerable", "Declines unanswerable"],
    ["abstained_answerable", "Declines answerable (wrongly)"],
    ["version_hit", "Names the fix version"],
  ];
  let html = `<p class="lede">Every number below is read from the committed summaries in <code>reference/</code>, which <code>scripts/reproduce.sh</code> replays exactly with no model or API key. Means with paired-bootstrap 95% CIs.</p>`;
  for (const [set, title] of [["held-out", "Answers: 250 held-out GitHub issues (133 answerable)"], ["fresh", "Answers: fresh set, labelled before any answer ran (ANS-10b)"]]) {
    const rows = d.answers.filter((r) => r.set === set);
    if (!rows.length) continue;
    html += `<h2>${esc(title)}</h2><p class="src-file">from ${esc(rows[0].file.replace(/[^/]+$/, ""))}*_summary.json</p><div class="table-wrap card"><table><thead><tr><th>Run</th><th>Answer model</th>` +
      cols.map(([, l]) => `<th>${l}</th>`).join("") + `</tr></thead><tbody>`;
    for (const r of rows) {
      html += `<tr class="${/recommended/.test(r.label) ? "rec" : ""}"><td>${esc(r.label)}</td><td style="text-align:left" title="${esc(r.model || "")}">${esc(shortModel(r.model))}${r.selector ? `<span class="ci">+ ${esc(shortModel(r.selector))} selects</span>` : ""}</td>` +
        cols.map(([k]) => metricCell(r.metrics[k])).join("") + `</tr>`;
    }
    html += `</tbody></table></div>`;
  }
  if (d.retrieval) {
    const rows = d.retrieval.rows.slice().sort((a, b) => b["mrr@10"].mean - a["mrr@10"].mean);
    html += `<h2>Retrieval: held-out set (${d.retrieval.n} answerable questions)</h2><p class="src-file">from ${esc(d.retrieval.file)}</p><div class="table-wrap card"><table><thead><tr><th>Retriever | result lists</th><th>MRR@10</th><th>Recall@10</th></tr></thead><tbody>` +
      rows.map((r) => `<tr><td>${esc(r.setup.replace("|", " · ").replace("per_source+version", "per source + version filter").replace("per_source", "per source"))}</td>${metricCell(r["mrr@10"])}${metricCell(r["recall@10"])}</tr>`).join("") +
      `</tbody></table></div>`;
  }
  out.innerHTML = html;
}

/* ---------- boot ---------- */
loadStatus().catch((e) => { $("#status-line").textContent = `Server not reachable: ${e}`; }).finally(() => {
  let tab = "ask";
  try { tab = localStorage.getItem("vllm-rag-tab") || "ask"; } catch (e) { /* storage may be off */ }
  // links like /?q=...&v=...&tab=... (shareable; also used for the README screenshots)
  const params = new URLSearchParams(location.search);
  const hash = location.hash.replace("#", "");
  if (["ask", "recorded", "results"].includes(hash)) tab = hash;
  if (["ask", "recorded", "results"].includes(params.get("tab"))) tab = params.get("tab");
  if (params.get("q")) tab = "ask";
  showTab(tab);
  if (params.get("q")) {
    $("#question").value = params.get("q");
    $("#version").value = params.get("v") || "";
    if (params.get("llm") === "0") $("#use-llm").checked = false;
    if (!$("#ask-btn").disabled) $("#ask-form").requestSubmit();
  }
});
