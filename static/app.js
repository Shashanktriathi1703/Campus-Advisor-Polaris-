const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else node.setAttribute(k, v);
  }
  for (const child of children.flat()) {
    if (child != null) node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}

function svgEl(tag, attrs = {}, text) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text != null) node.textContent = text;
  return node;
}

const SCENARIOS = [
  { q: "What are the prerequisites and schedule for CS301 Machine Learning?", cat: "academic" },
  { q: "Who teaches DS310 Deep Learning and what is the minimum CGPA?", cat: "academic" },
  { q: "What is the B.Tech tuition fee and merit scholarship policy?", cat: "fee" },
  { q: "What is the refund policy if I withdraw after 15 days?", cat: "fee" },
  { q: "What is the B.Tech tuition fee for Aarav Mehta after his scholarship?", cat: "fee" },
  { q: "Hello! What can you help me with?", cat: "general" },
  { q: "Who will win the cricket match tonight?", cat: "general" },
];

const GRAPH_NODES = {
  classifier: { x: 130, y: 110, title: "classifier_node", sub: "Intent router" },
  academic_rag: { x: 430, y: 42, title: "academic_rag_node", sub: "courses + students" },
  fee_rag: { x: 430, y: 110, title: "fee_rag_node", sub: "fees + scholarships" },
  general: { x: 430, y: 178, title: "general_node", sub: "campus overview" },
  response: { x: 730, y: 110, title: "response_node", sub: "faithfulness check" },
};

const GRAPH_EDGES = [
  ["classifier", "academic_rag"],
  ["classifier", "fee_rag"],
  ["classifier", "general"],
  ["academic_rag", "response"],
  ["fee_rag", "response"],
  ["general", "response"],
];

function renderScenarios() {
  $("scenarios").replaceChildren(
    ...SCENARIOS.map((sc) => {
      const btn = el(
        "button",
        { type: "button", class: "chip-btn" },
        el("span", { class: `dot ${sc.cat}` }),
        sc.q
      );
      btn.addEventListener("click", () => {
        $("question").value = sc.q;
        askQuestion(sc.q);
      });
      return btn;
    })
  );
}

function drawGraph(routeTaken = [], category = "") {
  const svg = $("graph-svg");
  svg.replaceChildren();
  const visitedSet = new Set(routeTaken);

  // Draw base edges
  for (const [fromId, toId] of GRAPH_EDGES) {
    const a = GRAPH_NODES[fromId];
    const b = GRAPH_NODES[toId];
    const d = `M ${a.x + 76} ${a.y} C ${a.x + 145} ${a.y}, ${b.x - 145} ${b.y}, ${b.x - 76} ${b.y}`;
    const isActive = visitedSet.has(fromId) && visitedSet.has(toId);
    svg.append(svgEl("path", { class: isActive ? "edge-active" : "edge-base", d }));
  }

  // Draw nodes
  for (const [id, n] of Object.entries(GRAPH_NODES)) {
    const isVisited = visitedSet.has(id);
    const cls = `node-group${isVisited ? " visited" : ""}${isVisited && id !== "classifier" && id !== "response" ? " " + category : ""}`;
    const g = svgEl("g", { class: cls });
    g.append(
      svgEl("rect", { class: "node-box", x: n.x - 76, y: n.y - 24, width: 152, height: 48, rx: 10 }),
      svgEl("text", { class: "node-title", x: n.x, y: n.y - 3 }, n.title),
      svgEl("text", { class: "node-sub", x: n.x, y: n.y + 13 }, n.sub)
    );
    svg.append(g);
  }
}

function renderInlineMarkdown(text) {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g);
  return parts.map((part) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return el("strong", {}, part.slice(2, -2));
    }
    if (part.startsWith("`") && part.endsWith("`")) {
      return el("code", {}, part.slice(1, -1));
    }
    if (part.startsWith("*") && part.endsWith("*")) {
      return el("em", {}, part.slice(1, -1));
    }
    return part;
  });
}

function renderAnswerText(answer) {
  const container = $("answer-body");
  const lines = answer.split("\n");
  const nodes = [];
  let listEl = null;

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      listEl = null;
      continue;
    }
    if (trimmed.startsWith("- ")) {
      if (!listEl) {
        listEl = el("ul");
        nodes.push(listEl);
      }
      listEl.append(el("li", {}, ...renderInlineMarkdown(trimmed.slice(2))));
    } else {
      listEl = null;
      nodes.push(el("p", {}, ...renderInlineMarkdown(trimmed)));
    }
  }
  container.replaceChildren(...nodes);
}

function renderDocs(docs) {
  $("docs-count").textContent = `${docs.length} chunk${docs.length === 1 ? "" : "s"}`;
  if (!docs.length) {
    $("docs-list").replaceChildren(
      el("p", { class: "muted" }, "No RAG chunks retrieved for this query.")
    );
    return;
  }

  $("docs-list").replaceChildren(
    ...docs.map((doc) => {
      const pct = Math.min(100, Math.max(5, Math.round(doc.score * 100)));
      return el(
        "article",
        { class: "doc-item" },
        el(
          "div",
          { class: "doc-head" },
          el("span", { class: "doc-title" }, doc.title),
          el("span", { class: "doc-meta" }, `${doc.source} · score ${doc.score.toFixed(3)}`)
        ),
        el("div", { class: "score-bar" }, el("div", { class: "score-fill", style: `width:${pct}%` })),
        el("pre", { class: "doc-content" }, doc.content)
      );
    })
  );
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const llmLabel = data.llm_provider === "fallback"
      ? "LLM: fallback (add key in .env)"
      : `LLM: ${data.llm_provider} (${data.llm_model})`;
    $("health").replaceChildren(
      el("span", { class: "pill ok" }, "API Online"),
      el("span", { class: data.llm_provider === "fallback" ? "pill" : "pill ok" }, llmLabel),
      el("span", { class: "pill" }, `Academic chunks: ${data.academic_chunks}`),
      el("span", { class: "pill" }, `Fee chunks: ${data.fee_chunks}`)
    );
  } catch {
    $("health").replaceChildren(el("span", { class: "pill" }, "API Offline"));
  }
}

async function askQuestion(question) {
  const btn = $("submit-btn");
  btn.disabled = true;
  btn.textContent = "Thinking…";

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    drawGraph(data.route_taken, data.category);
    $("route-summary").textContent = data.route_taken.join(" → ");

    const badge = $("category-badge");
    badge.hidden = false;
    badge.className = `badge ${data.category}`;
    badge.textContent = data.category;

    renderAnswerText(data.answer);

    const faithBox = $("faithfulness-box");
    faithBox.hidden = false;
    faithBox.className = `faith-box ${data.is_faithful ? "ok" : "warn"}`;
    $("faith-title").textContent = data.is_faithful
      ? "Faithfulness Check: Grounded & Verified"
      : "Faithfulness Check: Needs Attention";
    $("faith-note").textContent = data.faithfulness_note;

    renderDocs(data.retrieved_docs);
  } catch (err) {
    $("answer-body").replaceChildren(
      el("p", { class: "muted" }, `Error: ${err.message}`)
    );
  } finally {
    btn.disabled = false;
    btn.textContent = "Ask Advisor";
  }
}

$("ask-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("question").value.trim();
  if (q) askQuestion(q);
});

async function loadEvalResults() {
  try {
    const res = await fetch("/api/eval");
    const data = await res.json();
    if (!data.available || !data.cases.length) {
      $("eval-averages").textContent = "Run py evaluate_rag.py to generate scores";
      $("eval-body").replaceChildren(
        el("tr", {}, el("td", { colspan: "6", class: "muted" }, "No eval_results.json found yet."))
      );
      return;
    }

    const avg = data.averages;
    $("eval-averages").textContent =
      `Avg Context Precision: ${avg.context_precision.toFixed(2)} · Faithfulness: ${avg.faithfulness.toFixed(2)} · Relevancy: ${avg.answer_relevancy.toFixed(2)}`;

    $("eval-body").replaceChildren(
      ...data.cases.map((c) =>
        el(
          "tr",
          {},
          el("td", {}, el("code", {}, c.id)),
          el("td", {}, el("span", { class: `badge ${c.category}` }, c.category)),
          el("td", {}, el("code", {}, c.route)),
          el("td", { class: c.context_precision >= 0.9 ? "score-ok" : "score-warn" }, c.context_precision.toFixed(2)),
          el("td", { class: c.faithfulness >= 0.9 ? "score-ok" : "score-warn" }, c.faithfulness.toFixed(2)),
          el("td", { class: c.answer_relevancy >= 0.9 ? "score-ok" : "score-warn" }, c.answer_relevancy.toFixed(2))
        )
      )
    );
  } catch {
    $("eval-averages").textContent = "Unable to load evaluation";
  }
}

renderScenarios();
drawGraph();
loadHealth();
loadEvalResults();
