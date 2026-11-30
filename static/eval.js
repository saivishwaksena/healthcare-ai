/* Evaluation dashboard */
(() => {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (x) => (typeof x === "number" ? (x * 100).toFixed(1) + "%" : "–");
  const NAMES = { tfidf: "TF-IDF (keywords)", "sentence-transformers": "MiniLM (semantic, local)", openai: "OpenAI embeddings",
                  offline: "No AI model (baseline)", groq: "Groq", grok: "Grok", openai_llm: "OpenAI", gemini: "Gemini" };
  let polling = null;

  function toast(msg) {
    const t = Object.assign(document.createElement("div"), { className: "toast", textContent: msg });
    document.body.appendChild(t); setTimeout(() => t.remove(), 4000);
  }

  // best value across runs, for highlighting
  const best = (vals, lowerIsBetter = false) => {
    const nums = vals.filter((v) => typeof v === "number");
    return nums.length ? (lowerIsBetter ? Math.min(...nums) : Math.max(...nums)) : null;
  };

  function table(headers, rows) {
    return `<table class="etable"><thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead>
      <tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  }

  function kpi(label, value, sub, tone = "") {
    return `<div class="kpi ${tone}"><div class="kpi-label">${label}</div><div class="kpi-value">${value}</div><div class="kpi-sub">${sub}</div></div>`;
  }

  function render(s) {
    const R = s.retrieval, T = s.triage;
    const rNames = Object.keys(R), tNames = Object.keys(T);

    // ---- KPI cards
    const bestR = rNames.length ? rNames.reduce((a, b) => (R[a].retrieval["hit@1"] >= R[b].retrieval["hit@1"] ? a : b)) : null;
    const anyR = rNames.length ? R[rNames[0]] : null;
    const llmNames = tNames.filter((n) => n !== "offline");
    const bestT = llmNames.length ? llmNames.reduce((a, b) => (T[a].urgency_exact >= T[b].urgency_exact ? a : b)) : (tNames[0] || null);
    $("kpis").innerHTML = [
      bestR ? kpi("Retrieval Hit@1", pct(R[bestR].retrieval["hit@1"]), `best: ${NAMES[bestR] || bestR}`) : kpi("Retrieval Hit@1", "–", "not run yet"),
      bestR ? kpi("Retrieval Hit@3", pct(R[bestR].retrieval["hit@3"]), `MRR ${R[bestR].retrieval.mrr.toFixed(3)}`) : kpi("Retrieval Hit@3", "–", "not run yet"),
      anyR && anyR.safety_heldout ? kpi("Safety recall, unseen", pct(anyR.safety_heldout.recall), `${anyR.safety_heldout.tp} of ${anyR.safety_heldout.tp + anyR.safety_heldout.fn} emergencies caught`, anyR.safety_heldout.recall < 0.8 ? "warn" : "") : kpi("Safety recall", "–", "not run yet"),
      bestT ? kpi("Triage exact", pct(T[bestT].urgency_exact), `${T[bestT].provider}`) : kpi("Triage exact", "–", "not run yet"),
      bestT ? kpi("Emergency recall", pct(T[bestT].emergency_recall_full_system), `under-triage ${pct(T[bestT].under_triage)}`, T[bestT].emergency_recall_full_system < 1 ? "warn" : "") : kpi("Emergency recall", "–", "not run yet"),
    ].join("");

    // ---- Retrieval table
    if (rNames.length) {
      const cols = ["hit@1", "hit@3", "hit@5", "mrr"];
      const bests = Object.fromEntries(cols.map((c) => [c, best(rNames.map((n) => R[n].retrieval[c]))]));
      $("retrievalTable").innerHTML = table(
        ["Embeddings", "Dimensions", "Hit@1", "Hit@3", "Hit@5", "MRR", "Search time"],
        rNames.map((n) => {
          const m = R[n].retrieval;
          const cell = (c, txt) => (m[c] === bests[c] && rNames.length > 1 ? `<b class="best">${txt}</b>` : txt);
          return [esc(NAMES[n] || n), R[n].dimension, cell("hit@1", pct(m["hit@1"])), cell("hit@3", pct(m["hit@3"])),
                  cell("hit@5", pct(m["hit@5"])), cell("mrr", m.mrr.toFixed(3)), m.latency_ms_mean.toFixed(1) + " ms"];
        }));
    } else $("retrievalTable").innerHTML = `<p class="empty">No retrieval results yet. Use <b>Run evaluations</b> on the left.</p>`;

    // ---- Safety table
    if (anyR && anyR.safety) {
      const rows = [["Tuning set (50 messages)", anyR.safety], ["Unseen held-out set (20)", anyR.safety_heldout]].filter((r) => r[1]);
      $("safetyTable").innerHTML = table(["Test set", "Caught", "Missed", "False alarms", "Precision", "Recall", "F1"],
        rows.map(([label, x]) => [label, x.tp, x.fn ? `<span class="bad">${x.fn}</span>` : 0, x.fp, pct(x.precision), pct(x.recall), x.f1.toFixed(3)]))
        + (anyR.safety_heldout && anyR.safety_heldout.missed.length
          ? `<details class="missed"><summary>${anyR.safety_heldout.missed.length} unseen emergencies the rules missed</summary><ul>${anyR.safety_heldout.missed.map((m) => `<li>${esc(m)}</li>`).join("")}</ul></details>` : "");
    } else $("safetyTable").innerHTML = `<p class="empty">Runs together with retrieval.</p>`;

    // ---- Triage table
    if (tNames.length) {
      const rows = [
        ["Urgency exact match", "urgency_exact"], ["Within one level", "urgency_within_one"],
        ["Under-triage (too low)", "under_triage", true], ["Over-triage (too cautious)", "over_triage", true],
        ["Emergency recall, full system", "emergency_recall_full_system"], ["Emergency recall, model only", "emergency_recall_model_only"],
        ["Correct condition first", "condition_top1"], ["Correct condition anywhere", "condition_any"],
        ["Valid structured output", "valid_output"], ["Cites sources", "citation_rate"], ["Asks follow-ups", "asks_followups"],
      ];
      $("triageTable").innerHTML = table(["Metric", ...tNames.map((n) => esc(T[n].provider))],
        rows.map(([label, key, low]) => {
          const b = best(tNames.map((n) => T[n][key]), low);
          return [label, ...tNames.map((n) => (T[n][key] === b && tNames.length > 1 ? `<b class="best">${pct(T[n][key])}</b>` : pct(T[n][key])))];
        }).concat([["Mean response time", ...tNames.map((n) => T[n].latency_s_mean.toFixed(2) + " s")]]));
    } else $("triageTable").innerHTML = `<p class="empty">No triage results yet. Run the baseline and your AI model on the left.</p>`;

    // ---- Charts
    const TITLES = { "retrieval_hitk.png": "Retrieval quality", "retrieval_by_category.png": "Retrieval by category",
                     "chunk_ablation.png": "Chunk size test", "safety_confusion.png": "Safety rules", "triage_confusion.png": "Triage confusion" };
    $("charts").innerHTML = s.charts.length ? s.charts.map((c) => {
      const [folder, file] = c.split("/");
      const who = folder.startsWith("llm_") ? NAMES[folder.slice(4)] || folder.slice(4) : NAMES[folder] || folder;
      return `<a class="chart" href="/results/${c}?t=${Date.now()}" target="_blank"><img src="/results/${c}?t=${Date.now()}" alt="${esc(TITLES[file] || file)}" loading="lazy" /><span>${esc(TITLES[file] || file)} · ${esc(who)}</span></a>`;
    }).join("") : `<p class="empty">Charts appear here after a run.</p>`;
  }

  async function loadSummary() {
    try { render(await (await fetch("/api/eval/summary")).json()); }
    catch { toast("Could not load results."); }
  }

  async function loadOptions() {
    const o = await (await fetch("/api/eval/options")).json();
    const btn = (kind, target, label) => `<button class="chip-btn" data-kind="${kind}" data-target="${target}">${label}</button>`;
    $("retrievalButtons").innerHTML = o.backends.map((b) => btn("retrieval", b, NAMES[b] || b)).join("");
    const providers = ["offline", ...(o.provider !== "offline" ? [o.provider] : [])];
    $("triageButtons").innerHTML = providers.map((p) => btn("triage", p, p === "offline" ? NAMES.offline : (NAMES[p] || p) + " (your model)")).join("");
    if (!o.backends.includes("sentence-transformers")) $("runNote").textContent = "Tip: pip install sentence-transformers to add semantic search to the comparison.";
    if (!o.can_run) { document.querySelectorAll(".chip-btn, #runAll").forEach((b) => (b.disabled = true)); $("runNote").textContent = "Running is disabled on Vercel. Run on your laptop."; }
    document.querySelectorAll(".chip-btn").forEach((b) => b.addEventListener("click", () => start(b.dataset.kind, b.dataset.target)));
  }

  async function start(kind, target = "") {
    const res = await fetch("/api/eval/run", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind, target, quick: $("quick").checked }) });
    const data = await res.json();
    if (!res.ok) return toast(data.detail || "Could not start");
    setBusy(true); poll();
  }

  function setBusy(busy) {
    document.querySelectorAll(".chip-btn, #runAll").forEach((b) => (b.disabled = busy));
    const pill = $("jobPill");
    pill.className = "status-pill " + (busy ? "warn" : "ok");
    pill.lastChild.textContent = busy ? "Running…" : "Idle";
  }

  async function poll() {
    clearTimeout(polling);
    const s = await (await fetch("/api/eval/status")).json();
    if (s.log) {
      $("logCard").hidden = false;
      const log = $("log"); const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 20;
      log.textContent = s.log; if (atBottom) log.scrollTop = log.scrollHeight;
      $("logMeta").textContent = s.running ? `running · ${s.elapsed_s || 0}s` : s.returncode === 0 ? `finished in ${s.elapsed_s}s` : s.returncode != null ? `failed (exit ${s.returncode})` : "";
    }
    if (s.running) { setBusy(true); polling = setTimeout(poll, 1500); }
    else {
      setBusy(false);
      if (s.returncode != null && s.finished && Date.now() / 1000 - s.finished < 5) toast(s.returncode === 0 ? "Evaluation finished. Results updated." : "Evaluation failed. See the run log.");
      loadSummary();
    }
  }

  $("runAll").addEventListener("click", () => start("all"));
  $("menuBtn").addEventListener("click", () => $("sidebar").classList.toggle("open"));
  loadOptions(); loadSummary(); poll();
})();
