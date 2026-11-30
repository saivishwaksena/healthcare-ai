/* HealthCare AI — chat front-end (vanilla JS, no build step) */
(() => {
  const $ = (id) => document.getElementById(id);
  const chat = $("chat"), input = $("input"), form = $("composer"), sendBtn = $("sendBtn");
  const fileInput = $("fileInput"), preview = $("preview");
  const URGENCY = {
    self_care: "Self-care", consult_doctor: "See a doctor", urgent: "Urgent — see a doctor today", emergency: "Emergency",
  };
  const ICON = {
    check: '<svg viewBox="0 0 24 24"><path d="M5 12l4 4L19 6"/></svg>',
    warn: '<svg viewBox="0 0 24 24"><path d="M12 9v4m0 4h.01M10.3 3.9L2.4 18a2 2 0 001.7 3h15.8a2 2 0 001.7-3L13.7 3.9a2 2 0 00-3.4 0z"/></svg>',
    chev: '<svg class="chev" viewBox="0 0 24 24"><path d="M9 6l6 6-6 6"/></svg>',
    book: '<svg viewBox="0 0 24 24"><path d="M4 5a2 2 0 012-2h13v16H6a2 2 0 00-2 2V5z"/><path d="M4 19a2 2 0 012-2h13"/></svg>',
    logo: '<svg viewBox="0 0 24 24"><path d="M10 5h4v5h5v4h-5v5h-4v-5H5v-4h5z"/></svg>',
    phone: '<svg viewBox="0 0 24 24"><path d="M5 4h4l2 5-2.5 1.5a11 11 0 005 5L15 13l5 2v4a2 2 0 01-2 2A16 16 0 013 6a2 2 0 012-2"/></svg>',
  };

  // tel: links open the phone dialer (mobile) or the computer's calling app (e.g. Phone Link on Windows).
  function callButtons(category) {
    const btn = (num, label, cls = "") => `<a class="call-btn ${cls}" href="tel:${num}">${ICON.phone}${label}</a>`;
    const buttons = category === "self_harm"
      ? btn("14416", "Call Tele-MANAS 14416") + btn("112", "Emergency 112", "secondary")
      : btn("108", "Call ambulance 108") + btn("112", "Emergency 112", "secondary");
    return `<div class="call-row">${buttons}</div><div class="call-note">On a phone this opens the dialer. On a computer, call from your phone.</div>`;
  }

  // The conversation is saved in this browser tab (sessionStorage) so it survives switching to the
  // Evaluation page or refreshing. It is cleared by "New consultation" or by closing the tab,
  // so health details are not left behind on a shared device.
  const STORE_KEY = "hcai-chat-v1";
  let sessionId = newId();
  let savedTurns = []; // [{text, img (small thumbnail data URL), bot}]
  let pendingImage = null;
  let busy = false;
  const transcript = []; // for the downloadable summary
  let history = [];       // chat memory kept in the browser and sent with each request (works on serverless hosts)
  const sessionStats = { turns: 0, highest_urgency: "self_care", conditions: {} };
  const URG_ORDER = ["self_care", "consult_doctor", "urgent", "emergency"];

  function newId() {
    return (crypto.randomUUID && crypto.randomUUID()) || Math.random().toString(36).slice(2) + Date.now();
  }
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (s) => esc(s)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\[(S\d+)\]/g, '<span class="cite" data-src="$1">$1</span>')
    .replace(/\n/g, "<br>");

  function toast(msg) {
    const t = document.createElement("div");
    t.className = "toast"; t.textContent = msg;
    document.body.appendChild(t);
    setTimeout(() => t.remove(), 3500);
  }
  const scrollDown = () => requestAnimationFrame(() => (chat.scrollTop = chat.scrollHeight));

  /* ---------------- status / system panel ---------------- */
  async function loadStatus() {
    const pill = $("statusPill");
    try {
      const s = await (await fetch("/api/status")).json();
      const kb = s.knowledge_base || {};
      $("sysModel").textContent = s.provider === "offline" ? "Offline mode" : s.model;
      $("sysVision").textContent = s.vision ? "Enabled" : "Disabled";
      const emb = { openai: "OpenAI embeddings", tfidf: "TF-IDF", "sentence-transformers": "MiniLM" }[kb.embedder] || kb.embedder;
      $("sysEmbed").textContent = `FAISS · ${emb} (${kb.dimension}-d)`;
      $("sysKb").textContent = `${kb.num_topics} topics · ${kb.num_chunks} chunks`;
      pill.className = "status-pill " + (s.provider === "offline" || kb.fallback_reason ? "warn" : "ok");
      if (kb.fallback_reason) toast("Embeddings fell back to TF-IDF: " + kb.fallback_reason.slice(0, 120));
      const names = { openai: "OpenAI", grok: "Grok", groq: "Groq", gemini: "Gemini" };
      pill.lastChild.textContent = s.provider === "offline" ? "Offline mode" : `${names[s.provider] || s.provider} · ${s.model}`;
    } catch {
      pill.className = "status-pill warn"; pill.lastChild.textContent = "Server unreachable";
    }
  }

  function updateDashboard(sess) {
    $("statTurns").textContent = sess.turns;
    $("statConditions").textContent = sess.conditions_seen.length;
    $("statUrgency").innerHTML = `<span class="badge u-${sess.highest_urgency}">${URGENCY[sess.highest_urgency]}</span>`;
    $("condList").innerHTML = sess.conditions_seen.length
      ? sess.conditions_seen.map((c) => `<li>${esc(c.name)}<span class="lk lk-${c.likelihood}">${c.likelihood}</span></li>`).join("")
      : '<li class="muted">None yet</li>';
    $("downloadBtn").disabled = sess.turns === 0;
  }
  function resetDashboard() {
    updateDashboard({ turns: 0, conditions_seen: [], highest_urgency: "self_care" });
    $("statUrgency").innerHTML = '<span class="badge badge-muted">Not assessed</span>';
  }

  /* ---------------- rendering ---------------- */
  function addUser(text, imgUrl) {
    $("welcome")?.remove();
    const el = document.createElement("div");
    el.className = "msg user";
    el.innerHTML = `<div class="bubble ${text ? "" : "only-img"}">${imgUrl ? `<img src="${imgUrl}" alt="Uploaded image">` : ""}${esc(text)}</div>`;
    chat.appendChild(el); scrollDown();
  }

  function addTyping(hasImage) {
    const el = document.createElement("div");
    el.className = "msg";
    el.innerHTML = `<div class="avatar">${ICON.logo}</div><div class="typing"><span class="dots"><i></i><i></i><i></i></span><span class="step"></span></div>`;
    chat.appendChild(el); scrollDown();
    const steps = [...(hasImage ? ["Analysing image…"] : []), "Searching medical knowledge base…", "Preparing assessment…"];
    let i = 0;
    const step = el.querySelector(".step");
    step.textContent = steps[0];
    const timer = setInterval(() => { if (i < steps.length - 1) step.textContent = steps[++i]; }, 1600);
    return () => { clearInterval(timer); el.remove(); };
  }

  function listItems(items, icon) {
    return items.map((x) => `<li>${icon}<span>${fmt(x)}</span></li>`).join("");
  }

  function addBot(r) {
    const el = document.createElement("div");
    el.className = "msg";
    const conds = r.possible_conditions.map((c) => `
      <div class="condition">
        <div class="condition-top"><span>${esc(c.name)}</span><span class="lk lk-${c.likelihood}">${c.likelihood} likelihood</span></div>
        ${c.reason ? `<p>${fmt(c.reason)}</p>` : ""}
      </div>`).join("");
    const sources = r.sources.map((s) => `
      <div class="source" id="${el.dataset.uid = el.dataset.uid || newId()}-${s.id}">
        <div class="source-head">${s.id} · ${esc(s.section)}<span>${esc(s.document)} · ${s.score.toFixed(2)}</span></div>
        <p>${esc(s.text)}</p>
      </div>`).join("");
    const showUrgency = r.possible_conditions.length || r.alert || r.urgency === "emergency";

    el.innerHTML = `
      <div class="avatar">${ICON.logo}</div>
      <div class="card">
        ${r.alert || r.urgency === "emergency"
          ? `<div class="alert">${ICON.warn}<div class="alert-body"><span>${esc(r.alert || "This may be an emergency. Get medical help now.")}</span>${callButtons(r.alert_category)}</div></div>` : ""}
        ${showUrgency ? `<div class="card-head"><span class="badge u-${r.urgency}">${URGENCY[r.urgency]}</span>
          ${r.urgency_reason ? `<span class="urgency-reason">${esc(r.urgency_reason)}</span>` : ""}</div>` : ""}
        <p class="summary">${fmt(r.summary)}</p>
        ${r.image_observations ? `<div class="img-obs"><b>Image observations</b>${fmt(r.image_observations)}</div>` : ""}
        ${conds ? `<div class="section"><h4>Possible conditions</h4><div class="conditions">${conds}</div></div>` : ""}
        ${r.recommendations.length ? `<div class="section"><h4>What you can do</h4><ul class="list recs">${listItems(r.recommendations, ICON.check)}</ul></div>` : ""}
        ${r.warning_signs.length ? `<div class="section"><h4>Seek care immediately if</h4><div class="warn-box"><ul class="list warns">${listItems(r.warning_signs, ICON.warn)}</ul></div></div>` : ""}
        ${r.follow_up_questions.length ? `<div class="section"><h4>To help me understand better</h4><div class="followups">${r.follow_up_questions.map((q) => `<button type="button">${esc(q)}</button>`).join("")}</div></div>` : ""}
        ${r.sources.length ? `<details class="sources"><summary>${ICON.chev}${ICON.book} ${r.sources.length} knowledge-base source${r.sources.length > 1 ? "s" : ""}</summary>${sources}</details>` : ""}
        <div class="card-foot"><span>${esc(r.disclaimer)}</span><span>${(r.timings.total_ms / 1000).toFixed(1)}s · ${esc(r.provider)}</span></div>
      </div>`;

    // follow-up chips put the question in the box so the user can answer it
    el.querySelectorAll(".followups button").forEach((b) => b.addEventListener("click", () => {
      input.value = b.textContent.replace(/\?$/, "") + ": ";
      input.focus(); autosize();
    }));
    // citation chips open and highlight the matching source
    el.querySelectorAll(".cite").forEach((c) => c.addEventListener("click", () => {
      const det = el.querySelector("details.sources");
      const src = el.querySelector(`[id$="-${c.dataset.src}"]`);
      if (!det || !src) return;
      det.open = true; src.classList.add("expanded", "flash");
      src.scrollIntoView({ behavior: "smooth", block: "center" });
      setTimeout(() => src.classList.remove("flash"), 1500);
    }));
    chat.appendChild(el); scrollDown();
  }

  /* ---------------- sending ---------------- */
  async function send(text) {
    text = (text ?? input.value).trim();
    if (busy || (!text && !pendingImage)) return;
    busy = true; sendBtn.disabled = true;

    const img = pendingImage;
    const thumb = img ? await thumbnail(img.file) : null;
    addUser(text, thumb || (img ? img.url : null));
    input.value = ""; autosize(); clearImage(false);
    const stopTyping = addTyping(!!img);

    const body = new FormData();
    body.append("session_id", sessionId);
    body.append("message", text);
    body.append("history", JSON.stringify(history));
    if (img) body.append("image", await shrinkImage(img.file), "image.jpg");

    try {
      const res = await fetch("/api/chat", { method: "POST", body });
      const raw = await res.text();
      let data;
      try { data = JSON.parse(raw); } catch { data = { detail: `Server error (${res.status}). Check the terminal running uvicorn.` }; }
      stopTyping();
      if (!res.ok) throw new Error(data.detail || "Request failed");
      addBot(data);
      history = history.concat(data.history_append || []).slice(-12);
      sessionStats.turns += 1;
      data.possible_conditions.forEach((c) => (sessionStats.conditions[c.name] = c.likelihood));
      if (URG_ORDER.indexOf(data.urgency) > URG_ORDER.indexOf(sessionStats.highest_urgency)) sessionStats.highest_urgency = data.urgency;
      updateDashboard({
        turns: sessionStats.turns, highest_urgency: sessionStats.highest_urgency,
        conditions_seen: Object.entries(sessionStats.conditions).map(([name, likelihood]) => ({ name, likelihood })),
      });
      transcript.push({ user: text + (img ? " [image]" : ""), bot: data });
      savedTurns.push({ text, img: thumb, bot: data });
      saveChat();
      if (data.error) toast(data.error.slice(0, 200) + " (showing knowledge-base answer)");
    } catch (err) {
      stopTyping();
      toast(err.message || "Something went wrong. Please try again.");
    } finally {
      busy = false; sendBtn.disabled = false; input.focus();
    }
  }

  /* ---------------- keep the chat when switching pages ---------------- */
  function thumbnail(file) {
    // small JPEG copy (max 320 px) for redisplay; the full image is only sent to the server
    return new Promise((resolve) => {
      const im = new Image();
      im.onload = () => {
        const scale = Math.min(1, 320 / Math.max(im.width, im.height));
        const c = document.createElement("canvas");
        c.width = Math.round(im.width * scale); c.height = Math.round(im.height * scale);
        c.getContext("2d").drawImage(im, 0, 0, c.width, c.height);
        resolve(c.toDataURL("image/jpeg", 0.75));
      };
      im.onerror = () => resolve(null);
      im.src = URL.createObjectURL(file);
    });
  }

  function saveChat() {
    const state = { sessionId, history, sessionStats, turns: savedTurns };
    try {
      sessionStorage.setItem(STORE_KEY, JSON.stringify(state));
    } catch {
      // storage full (many photos): keep the text, drop the thumbnails
      try {
        sessionStorage.setItem(STORE_KEY, JSON.stringify({ ...state, turns: savedTurns.map((t) => ({ ...t, img: null })) }));
      } catch {}
    }
  }

  function restoreChat() {
    let state = null;
    try { state = JSON.parse(sessionStorage.getItem(STORE_KEY) || "null"); } catch {}
    if (!state || !Array.isArray(state.turns) || !state.turns.length) return;
    sessionId = state.sessionId || sessionId;
    history = Array.isArray(state.history) ? state.history : [];
    Object.assign(sessionStats, state.sessionStats || {});
    savedTurns = state.turns;
    for (const t of savedTurns) {
      addUser(t.text || "", t.img || null);
      if (t.bot) { addBot(t.bot); transcript.push({ user: (t.text || "") + (t.img ? " [image]" : ""), bot: t.bot }); }
    }
    updateDashboard({
      turns: sessionStats.turns, highest_urgency: sessionStats.highest_urgency,
      conditions_seen: Object.entries(sessionStats.conditions).map(([name, likelihood]) => ({ name, likelihood })),
    });
    chat.style.scrollBehavior = "auto"; chat.scrollTop = chat.scrollHeight; chat.style.scrollBehavior = "";
  }

  /* ---------------- image handling ---------------- */
  // Resize to max 1024 px JPEG in the browser: faster uploads and stays under host body limits.
  function shrinkImage(file) {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        const scale = Math.min(1, 1024 / Math.max(img.width, img.height));
        const canvas = document.createElement("canvas");
        canvas.width = Math.round(img.width * scale); canvas.height = Math.round(img.height * scale);
        canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
        canvas.toBlob((blob) => resolve(blob || file), "image/jpeg", 0.88);
      };
      img.onerror = () => resolve(file);
      img.src = URL.createObjectURL(file);
    });
  }

  function setImage(file) {
    if (!file) return;
    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) return toast("Please choose a JPG, PNG or WEBP image.");
    if (file.size > 15 * 1024 * 1024) return toast("Image must be smaller than 15 MB.");
    if (pendingImage) URL.revokeObjectURL(pendingImage.url);
    pendingImage = { file, url: URL.createObjectURL(file) };
    $("previewImg").src = pendingImage.url;
    $("previewName").textContent = file.name;
    $("previewSize").textContent = (file.size / 1024).toFixed(0) + " KB";
    preview.hidden = false;
    input.focus();
  }
  function clearImage(revoke = true) {
    if (pendingImage && revoke) URL.revokeObjectURL(pendingImage.url);
    pendingImage = null; preview.hidden = true; fileInput.value = "";
  }

  /* ---------------- summary download ---------------- */
  function downloadSummary() {
    const lines = ["HealthCare AI — Consultation summary", new Date().toLocaleString(), "",
      "NOTE: Preliminary information only, not a medical diagnosis.", ""];
    transcript.forEach((t, i) => {
      const b = t.bot;
      lines.push(`--- Message ${i + 1} ---`, `You: ${t.user}`, `Urgency: ${URGENCY[b.urgency]}`, `Assessment: ${b.summary.replace(/\*\*/g, "")}`);
      if (b.image_observations) lines.push(`Image observations: ${b.image_observations}`);
      if (b.possible_conditions.length) lines.push("Possible conditions: " + b.possible_conditions.map((c) => `${c.name} (${c.likelihood})`).join("; "));
      b.recommendations.forEach((r) => lines.push("  • " + r));
      if (b.warning_signs.length) lines.push("Seek care immediately if: " + b.warning_signs.join("; "));
      lines.push("");
    });
    const blob = new Blob([lines.join("\n")], { type: "text/plain" });
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "healthcare-ai-summary.txt" });
    a.click(); URL.revokeObjectURL(a.href);
  }

  /* ---------------- wiring ---------------- */
  function autosize() { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 180) + "px"; }
  input.addEventListener("input", autosize);
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } });
  form.addEventListener("submit", (e) => { e.preventDefault(); send(); });
  fileInput.addEventListener("change", () => setImage(fileInput.files[0]));
  $("removeImg").addEventListener("click", () => clearImage());
  input.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) { e.preventDefault(); setImage(item.getAsFile()); }
  });
  document.querySelectorAll(".suggestions .chip").forEach((c) => c.addEventListener("click", () => send(c.textContent)));
  $("downloadBtn").addEventListener("click", downloadSummary);
  $("menuBtn").addEventListener("click", () => $("sidebar").classList.toggle("open"));
  $("newChat").addEventListener("click", async () => {
    const fd = new FormData(); fd.append("session_id", sessionId);
    fetch("/api/reset", { method: "POST", body: fd }).catch(() => {});
    try { sessionStorage.removeItem(STORE_KEY); } catch {}
    location.reload();
  });

  // drag & drop
  const overlay = $("dropOverlay"); let dragDepth = 0;
  document.addEventListener("dragenter", (e) => { if ([...e.dataTransfer.types].includes("Files")) { dragDepth++; overlay.classList.add("show"); } });
  document.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; overlay.classList.remove("show"); } });
  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("drop", (e) => { e.preventDefault(); dragDepth = 0; overlay.classList.remove("show"); setImage(e.dataTransfer.files[0]); });

  // consent (remembered in this browser if storage is available)
  let consented = false;
  try { consented = localStorage.getItem("hcai-consent") === "1"; } catch {}
  if (!consented) $("consent").hidden = false;
  $("consentBtn").addEventListener("click", () => {
    try { localStorage.setItem("hcai-consent", "1"); } catch {}
    $("consent").hidden = true; input.focus();
  });

  resetDashboard();
  restoreChat();
  loadStatus();
})();
