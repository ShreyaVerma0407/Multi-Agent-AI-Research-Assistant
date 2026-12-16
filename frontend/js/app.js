(() => {
  "use strict";

  const CFG = window.APP_CONFIG;
  const AGENTS = window.AGENTS;
  const ICONS = window.ICONS;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];

  const STATUS_LABEL = { idle: "Idle", queued: "Queued", running: "Running", completed: "Completed", failed: "Failed" };
  const RUN_LABEL = { idle: "No active run", submitting: "Submitting…", queued: "Queued", running: "Running", completed: "Completed", failed: "Failed" };
  const PAGE_TITLE = { dashboard: "Dashboard", new: "New Research", workspace: "Agent Workspace", papers: "Research Papers", report: "Final Report" };

  /* ---------------- State ---------------- */
  const freshAgents = () => Object.fromEntries(AGENTS.map((a) => [a.key, { status: "idle", progress: null, message: "" }]));
  const state = {
    backend: "unknown",           // unknown | online | offline
    jobId: null, topic: "",
    status: "idle",               // idle | submitting | queued | running | completed | failed
    agents: freshAgents(),
    papers: [], report: "", events: [], error: null,
    startedAt: null, finishedAt: null,
    pollTimer: null, pollFailures: 0,
    papersKey: "", renderedReport: null
  };
  const isActive = () => ["submitting", "queued", "running"].includes(state.status);

  /* ---------------- Helpers ---------------- */
  const esc = window.Markdown.escape;
  const safeUrl = (u) => (/^https?:\/\//i.test(u || "") ? u : "");
  const slug = (t) => (String(t || "report").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "").slice(0, 50) || "report");

  function normStatus(s) {
    s = String(s || "").toLowerCase();
    if (["running", "in_progress", "active"].includes(s)) return "running";
    if (["completed", "complete", "done", "success"].includes(s)) return "completed";
    if (["failed", "error"].includes(s)) return "failed";
    if (["queued", "pending", "waiting"].includes(s)) return "queued";
    return "idle";
  }

  function normPaper(p) {
    const authors = Array.isArray(p.authors) ? p.authors : p.authors ? String(p.authors).split(/,\s*/) : [];
    return {
      title: p.title || "Untitled paper",
      authors,
      abstract: p.abstract || p.summary || "No abstract available.",
      published: p.published || p.date || "",
      categories: Array.isArray(p.categories) ? p.categories : [],
      doi: p.doi || null,
      source: p.source || "",
      absUrl: safeUrl(p.abs_url || p.url),
      pdfUrl: safeUrl(p.pdf_url)
    };
  }

  let toastTimer;
  function toast(html, type = "info") {
    const el = $("#toast");
    el.className = `toast show ${type === "error" ? "error" : ""}`;
    el.innerHTML = html;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 7000);
  }

  /* ---------------- Routing ---------------- */
  function route() {
    let page = (location.hash || "#dashboard").slice(1);
    if (!PAGE_TITLE[page]) page = "dashboard";
    $$(".page").forEach((p) => p.classList.toggle("active", p.dataset.page === page));
    $$("[data-nav]").forEach((a) => {
      const on = a.dataset.nav === page;
      a.classList.toggle("active", on);
      on ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
    });
    document.title = `${PAGE_TITLE[page]} · Agentic Research Assistant`;
    window.scrollTo({ top: 0 });
  }

  /* ---------------- Static builders ---------------- */
  function buildDashSteps() {
    $("#dashSteps").innerHTML = AGENTS.map((a, i) => `
      <div class="step" style="--c:${a.color};--c-rgb:${a.rgb}">
        <span class="step-num">STEP ${String(i + 1).padStart(2, "0")}</span>
        <h3>${a.name}</h3>
        <p>${a.responsibility}</p>
      </div>`).join("");
  }

  function buildNextList() {
    $("#nextList").innerHTML =
      `<li><span class="badge-n" style="--c:#60A5FA;--c-rgb:96,165,250">0</span><div><b>Paper retrieval</b>Relevant papers are fetched for your topic.</div></li>` +
      AGENTS.map((a, i) => `
        <li><span class="badge-n" style="--c:${a.color};--c-rgb:${a.rgb}">${i + 1}</span>
        <div><b>${a.name}</b>${a.role}</div></li>`).join("");
  }

  function buildWorkflow() {
    const wrap = $("#workflow");
    wrap.innerHTML = "";
    AGENTS.forEach((a, i) => {
      const card = document.createElement("article");
      card.className = "agent";
      card.dataset.agent = a.key;
      card.dataset.status = "idle";
      card.style.cssText = `--c:${a.color};--c-rgb:${a.rgb}`;
      card.innerHTML = `
        <span class="agent-step">${String(i + 1).padStart(2, "0")}</span>
        <div class="agent-top">
          <div class="agent-icon">${ICONS[a.icon] || ""}</div>
          <div><h3>${a.name}</h3><p class="agent-role">${a.role}</p></div>
        </div>
        <div class="pill" data-status="idle"><span class="dot"></span><span class="status-text">Idle</span></div>
        <p class="agent-resp">${a.responsibility}</p>
        <div class="agent-progress">
          <div class="progress-head"><span>PROGRESS</span><span class="pct">0%</span></div>
          <div class="bar"><span class="fill"></span></div>
        </div>
        <p class="agent-msg"></p>`;
      wrap.appendChild(card);

      if (i < AGENTS.length - 1) {
        const next = AGENTS[i + 1];
        const link = document.createElement("div");
        link.className = "link";
        link.dataset.state = "idle";
        link.dataset.link = i;
        link.style.cssText = `--from:${a.color};--to:${next.color}`;
        link.innerHTML = `<span class="link-glow"></span><span class="link-line"></span>
          <span class="node node-a"></span><span class="node node-b"></span>
          <span class="particles"><i style="--i:0"></i><i style="--i:1"></i><i style="--i:2"></i></span>`;
        wrap.appendChild(link);
      }
    });
  }

  /* ---------------- Renderers ---------------- */
  function defaultMsg(status, isLast) {
    return {
      idle: "Waiting for a research run.",
      queued: "Queued, waiting for the previous agent.",
      running: "Working…",
      completed: isLast ? "Final report produced." : "Output passed to the next agent.",
      failed: "Stopped with an error."
    }[status];
  }

  function renderWorkflow() {
    AGENTS.forEach((a, i) => {
      const s = state.agents[a.key];
      const el = $(`.agent[data-agent="${a.key}"]`);
      el.dataset.status = s.status;
      const pill = $(".pill", el);
      pill.dataset.status = s.status;
      $(".status-text", el).textContent = STATUS_LABEL[s.status];

      let pct = 0, indeterminate = false;
      if (s.status === "completed") pct = 100;
      else if (s.status === "running") {
        if (typeof s.progress === "number") pct = Math.max(0, Math.min(100, Math.round(s.progress)));
        else indeterminate = true;
      } else if (s.status === "failed" && typeof s.progress === "number") pct = Math.round(s.progress);

      $(".pct", el).textContent = indeterminate ? "…" : `${pct}%`;
      $(".fill", el).style.width = `${pct}%`;
      $(".bar", el).classList.toggle("indeterminate", indeterminate);
      $(".agent-msg", el).textContent = s.message || defaultMsg(s.status, i === AGENTS.length - 1);
    });

    $$(".link").forEach((link) => {
      const i = Number(link.dataset.link);
      const A = state.agents[AGENTS[i].key].status;
      const B = state.agents[AGENTS[i + 1].key].status;
      let st = "idle";
      if (A === "failed" || B === "failed") st = "failed";
      else if (A === "completed" && B === "completed") st = "done";
      else if (A === "completed") st = "active";
      link.dataset.state = st;
    });
  }

  function fmtElapsed() {
    if (!state.startedAt) return "00:00";
    const sec = Math.max(0, Math.floor(((state.finishedAt || Date.now()) - state.startedAt) / 1000));
    return `${String(Math.floor(sec / 60)).padStart(2, "0")}:${String(sec % 60).padStart(2, "0")}`;
  }

  function renderRunBar() {
    const done = AGENTS.filter((a) => state.agents[a.key].status === "completed").length;
    $("#runTopic").textContent = state.topic || "No active run";
    $("#runProgressFill").style.width = `${(done / AGENTS.length) * 100}%`;
    $("#runProgressPct").textContent = `${done} / ${AGENTS.length} agents`;
    $("#runStatus").dataset.status = state.status;
    $("#runStatusText").textContent = RUN_LABEL[state.status];
    $("#elapsed").textContent = fmtElapsed();

    const err = $("#workspaceError");
    err.hidden = !state.error;
    err.textContent = state.error || "";
  }

  function renderLog() {
    const list = $("#activityLog");
    list.innerHTML = "";
    state.events.slice(-60).forEach((ev) => {
      const agent = AGENTS.find((a) => a.key === ev.agent);
      const li = document.createElement("li");
      if (agent) li.style.setProperty("--c", agent.color);
      const d = new Date(ev.time);
      const t = document.createElement("time");
      t.textContent = isNaN(d) ? "" : d.toLocaleTimeString([], { hour12: false });
      const tag = document.createElement("span");
      tag.className = "tag";
      const msg = document.createElement("span");
      msg.textContent = `${agent ? agent.name + ": " : ""}${ev.message || ""}`;
      li.append(t, tag, msg);
      list.appendChild(li);
    });
    $("#logEmpty").hidden = state.events.length > 0;
    list.scrollTop = list.scrollHeight;
  }

  function renderPapers() {
    const key = state.papers.map((p) => p.absUrl || p.title).join("|");
    const badge = $("#navPapersBadge");
    badge.hidden = !state.papers.length;
    badge.textContent = state.papers.length;
    $("#papersEmpty").hidden = state.papers.length > 0;
    $("#paperCount").textContent = state.papers.length
      ? `${state.papers.length} papers retrieved. Citation numbers match [n] in the report.`
      : "No papers yet.";
    if (key === state.papersKey) return;
    state.papersKey = key;

    $("#paperGrid").innerHTML = state.papers.map((p, i) => {
      const authors = p.authors.slice(0, 6).join(", ") + (p.authors.length > 6 ? " et al." : "") || "Unknown authors";
      const long = p.abstract.length > 260;
      const date = p.published && p.published !== "Unknown" ? p.published : (p.source || "Web");
      return `
      <article class="paper glass">
        <div class="paper-top"><span class="paper-idx">[${i + 1}]</span><span class="paper-date">${esc(date)}</span></div>
        <h3>${esc(p.title)}</h3>
        <p class="paper-authors">${esc(authors)}</p>
        ${p.categories.length ? `<div class="chips">${p.categories.map((c) => `<span class="chip">${esc(c)}</span>`).join("")}</div>` : ""}
        <p class="paper-abs">${esc(p.abstract)}</p>
        ${long ? '<button class="link-btn" type="button" data-toggle>Show more</button>' : ""}
        <div class="paper-links">
          ${p.absUrl ? `<a class="plink" href="${esc(p.absUrl)}" target="_blank" rel="noopener noreferrer">Abstract</a>` : ""}
          ${p.pdfUrl ? `<a class="plink" href="${esc(p.pdfUrl)}" target="_blank" rel="noopener noreferrer">PDF</a>` : ""}
          ${p.doi ? `<a class="plink" href="https://doi.org/${esc(encodeURI(p.doi))}" target="_blank" rel="noopener noreferrer">DOI</a>` : ""}
        </div>
      </article>`;
    }).join("");
  }

  function renderReport() {
    const has = Boolean(state.report);
    $("#reportEmpty").hidden = has;
    $("#reportDoc").hidden = !has;
    $("#downloadBtn").disabled = !has;
    if (state.renderedReport === state.report) return;
    state.renderedReport = state.report;
    $("#reportBody").innerHTML = has ? window.Markdown.render(state.report) : "";
  }

  function renderConnection() {
    const text = { online: "Backend connected", offline: "Backend not connected", unknown: "Checking backend…" }[state.backend];
    $("#conn").dataset.state = state.backend;
    $("#connText").textContent = text;
    $("#connUrl").textContent = CFG.API_BASE;
    $("#statBackend").textContent = { online: "Connected", offline: "Not connected", unknown: "Checking…" }[state.backend];
    $("#statBackendSub").textContent = CFG.API_BASE;
    $("#noteUrl").textContent = CFG.API_BASE;
    $("#backendNote").hidden = state.backend !== "offline";
  }

  function renderDashboard() {
    $("#dashRunStatus").textContent = RUN_LABEL[state.status];
    $("#dashRunTopic").textContent = state.topic || "—";
    $("#dashRunPapers").textContent = state.papers.length ? `${state.papers.length} retrieved` : "—";
    $("#dashRunReport").textContent = state.report ? "Ready" : "—";
  }

  function renderStartButton() {
    const btn = $("#startBtn");
    btn.disabled = isActive();
    $("#startBtnText").textContent = isActive() ? "Research in progress…" : "Start Research";
  }

  function renderAll() {
    renderWorkflow(); renderRunBar(); renderLog(); renderPapers();
    renderReport(); renderDashboard(); renderStartButton();
  }

  /* ---------------- Backend job handling ---------------- */
  function applyJob(data) {
    const st = normStatus(data.status);
    state.status = st === "idle" ? "queued" : st;
    if (data.topic) state.topic = data.topic;
    const incoming = data.agents || {};
    AGENTS.forEach((a) => {
      const s = incoming[a.key] || {};
      state.agents[a.key] = {
        status: normStatus(s.status),
        progress: typeof s.progress === "number" ? s.progress : null,
        message: s.message || ""
      };
    });
    state.papers = Array.isArray(data.papers) ? data.papers.map(normPaper) : state.papers;
    state.report = data.report_markdown || state.report || "";
    state.events = Array.isArray(data.events) ? data.events : state.events;
    state.error = data.error || null;
  }

  function stopPolling() { clearTimeout(state.pollTimer); state.pollTimer = null; }

  async function poll() {
    try {
      const data = await window.API.getResearch(state.jobId);
      state.pollFailures = 0;
      applyJob(data);
      if (state.status === "completed" || state.status === "failed") {
        state.finishedAt = Date.now();
        stopPolling();
        renderAll();
        if (state.status === "completed" && state.report) {
          toast('Research complete. <a href="#report">View report</a>');
        } else if (state.status === "failed") {
          toast(esc(state.error || "The research run failed."), "error");
        }
        return;
      }
      renderAll();
    } catch (err) {
      if (err.status === 404) {
        state.status = "failed"; state.finishedAt = Date.now();
        state.error = "The backend no longer has this job (it may have restarted).";
        stopPolling(); renderAll(); return;
      }
      state.pollFailures++;
      if (state.pollFailures >= 3) {
        state.error = `Lost connection to the backend (${err.message}). Retrying…`;
        renderRunBar();
      }
    }
    state.pollTimer = setTimeout(poll, CFG.POLL_INTERVAL_MS);
  }

  function resetRun() {
    stopPolling();
    Object.assign(state, {
      jobId: null, topic: "", status: "idle", agents: freshAgents(), papers: [], report: "",
      events: [], error: null, startedAt: null, finishedAt: null, pollFailures: 0
    });
  }

  async function checkBackend() {
    try { await window.API.health(); state.backend = "online"; }
    catch (_) { state.backend = "offline"; }
    renderConnection();
  }

  /* ---------------- Events ---------------- */
  function showFormError(msg) { const el = $("#formError"); el.textContent = msg; el.hidden = false; }

  $("#researchForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (isActive()) return;
    const topic = $("#topic").value.trim();
    const description = $("#desc").value.trim();
    $("#formError").hidden = true;

    if (topic.length < 3) { showFormError("Please enter a research topic (at least 3 characters)."); return; }

    resetRun();
    state.status = "submitting";
    state.topic = topic;
    renderAll();

    try {
      const res = await window.API.startResearch(topic, description);
      if (!res || !res.job_id) throw new Error("The backend did not return a job_id.");
      state.jobId = res.job_id;
      state.status = "queued";
      state.startedAt = Date.now();
      state.backend = "online";
      renderConnection(); renderAll();
      location.hash = "#workspace";
      state.pollTimer = setTimeout(poll, 600);
    } catch (err) {
      resetRun();
      if (err.status === 0) state.backend = "offline";
      renderConnection(); renderAll();
      showFormError(`Could not start the research run: ${err.message}. Make sure your backend is running at ${CFG.API_BASE}.`);
    }
  });

  document.addEventListener("click", (e) => {
    const t = e.target.closest("[data-toggle]");
    if (!t) return;
    const abs = t.previousElementSibling;
    const open = abs.classList.toggle("open");
    t.textContent = open ? "Show less" : "Show more";
  });

  $("#downloadBtn").addEventListener("click", () => {
    if (!state.report) return;
    const blob = new Blob([state.report], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `research_report_${slug(state.topic)}.md`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  window.addEventListener("hashchange", route);

  /* ---------------- Init ---------------- */
  buildDashSteps();
  buildNextList();
  buildWorkflow();
  renderConnection();
  renderAll();
  route();
  checkBackend();
  setInterval(checkBackend, CFG.HEALTH_INTERVAL_MS);
  setInterval(() => { if (isActive()) $("#elapsed").textContent = fmtElapsed(); }, 1000);
})();