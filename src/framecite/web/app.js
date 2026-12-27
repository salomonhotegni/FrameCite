import { $, api, askStream, clock, euros, h, toast, upload } from "./lib.js";

const BUSY = {
  queued: "Waiting",
  downloading: "Downloading",
  transcribing: "Transcribing speech",
  captioning: "Describing visuals",
  indexing: "Indexing",
  deleting: "Deleting",
};
const VERDICT = {
  supported: "Supported by the evidence",
  partial: "Partly supported",
  insufficient_evidence: "Not enough evidence",
};

const state = {
  videos: [], health: null, current: null, cues: [], segments: [], overview: null,
  tab: "transcript", scope: new Set(), manualScope: false,
  search: null, thread: [], asking: null, marks: [],
  offset: 0, // Player time plus this is video time; nonzero while playing a converted clip.
  unplayable: false,
};
const player = $("player");
const byId = (id) => state.videos.find((v) => v.id === id);
const ready = () => state.videos.filter((v) => v.state === "ready");
const guard = (fn) => async (...args) => {
  try { return await fn(...args); } catch (error) {
    if (error.name !== "AbortError") toast(error.message, "error");
  }
};
const go = (pane) => {
  document.body.dataset.pane = pane;
  for (const b of document.querySelectorAll("[data-go]"))
    b.setAttribute("aria-current", String(b.dataset.go === pane));
};

/* Library */

let timer;
async function refresh() {
  clearTimeout(timer);
  try {
    const before = new Map(state.videos.map((v) => [v.id, v.state]));
    const [videos, health] = await Promise.all([api("/videos"), api("/health")]);
    const changed = JSON.stringify(videos) !== JSON.stringify(state.videos);
    state.videos = videos;
    state.health = health;
    for (const v of videos) {
      const old = before.get(v.id);
      if (!old || old === v.state) continue;
      if (v.state === "ready") {
        toast(`${v.title} is ready`);
        if (state.current === v.id) await open(v.id, { keepTime: true });
      }
      if (v.state === "failed") toast(`${v.title}: ${v.error}`, "error");
    }
    for (const id of state.scope) if (byId(id)?.state !== "ready") state.scope.delete(id);
    if (state.current && !byId(state.current)) close();
    if (changed || !before.size) renderLibrary();
    renderHealth();
    if (!state.current && ready().length) await openInitial();
    $("notice").classList.remove("offline");
  } catch (error) {
    if (error.code === "offline") {
      notice(error.message);
    } else if (error.code !== "library_busy") throw error;
  }
  const working = state.videos.some((v) => v.state in BUSY);
  timer = setTimeout(guard(refresh), working ? 1500 : 8000);
}

const notice = (text) => { $("notice").textContent = text; $("notice").hidden = !text; };

function renderHealth() {
  const { provider_configured: hasKey, provider, budget } = state.health;
  $("budget").textContent = `${euros(budget.committed_eur)} of ${euros(budget.limit_eur)} used`;
  const key = provider === "openai" ? "OPENAI_API_KEY" : "ANTHROPIC_API_KEY";
  notice(hasKey ? "" : `No API key yet. Transcripts and moment search work without one. To ask questions, set ${key} in .env and restart.`);
  $("visuals").disabled = !hasKey;
  if (!hasKey) $("visuals").checked = false;
  $("visuals-hint").textContent = hasKey
    ? "Sends sampled frames to your model provider and uses budget. You can add this later."
    : "Needs an API key. You can add this later.";
  $("send").disabled = !state.asking && !(hasKey && state.scope.size);
}

function renderLibrary() {
  $("welcome").hidden = state.videos.length > 0;
  $("stage").hidden = !state.current;
  $("videos").replaceChildren(...state.videos.map((v) => {
    const isReady = v.state === "ready", busy = v.state in BUSY;
    const meta = isReady
      ? `${clock(v.duration)}${v.undescribed ? " · speech only" : ""}`
      : busy ? `${BUSY[v.state]} · ${Math.round(v.progress * 100)}%` : v.error;
    return h("li", { className: `video ${v.state}${v.id === state.current ? " current" : ""}` },
      isReady && h("input", {
        type: "checkbox", checked: state.scope.has(v.id), "aria-label": `Include ${v.title} in questions`,
        onchange: (e) => {
          state.manualScope = true;
          e.target.checked ? state.scope.add(v.id) : state.scope.delete(v.id);
          renderScope();
        },
      }),
      h("button", { type: "button", className: "open", disabled: !isReady, onclick: guard(() => { go("watch"); return open(v.id); }) },
        h("span", { className: "thumb" }, isReady && h("img", { src: `/videos/${v.id}/poster`, alt: "", loading: "lazy" })),
        h("span", { className: "about" }, h("strong", {}, v.title), h("small", {}, meta),
          busy && h("progress", { max: 1, value: v.progress, "aria-label": `${v.title} progress` }))),
      h("span", { className: "actions" },
        v.state === "failed" && h("button", { type: "button", className: "link", onclick: guard(() => act(v, "retry")) }, "Retry"),
        busy && v.state !== "deleting" && h("button", { type: "button", className: "link", onclick: guard(() => act(v, "cancel")) }, "Cancel"),
        !busy && h("button", { type: "button", className: "link quiet", "aria-label": `Delete ${v.title}`, onclick: guard(() => remove(v)) }, "Delete")));
  }));
  renderScope();
}

async function act(video, action) {
  await api(`/videos/${video.id}/${action}`, { method: "POST" });
  await refresh();
}

function confirmDelete(title, text) {
  $("confirm-title").textContent = title;
  $("confirm-text").textContent = text;
  const dialog = $("confirm");
  dialog.returnValue = "";
  dialog.showModal();
  return new Promise((resolve) => dialog.addEventListener("close", () => resolve(dialog.returnValue === "yes"), { once: true }));
}

async function remove(video) {
  if (!(await confirmDelete(`Delete “${video.title}”?`, "This removes the video, its transcript, and saved answers that used it."))) return;
  if (state.current === video.id) close(); // Release the file before the server deletes it.
  await api(`/videos/${video.id}`, { method: "DELETE" });
  state.thread = state.thread.filter((t) => !t.video_ids.includes(video.id));
  renderThread();
  await refresh();
}

/* Player */

async function openInitial() {
  const hash = new URLSearchParams(location.hash.slice(1));
  const wanted = ready().find((v) => v.id === hash.get("v")) || ready()[0];
  await open(wanted.id);
  if (hash.get("t")) player.currentTime = Number(hash.get("t")) || 0;
}

function load(src, offset = 0) {
  state.offset = offset;
  player.src = src;
}

function close() {
  state.current = null;
  state.marks = [];
  player.removeAttribute("src");
  player.load();
  $("stage").hidden = true;
}

async function open(id, { keepTime = false } = {}) {
  const same = state.current === id;
  if (same && !keepTime) return;
  const [detail, cues, segments, overview] = await Promise.all([
    api(`/videos/${id}`), api(`/videos/${id}/transcript`), api(`/videos/${id}/segments`),
    api(`/videos/${id}/overview`),
  ]);
  Object.assign(state, { current: id, cues, segments, overview });
  if (!same) {
    state.unplayable = false;
    $("unplayable").hidden = true;
    player.poster = `/videos/${id}/poster`;
    load(`/videos/${id}/media`);
    history.replaceState(null, "", `#v=${id}`);
  }
  if (!state.manualScope) state.scope = new Set([id]);
  $("title").textContent = detail.title;
  $("origin").hidden = !detail.url;
  if (detail.url) $("origin").href = detail.url;
  if (state.tab === "search" && !state.search) state.tab = "transcript";
  renderLibrary();
  renderTabs();
  renderTimeline();
}

// Jump to a moment; `segment` lets formats the browser can't play fall back to a clip.
const seek = guard(async (id, time, segment) => {
  if (!byId(id)) throw new Error("That video is no longer in the library.");
  go("watch");
  await open(id);
  segment ||= state.segments.find((s) => time >= s.start && time < s.end)?.id;
  if (state.unplayable && segment) {
    const start = state.segments.find((s) => s.id === segment).start;
    load(`/segments/${segment}/clip`, start);
  }
  player.currentTime = Math.max(0, time - state.offset);
  history.replaceState(null, "", `#v=${id}&t=${Math.floor(time)}`);
  await player.play().catch(() => {}); // Autoplay may be refused; the seek still applies.
});

function checkPlayable() {
  // Clips are always playable; only the original file can be in an unsupported format.
  if (!player.getAttribute("src")?.endsWith("/media")) return;
  // Some formats load without an error but play sound only, leaving the picture black.
  state.unplayable = Boolean(player.error) || player.videoWidth === 0;
  $("unplayable").hidden = !state.unplayable;
}
player.addEventListener("error", checkPlayable);
player.addEventListener("loadedmetadata", checkPlayable);

player.addEventListener("timeupdate", () => {
  const now = player.currentTime + state.offset;
  const head = $("timeline").querySelector(".head-mark");
  const duration = byId(state.current)?.duration;
  if (head && duration) head.style.left = `${(100 * now) / duration}%`;
  if (state.tab !== "transcript") return;
  const index = state.cues.findLastIndex((c) => c.start <= now + 0.05);
  const active = $("panel").querySelector(".cue.active"), next = $("panel").querySelectorAll(".cue")[index];
  if (active === next) return;
  active?.classList.remove("active");
  next?.classList.add("active");
  const list = $("panel").querySelector(".cues");
  if (next && list && !list.matches(":hover, :focus-within"))
    list.scrollTo({ top: next.offsetTop - list.clientHeight / 2 });
});

function renderTimeline() {
  const duration = byId(state.current)?.duration;
  if (!duration) return;
  const at = (node, start, end) => {
    node.style.left = `${(100 * start) / duration}%`;
    if (end) node.style.width = `${(100 * (end - start)) / duration}%`;
    return node;
  };
  $("timeline").replaceChildren(
    ...(state.overview?.chapters || []).map((c) => at(h("span", { className: "chapter", title: c.title }), c.start, c.end)),
    ...state.marks.filter((m) => m.video_id === state.current).map((m) => at(h("span", { className: "mark" }), m.start, m.end)),
    h("span", { className: "head-mark" }));
}
$("timeline").addEventListener("click", (e) => {
  const box = $("timeline").getBoundingClientRect();
  seek(state.current, ((e.clientX - box.left) / box.width) * byId(state.current).duration);
});

/* Details below the player */

const stamp = (id, time, segment) =>
  h("button", { type: "button", className: "stamp", "aria-label": `Play from ${clock(time)}`, onclick: () => seek(id, time, segment) }, clock(time));

function renderTabs() {
  const tabs = [["transcript", "Transcript"], ["chapters", "Chapters"], ["visuals", "On screen"]];
  if (state.search) tabs.push(["search", "Search results"]);
  $("tabs").replaceChildren(...tabs.map(([key, label]) => h("button", {
    type: "button", role: "tab", id: `tab-${key}`, "aria-selected": String(state.tab === key), "aria-controls": "panel",
    tabIndex: state.tab === key ? 0 : -1, onclick: () => { state.tab = key; renderTabs(); },
  }, label)));
  $("panel").setAttribute("aria-labelledby", `tab-${state.tab}`);
  $("panel").replaceChildren(...{ transcript: transcriptPanel, chapters: chaptersPanel, visuals: visualsPanel, search: searchPanel }[state.tab]());
}
$("tabs").addEventListener("keydown", (e) => {
  const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (!step) return;
  const tabs = [...$("tabs").children];
  tabs[(tabs.indexOf(document.activeElement) + step + tabs.length) % tabs.length].click();
  $("tabs").querySelector("[aria-selected=true]").focus();
});

function transcriptPanel() {
  const id = state.current;
  if (!state.cues.length) return [h("p", { className: "empty" }, "No speech was found in this video.")];
  return [
    h("ol", { className: "cues" }, state.cues.map((c) => h("li", { className: "cue" }, stamp(id, c.start), h("span", {}, c.text)))),
    h("p", { className: "hint" }, "Download ", ["txt", "srt", "vtt"].flatMap((f, i) => [i ? " · " : "", h("a", { href: `/videos/${id}/transcript?format=${f}`, download: "" }, f.toUpperCase())])),
  ];
}

function chaptersPanel() {
  const id = state.current, data = state.overview, hasKey = state.health.provider_configured;
  const make = h("button", { type: "button", className: data ? "link" : "primary", disabled: !hasKey, onclick: guard(async () => {
    make.disabled = true;
    make.textContent = "Reading the whole video…";
    try {
      const made = await api(`/videos/${id}/overview`, { method: "POST" });
      if (state.current === id) { state.overview = made; renderTimeline(); }
    } finally { if (state.current === id && state.tab === "chapters") renderTabs(); }
  }) }, data ? "Regenerate" : "Create summary and chapters");
  if (!data) return [h("div", { className: "empty" },
    h("p", {}, "Get a summary and chapters that cover the full video. This makes one model call, or two if the first needs correcting."), make,
    !hasKey && h("p", { className: "hint" }, "Needs an API key."))];
  return [
    h("p", { className: "summary" }, data.summary),
    h("ol", { className: "chapters" }, data.chapters.map((c) => h("li", {}, stamp(id, c.start, c.segment_id), h("div", {}, h("strong", {}, c.title), c.summary && h("p", {}, c.summary))))),
    data.questions.length > 0 && h("div", { className: "suggest" }, h("h3", {}, "Questions this video can answer"), data.questions.map(suggestion)),
    h("p", { className: "hint" }, "Written by the model from the transcript and descriptions. Play a chapter to check it. ", make),
  ];
}

function visualsPanel() {
  const id = state.current, described = state.segments.filter((s) => s.visual), missing = state.segments.length - described.length;
  const add = missing > 0 && h("div", { className: "empty" },
    h("p", {}, `${missing} of ${state.segments.length} sections have no visual description, so search covers only their speech.`),
    h("button", { type: "button", className: "primary", disabled: !state.health.provider_configured, onclick: guard(() => act({ id }, "visuals")) }, "Describe what’s on screen"),
    h("p", { className: "hint" }, state.health.provider_configured ? "Sends sampled frames to your model provider and uses budget." : "Needs an API key."));
  return [add, h("ol", { className: "cues" }, described.map((s) => h("li", { className: "cue" }, stamp(id, s.start, s.id), h("span", {}, s.visual))))].filter(Boolean);
}

function searchPanel() {
  const { query, results } = state.search;
  if (!results.length) return [h("p", { className: "empty" }, `Nothing found for “${query}”.`)];
  const list = (items) => h("ol", { className: "cues" }, items.map((r) => h("li", { className: "cue" }, stamp(r.video_id, r.start, r.segment_id),
    h("span", {}, r.text || r.visual, h("small", {}, r.title)))));
  const exact = results.filter((r) => r.matched_words), related = results.filter((r) => !r.matched_words);
  return [
    exact.length > 0 && h("h3", {}, `Mentions of “${query}”`), exact.length > 0 && list(exact),
    related.length > 0 && h("h3", {}, "Possibly related"), related.length > 0 && list(related),
  ].filter(Boolean);
}

$("search").addEventListener("submit", guard(async (e) => {
  e.preventDefault();
  const query = $("search-input").value.trim();
  if (query.length < 2) return;
  if (!ready().length) throw new Error("Add a video first. Search works once it’s ready.");
  state.search = { query, results: await api("/search", { method: "POST", json: { query } }) };
  state.tab = "search";
  go("watch");
  renderTabs();
}));

/* Asking */

function renderScope() {
  const titles = [...state.scope].map((id) => byId(id)?.title).filter(Boolean);
  $("scope").textContent = !titles.length ? "Tick a ready video in the library to ask about it."
    : titles.length === 1 ? `Asking about ${titles[0]}` : `Asking about ${titles.length} videos`;
  if (state.health) $("send").disabled = !state.asking && !(state.health.provider_configured && titles.length);
}

const suggestion = (text) => h("button", { type: "button", className: "suggestion", onclick: () => {
  go("ask");
  $("question").value = text;
  $("question").focus();
} }, text);

function step(event) {
  const phrases = {
    thinking: "Deciding what to look at",
    writing: "Writing the answer",
    repairing: "Fixing citations that didn’t check out",
    searched: `Searched for “${event.query}”`,
  };
  if (event.stage !== "inspected") return phrases[event.stage];
  return `Watched ${clock(event.start)} to ${clock(event.end)} of ${event.title}`;
}

$("composer").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (state.asking) return state.asking.abort();
  const question = $("question").value.trim();
  if (question.length < 3) return;
  const last = state.thread.findLast((t) => t.answer);
  const turn = { question, video_ids: [...state.scope], steps: [], answer: null, error: null };
  state.thread.push(turn);
  state.asking = new AbortController();
  $("question").value = "";
  $("send").textContent = "Stop";
  renderThread(true);
  try {
    turn.answer = await askStream(
      { question, video_ids: turn.video_ids, variant: $("variant").value, previous_id: last?.answer.trace_id ?? null },
      state.asking.signal,
      (event) => { turn.steps.push(event); renderThread(true); });
    mark(turn.answer);
  } catch (error) {
    turn.error = error.name === "AbortError" ? "Stopped." : error.message;
    $("question").value ||= question;
  }
  state.asking = null;
  $("send").textContent = "Ask";
  renderScope();
  renderThread(true);
  refresh();
});
$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && !state.asking) {
    e.preventDefault();
    $("composer").requestSubmit();
  }
});

function mark(answer) {
  state.marks = answer.sources;
  renderTimeline();
}

function renderThread(scroll = false) {
  $("fresh").hidden = !state.thread.length;
  $("thread").replaceChildren(...(state.thread.length ? state.thread.map(renderTurn) : [
    h("div", { className: "suggest" }, h("p", {}, "Every claim links to the moment that supports it."),
      ["What are the key takeaways?", "Explain the main diagram", "What examples are given?"].map(suggestion))]));
  if (scroll) $("thread").lastElementChild.scrollIntoView({ block: "nearest" });
}

function renderTurn(turn) {
  const { answer } = turn;
  const steps = turn.steps.filter((s, i) => s.stage !== "thinking" || i === turn.steps.length - 1).map(step);
  return h("article", { className: "turn" },
    h("h3", {}, turn.question),
    !answer && !turn.error && h("ul", { className: "steps" }, (steps.length ? steps : ["Starting"]).map((s) => h("li", {}, s))),
    turn.error && h("p", { className: "error" }, turn.error),
    answer && renderAnswer(turn));
}

function renderAnswer(turn) {
  const { answer } = turn;
  const sources = new Map(answer.sources.map((s) => [s.segment_id, s]));
  const several = new Set(answer.sources.map((s) => s.video_id)).size > 1;
  const frames = answer.sources.filter((s) => s.frame_urls.length);
  return h("div", { className: "answer" },
    h("p", { className: `verdict ${answer.status}` }, VERDICT[answer.status]),
    answer.claims.map((claim) => h("div", { className: "claim" },
      h("p", {}, claim.text, " ", claim.segment_ids.map((id) => {
        const s = sources.get(id), start = claim.quote_segment_id === id ? claim.quote_start : s.start;
        return h("span", { className: "cite" }, stamp(s.video_id, start, id), several && h("small", {}, s.title));
      })),
      claim.quote && h("blockquote", { title: "Matched word for word in the transcript" }, `“${claim.quote}”`))),
    answer.limitations && h("p", { className: "limits" }, answer.limitations),
    frames.length > 0 && h("details", {}, h("summary", {}, "Frames inspected"),
      frames.map((s) => h("div", { className: "frames" }, s.frame_urls.map((url, i) => {
        const time = s.frame_times[i] ?? s.start;
        return h("button", { type: "button", "aria-label": `Play from ${clock(time)}`, onclick: () => seek(s.video_id, time, s.segment_id) },
          h("img", { src: url, alt: "", loading: "lazy" }), h("span", {}, clock(time)));
      })))),
    h("p", { className: "hint" }, `${answer.usage.latency_seconds.toFixed(0)} s · ${euros(answer.usage.estimated_eur)} · `,
      h("button", { type: "button", className: "link", onclick: guard(() => copy(turn)) }, "Copy with citations")));
}

async function copy({ question, answer }) {
  const urls = new Map();
  for (const id of new Set(answer.sources.map((s) => s.video_id))) urls.set(id, (await api(`/videos/${id}`)).url);
  const sources = new Map(answer.sources.map((s) => [s.segment_id, s]));
  const cite = (claim, id) => {
    const s = sources.get(id), t = Math.floor(claim.quote_segment_id === id ? claim.quote_start : s.start);
    const label = `${s.title}, ${clock(t)}`.replace(/[[\]]/g, "");
    const url = urls.get(s.video_id);
    if (!url || !/^https:\/\/((www\.|m\.)?youtube\.com|youtu\.be)\//.test(url)) return `(${label})`;
    const link = new URL(url);
    link.searchParams.set("t", `${t}s`);
    return `([${label}](${link}))`;
  };
  const lines = [`**${question}**`, "", ...answer.claims.map((c) =>
    `- ${c.text} ${c.segment_ids.map((id) => cite(c, id)).join(" ")}${c.quote ? `\n  > “${c.quote}”` : ""}`)];
  if (answer.limitations) lines.push("", `_${answer.limitations}_`);
  await navigator.clipboard.writeText(lines.join("\n"));
  toast("Copied as Markdown");
}

$("fresh").addEventListener("click", () => {
  state.asking?.abort();
  state.thread = [];
  state.marks = [];
  renderTimeline();
  renderThread();
  $("question").focus();
});

$("history").addEventListener("click", guard(async () => {
  const answers = await api("/answers");
  const known = new Map(answers.map((a) => [a.id, a]));
  const restore = (a) => {
    const chain = [];
    for (let at = a; at; at = known.get(at.previous_id)) chain.unshift(at);
    state.thread = chain.map((x) => ({ question: x.question, video_ids: x.video_ids, steps: [], answer: x.body, error: null }));
    mark(a.body);
    renderThread(true);
  };
  $("fresh").hidden = false;
  $("thread").replaceChildren(answers.length
    ? h("ul", { className: "past" }, answers.map((a) => h("li", {},
      h("button", { type: "button", onclick: () => restore(a) }, h("strong", {}, a.question),
        h("small", {}, new Date(a.created * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }))),
      h("button", { type: "button", className: "link quiet", "aria-label": `Delete answer to ${a.question}`, onclick: guard(async (e) => {
        const row = e.target.closest("li");
        await api(`/answers/${a.id}`, { method: "DELETE" });
        row.remove();
      }) }, "Delete"))))
    : h("p", { className: "empty" }, "Your answers will be saved here."));
}));

/* Adding videos */

const adder = $("adder");
function showAdder(file) {
  $("add-form").reset();
  $("visuals").checked = state.health?.provider_configured ?? true;
  $("add-error").hidden = true;
  if (file) {
    const transfer = new DataTransfer();
    transfer.items.add(file);
    $("file").files = transfer.files;
  }
  renderFile();
  if (!adder.open) adder.showModal();
}
function renderFile() {
  const file = $("file").files[0];
  $("file-name").textContent = file ? file.name : "Choose a video or drop it here";
  $("url").disabled = Boolean(file);
  $("subs-field").hidden = !file;
}
$("file").addEventListener("change", renderFile);
$("add").addEventListener("click", () => showAdder());
$("welcome-add").addEventListener("click", () => showAdder());
for (const b of document.querySelectorAll("[data-close]")) b.addEventListener("click", () => adder.close());
document.addEventListener("dragover", (e) => { if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); document.body.classList.add("dragging"); } });
document.addEventListener("dragleave", (e) => { if (!e.relatedTarget) document.body.classList.remove("dragging"); });
document.addEventListener("drop", (e) => {
  document.body.classList.remove("dragging");
  if (!e.dataTransfer.files.length) return;
  e.preventDefault();
  showAdder(e.dataTransfer.files[0]);
});

$("add-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = $("file").files[0], url = $("url").value.trim(), visuals = $("visuals").checked;
  const fail = (message) => { $("add-error").textContent = message; $("add-error").hidden = false; };
  if (!file && !url) return fail("Choose a video file or paste a link.");
  if (file && file.size > 500_000_000) return fail("This file is over 500 MB.");
  $("add-error").hidden = true;
  $("add-submit").disabled = true;
  try {
    if (file) {
      const form = new FormData();
      form.append("file", file);
      if ($("subs").files[0]) form.append("subtitles", $("subs").files[0]);
      form.append("visuals", String(visuals));
      $("upload").hidden = false;
      await upload(form, (fraction) => { $("upload").value = fraction; });
    } else await api("/videos/link", { method: "POST", json: { url, visuals } });
    adder.close();
    go("library");
    await refresh();
  } catch (error) { fail(error.message); } finally {
    $("add-submit").disabled = false;
    $("upload").hidden = true;
  }
});

/* Page */

for (const b of document.querySelectorAll("[data-go]")) b.addEventListener("click", () => go(b.dataset.go));
const theme = localStorage.getItem("theme");
if (theme) document.documentElement.dataset.theme = theme;
$("theme").addEventListener("click", () => {
  const dark = getComputedStyle(document.documentElement).getPropertyValue("--dark").trim() === "1";
  document.documentElement.dataset.theme = dark ? "light" : "dark";
  localStorage.setItem("theme", document.documentElement.dataset.theme);
});
document.addEventListener("keydown", (e) => {
  if (e.key === "/" && !e.target.matches("input, textarea, select") && !document.querySelector("dialog[open]")) {
    e.preventDefault();
    $("search-input").focus();
  }
});
go("watch");
renderThread();
guard(refresh)();
