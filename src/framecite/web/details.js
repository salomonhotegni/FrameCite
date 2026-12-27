// Everything in the centre column around the player: opening videos, transcript, chapters, search.
import { $, api, clock, guard, h, plural } from "./lib.js";
import { BUSY, byId, go, hasKey, ready, state } from "./state.js";
import * as player from "./player.js";
import { lamp } from "./glow.js";
import { renderLibrary, act, askDelete } from "./library.js";
import { renderScope, suggestion, renderEmpty } from "./ask.js";

let tab = "transcript", found = null, loaded = null, cueNodes = [], active = -1, following = true, opening = 0;
const view = (name) => { document.body.dataset.view = name; };

export function showEmpty() {
  state.current = loaded = null;
  state.marks = [];
  player.unload();
  lamp();
  view(state.videos.length ? "progress" : "welcome");
  $("progress").replaceChildren(h("h1", {}, "Pick a video"), h("p", {}, "Choose one from your videos to watch it here."));
}

export async function open(id, { reload = false } = {}) {
  const video = byId(id);
  if (!video) throw new Error("That video is no longer in your library.");
  const same = state.current === id;
  if (same && !reload && loaded === id) return;
  if (!same) { state.current = id; loaded = null; }
  if (video.state !== "ready") {
    loaded = null;
    player.unload();
    renderLibrary();
    return renderProgress();
  }
  const turn = ++opening;
  if (!same || document.body.dataset.view !== "video") {
    Object.assign(state, { cues: [], segments: [], overview: null });
    $("title").textContent = video.title;
    $("origin").hidden = true;
    $("panel").replaceChildren(...[92, 100, 84, 60].map((w) => { const n = h("div", { className: "skeleton" }); n.style.width = `${w}%`; return n; }));
    $("tabs").replaceChildren();
    view("video");
    player.load(id);
    history.replaceState(null, "", `#v=${id}`);
    renderLibrary();
  }
  const [detail, cues, segments, overview] = await Promise.all([
    api(`/videos/${id}`), api(`/videos/${id}/transcript`), api(`/videos/${id}/segments`), api(`/videos/${id}/overview`)]);
  if (turn !== opening) return; // Another video was opened meanwhile.
  Object.assign(state, { cues, segments, overview });
  loaded = id;
  if (!state.manualScope) state.scope = new Set([id]);
  $("origin").hidden = !detail.url;
  if (detail.url) $("origin").href = detail.url;
  if (tab === "search" && !same && !found) tab = "transcript";
  following = true;
  player.drawCaptions();
  player.drawScrubber();
  renderTabs();
  renderScope();
  renderEmpty();
}

// The one way to jump to evidence, from anywhere on the page.
export const jump = guard(async (id, time, segment) => {
  if (document.body.dataset.pane === "library") go("watch");
  await open(id);
  following = true;
  history.replaceState(null, "", `#v=${id}&t=${Math.floor(time)}`);
  await player.seek(time, { segment, play: true });
});

/* A video that isn't ready yet */

export function renderProgress() {
  const video = byId(state.current);
  if (!video || video.state === "ready") return;
  view("progress");
  if (video.state === "failed") {
    $("progress").replaceChildren(
      h("h1", {}, video.title),
      h("p", {}, video.error || "Processing didn’t finish."),
      h("div", { className: "row" },
        h("button", { type: "button", className: "primary", onclick: guard(() => act(video, "retry")) }, "Retry"),
        h("button", { type: "button", onclick: guard(() => askDelete(video)) }, "Delete")));
    return;
  }
  const stages = ["transcribing", "captioning", "indexing"];
  if (video.origin !== "upload") stages.unshift("downloading");
  const at = stages.indexOf(video.state);
  $("progress").replaceChildren(
    h("h1", {}, video.title),
    h("p", {}, "You can leave this page. Processing continues while FrameCite is running."),
    h("progress", { max: 1, value: video.progress, "aria-label": "Processing progress" }),
    h("ol", { className: "stages" }, stages.map((s, i) => h("li", { className: i < at ? "done" : i === at ? "now" : "" }, BUSY[s]))),
    video.state !== "deleting" && h("div", { className: "row" }, h("button", { type: "button", onclick: guard(() => act(video, "cancel")) }, "Cancel")) || "");
}

/* Tabs */

const PANELS = { transcript: transcriptPanel, chapters: chaptersPanel, visuals: visualsPanel, search: searchPanel };
export function renderTabs() {
  const tabs = [["transcript", "Transcript"], ["chapters", "Chapters"], ["visuals", "On screen"]];
  if (found) tabs.push(["search", "Search results"]);
  $("tabs").replaceChildren(...tabs.map(([key, label]) => h("button", {
    type: "button", role: "tab", id: `tab-${key}`, "aria-selected": String(tab === key), "aria-controls": "panel",
    tabIndex: tab === key ? 0 : -1, onclick: () => { tab = key; renderTabs(); },
  }, label)));
  $("panel").setAttribute("aria-labelledby", `tab-${tab}`);
  $("follow").hidden = true;
  cueNodes = [];
  active = -1;
  $("panel").replaceChildren(...PANELS[tab]().filter(Boolean));
  $("panel").scrollTop = 0;
  follow(player.now());
}
$("tabs").addEventListener("keydown", (e) => {
  const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (!step) return;
  e.stopPropagation();
  const tabs = [...$("tabs").children];
  tabs[(tabs.indexOf(document.activeElement) + step + tabs.length) % tabs.length].click();
  $("tabs").querySelector("[aria-selected=true]").focus();
});
$("chapter").addEventListener("click", () => { tab = "chapters"; renderTabs(); });

const at = (id, time, segment) => h("button", { type: "button", className: "at", "aria-label": `Play from ${clock(time)}`, onclick: () => jump(id, time, segment) }, clock(time));

// Subtitle cues are fragments; join them into paragraphs that break at sentence ends or pauses.
function paragraphs(cues) {
  const result = [];
  cues.forEach((cue, i) => {
    const last = result.at(-1), before = cues[i - 1];
    const length = last ? cue.start - last[0].start : 0;
    const ended = before && /[.?!]["”’)]?$/.test(before.text.trim());
    if (!last || cue.start - before.end > 4 || (ended && length > 14) || length > 45) result.push([cue]);
    else last.push(cue);
  });
  return result;
}

function transcriptPanel() {
  const id = state.current;
  if (!state.cues.length) return [h("div", { className: "blank" }, "No speech was found in this video.")];
  const nodes = paragraphs(state.cues).map((group) => h("div", { className: "para" }, at(id, group[0].start),
    h("p", {}, group.flatMap((cue) => {
      const node = h("span", { className: "cue", onclick: () => { if (getSelection().isCollapsed) jump(id, cue.start); } }, cue.text.replace(/\s+/g, " ").trim());
      cueNodes.push(node);
      return [node, " "];
    }))));
  paintQuotes();
  return [...nodes, h("p", { className: "foot" }, "Download as ", ["txt", "srt", "vtt"].flatMap((f, i) => [i ? ", " : "", h("a", { href: `/videos/${id}/transcript?format=${f}`, download: "" }, f.toUpperCase())]))];
}

function paintQuotes() {
  const quotes = state.marks.filter((m) => m.quoted && m.video_id === state.current);
  cueNodes.forEach((node, i) => {
    const cue = state.cues[i], middle = (cue.start + cue.end) / 2;
    node.classList.toggle("quoted", quotes.some((q) => middle > q.start && middle < q.end));
  });
}
export function setMarks(marks) {
  state.marks = marks;
  player.drawScrubber();
  paintQuotes();
}

function follow(time) {
  if (tab === "chapters") {
    const index = state.overview?.chapters.findLastIndex((c) => c.start <= time) ?? -1;
    $("panel").querySelectorAll(".chapters li").forEach((li, i) => li.classList.toggle("now", i === index));
  }
  if (!cueNodes.length) return;
  const index = state.cues.findLastIndex((c) => c.start <= time + 0.05);
  if (index !== active) {
    cueNodes[active]?.classList.remove("now");
    cueNodes[index]?.classList.add("now");
    active = index;
    if (following) reveal();
  }
  $("follow").hidden = following || active < 0;
}
player.onTime(follow);
function reveal() {
  const node = cueNodes[active], panel = $("panel");
  if (!node) return;
  const top = node.getBoundingClientRect().top - panel.getBoundingClientRect().top;
  if (top < 30 || top > panel.clientHeight * 0.6) panel.scrollBy({ top: top - panel.clientHeight * 0.3, behavior: Math.abs(top) < 1500 ? "smooth" : "auto" });
}
for (const event of ["wheel", "touchmove"]) $("panel").addEventListener(event, () => { following = false; }, { passive: true });
$("panel").addEventListener("pointerdown", (e) => { if (e.target === $("panel")) following = false; }); // Dragging the scrollbar.
$("panel").addEventListener("keydown", (e) => { if (/^(Page|Home|End|ArrowUp|ArrowDown)/.test(e.key)) following = false; });
$("follow").addEventListener("click", () => { following = true; reveal(); $("follow").hidden = true; });

function chaptersPanel() {
  const id = state.current, data = state.overview;
  const make = h("button", { type: "button", className: data ? "link" : "primary", disabled: !hasKey(), onclick: guard(async () => {
    make.disabled = true;
    make.textContent = "Reading the whole video…";
    try {
      const made = await api(`/videos/${id}/overview`, { method: "POST" });
      if (state.current === id) { state.overview = made; player.drawScrubber(); renderEmpty(); }
    } finally { if (state.current === id && tab === "chapters") renderTabs(); }
  }) }, data ? "Write it again" : "Create chapters");
  if (!data) return [h("div", { className: "blank" },
    h("p", {}, "Get a short summary and chapters covering the whole video. It takes one model call, or two if the first needs correcting."), make,
    !hasKey() && h("small", {}, "Needs an API key."))];
  return [
    h("p", { className: "lead" }, data.summary),
    h("ol", { className: "chapters" }, data.chapters.map((c) => h("li", {}, h("button", { type: "button", onclick: () => jump(id, c.start, c.segment_id) },
      h("span", { className: "time" }, clock(c.start)), h("span", {}, h("strong", {}, c.title), c.summary && h("small", {}, c.summary)))))),
    data.questions.length > 0 && h("div", { className: "suggest" }, h("h3", {}, "Questions this video can answer"), data.questions.map(suggestion)),
    h("p", { className: "foot" }, "Written by the model from the transcript and descriptions, so check anything important against the video. ", make),
  ];
}

function visualsPanel() {
  const id = state.current, described = state.segments.filter((s) => s.visual), missing = state.segments.length - described.length;
  return [
    missing > 0 && h("div", { className: "blank" },
      h("p", {}, described.length ? `${missing} of ${state.segments.length} sections have no description yet.` : "Only speech is searchable so far. Describe the visuals to also find slides, diagrams and actions."),
      h("button", { type: "button", className: "primary", disabled: !hasKey(), onclick: guard(() => act({ id }, "visuals")) }, "Describe what’s on screen"),
      h("small", {}, hasKey() ? "Sends sampled frames to your model provider and uses budget." : "Needs an API key.")),
    ...described.map((s) => h("div", { className: "para seen" }, at(id, s.start, s.id), h("p", {}, s.visual))),
  ];
}

/* Moment search */

const STOP = new Set("the and for are was were with that this what when where how why who does did you your from into about".split(" "));
function highlight(text, query) {
  const terms = (query.toLowerCase().match(/[\p{L}\p{N}]+/gu) || []).filter((w) => w.length > 2 && !STOP.has(w));
  if (!terms.length) return [text];
  return text.split(new RegExp(`(?<![\\p{L}\\p{N}])(${terms.join("|")})(?![\\p{L}\\p{N}])`, "giu")).map((part, i) => (i % 2 ? h("mark", {}, part) : part));
}

function searchPanel() {
  const { query, results } = found;
  if (!results.length) return [h("div", { className: "blank" }, `Nothing found for “${query}”.`)];
  const section = (items) => [...Map.groupBy(items, (r) => r.video_id)].map(([id, rows]) => h("section", { className: "found" }, h("h3", {}, rows[0].title),
    rows.sort((a, b) => a.start - b.start).map((r) => h("div", { className: r.text ? "para" : "para seen" }, at(id, r.start, r.segment_id), h("p", {}, highlight(r.text || r.visual, query))))));
  const exact = results.filter((r) => r.matched_words), related = results.filter((r) => !r.matched_words);
  return [
    ...section(exact),
    related.length > 0 && h("details", { open: !exact.length }, h("summary", { className: "foot" }, exact.length ? `${plural(related.length, "loosely related moment")}` : `No exact mentions of “${query}”. These may be related:`), section(related)),
  ];
}

$("search").addEventListener("submit", guard(async (e) => {
  e.preventDefault();
  const query = $("search-input").value.trim();
  if (query.length < 2) return;
  if (!ready().length) throw new Error("Search works once a video is ready.");
  found = { query, results: await api("/search", { method: "POST", json: { query } }) };
  tab = "search";
  go("watch");
  if (byId(state.current)?.state === "ready") renderTabs();
  else await open(found.results[0]?.video_id || ready()[0].id);
}));
