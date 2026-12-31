import { $, api, askStream, clock, euros, guard, h, icon, plural, toast } from "./lib.js";
import { byId, go, hasKey, ready, state } from "./state.js";
import { jump, open, setMarks } from "./details.js";
import { refresh } from "./app.js";

let thread = []; // Turns: {question, video_ids, variant, steps, answer, error, node}.
let asking = null, showingHistory = false;

/* Which videos a question covers */

export function renderScope() {
  for (const id of state.scope) if (byId(id)?.state !== "ready") state.scope.delete(id);
  const all = ready(), chosen = all.filter((v) => state.scope.has(v.id));
  const label = !chosen.length ? (all.length ? "Choose videos to ask about" : "Ask once a video is ready")
    : chosen.length === 1 ? `About: ${chosen[0].title}` : chosen.length === all.length ? `About: all ${all.length} videos` : `About: ${chosen.length} videos`;
  $("scope").querySelector("summary").textContent = label;
  const pick = (ids) => { state.scope = new Set(ids.slice(0, 20)); state.manualScope = true; renderScope(); };
  const box = (text, checked, change, className = "") => h("label", { className }, h("input", { type: "checkbox", checked, onchange: change }), text);
  $("scope-list").replaceChildren(
    all.length > 1 ? box(all.length > 20 ? "Newest 20 videos" : "All videos", chosen.length === Math.min(20, all.length), (e) => pick(e.target.checked ? all.map((v) => v.id) : []), "all") : "",
    ...all.map((v) => box(v.title, state.scope.has(v.id), (e) => pick(e.target.checked ? [...state.scope, v.id] : [...state.scope].filter((id) => id !== v.id)))));
  $("scope").classList.toggle("none", !all.length);
  if (!all.length) $("scope").open = false;
  renderSend();
}
function renderSend() {
  $("send").textContent = asking ? "Stop" : "Ask";
  $("send").disabled = !asking && !(hasKey() && state.scope.size && $("question").value.trim().length > 2);
}
document.addEventListener("click", (e) => { if (!$("scope").contains(e.target)) $("scope").open = false; });
$("scope").addEventListener("keydown", (e) => { if (e.key === "Escape") { $("scope").open = false; $("scope").querySelector("summary").focus(); } });

/* Conversation */

export const suggestion = (text) => h("button", { type: "button", onclick: () => {
  go("ask");
  $("question").value = text;
  $("question").focus();
  renderSend();
} }, text);

export function renderEmpty() {
  if (thread.length || showingHistory) return;
  const own = state.overview?.questions?.length ? state.overview.questions : ["What are the key takeaways?", "What is shown in the main diagram?", "What examples are given?"];
  $("thread").replaceChildren(h("div", { className: "intro" }, h("h3", {}, "What do you want to know?"), h("p", {}, "Every claim comes with the moment that backs it up, so you can check it yourself.")),
    ready().length ? h("div", { className: "suggest" }, own.map(suggestion)) : "");
}

function showThread() {
  showingHistory = false;
  $("history").textContent = "History";
  $("fresh").hidden = !thread.length;
  if (!thread.length) return renderEmpty();
  $("thread").replaceChildren(...thread.map((turn) => turn.node || draw(turn)));
}

// Redraws one turn, leaving earlier answers and anything opened inside them untouched.
function draw(turn) {
  const old = turn.node;
  turn.node = h("article", { className: "turn" }, h("h3", {}, turn.question),
    turn.answer ? renderAnswer(turn) : turn.error ? renderProblem(turn) : renderSteps(turn, true));
  if (old?.isConnected) old.replaceWith(turn.node);
  return turn.node;
}

function renderSteps(turn, live) {
  const steps = turn.steps.filter((s, i) => !["thinking", "writing"].includes(s.stage) || (live && i === turn.steps.length - 1));
  const text = (s) => ({
    thinking: "Deciding where to look",
    writing: "Writing the answer",
    repairing: "Correcting citations that didn’t check out",
    revising: "Looking for exact evidence for every claim",
    reading: "Reading the full transcripts",
    searched: `Searched for “${s.query}”`,
    inspected: `Looked at ${clock(s.start)} to ${clock(s.end)}${turn.video_ids.length > 1 ? ` in ${s.title}` : ""}`,
  })[s.stage];
  return h("ol", { className: "steps" }, (steps.length ? steps : [{ stage: "thinking" }]).map((s, i, all) => h("li", { className: live && i === all.length - 1 ? "live" : "" }, text(s),
    s.stage === "inspected" && h("div", { className: "strip" }, Array.from({ length: s.frames }, (_, n) => h("img", { src: `/segments/${s.segment_id}/frames/${n}`, alt: "" }))))));
}

function renderProblem(turn) {
  return h("div", { className: "problem", role: "alert" }, h("p", {}, turn.error), h("button", { type: "button", disabled: Boolean(asking), onclick: () => {
    if (asking) return;
    thread = thread.filter((t) => t !== turn);
    ask(turn.question, turn.video_ids, turn.variant);
  } }, "Try again"));
}

// Every piece of evidence in an answer, numbered once for its card, its pin and copied text.
// quote: words found in the transcript. frame: a frame the model pointed to. section: only an
// interval was cited, so nothing shows exactly where the support is.
function evidence(answer) {
  const sources = new Map(answer.sources.map((s) => [s.segment_id, s]));
  let number = 0;
  return answer.claims.map((claim) => {
    const items = claim.segment_ids.flatMap((id) => {
      const source = sources.get(id), found = [];
      if (claim.quote_segment_id === id) {
        const distance = (t) => Math.abs(t - claim.quote_start);
        const frame = source.frame_times.reduce((best, t, i, all) => (distance(t) < distance(all[best]) ? i : best), 0);
        found.push({ kind: "quote", start: claim.quote_start, end: claim.quote_end, frame });
      }
      for (const f of claim.frames || []) if (f.segment_id === id) found.push({ kind: "frame", start: f.time, end: f.time, frame: f.index });
      if (!found.length) found.push({ kind: "section", start: source.start, end: source.end });
      return found.map((item) => ({ ...item, source, claim, number: ++number }));
    });
    const exact = items.some((item) => item.kind !== "section");
    return items.map((item, i) => ({ ...item, loose: !exact, last: items[i + 1]?.source !== item.source }));
  });
}

function renderAnswer(turn) {
  const { answer } = turn, proofs = evidence(answer);
  const several = turn.video_ids.length > 1, loose = proofs.filter((items) => items[0].loose).length;
  const verdict = { supported: plural(answer.sources.length, "section") + " cited", partial: "Partial answer", insufficient_evidence: "Not enough evidence in the video" }[answer.status];
  const frames = answer.sources.filter((s) => s.frame_urls.length);
  return h("div", {},
    h("p", { className: `verdict ${answer.status}` }, verdict, loose > 0 && `, ${plural(loose, "claim")} without exact evidence`),
    answer.claims.map((claim, i) => h("div", { className: "claim" }, h("p", {}, claim.text),
      h("div", { className: "proofs" }, proofs[i].flatMap((item) => proof(turn, item, several))))),
    answer.limitations && h("p", { className: "limits" }, answer.limitations),
    frames.length > 0 && h("details", { className: "more" }, h("summary", {}, `All ${frames.reduce((n, s) => n + s.frame_urls.length, 0)} frames examined`),
      frames.map((s) => h("div", { className: "strip" }, s.frame_urls.map((src, i) => h("button", {
        type: "button", "aria-label": `Play from ${clock(s.frame_times[i] ?? s.start)}`, onclick: () => jump(s.video_id, s.frame_times[i] ?? s.start, s.segment_id),
      }, h("img", { src, alt: "", loading: "lazy" })))))),
    turn.steps.length > 0 && h("details", { className: "more" }, h("summary", {}, "How this was found"), renderSteps(turn, false)),
    h("p", { className: "foot" }, `${Math.max(1, Math.round(answer.usage.latency_seconds))} s, about ${euros(answer.usage.estimated_eur)}. `,
      h("button", { type: "button", className: "link", onclick: guard(() => copy(turn)) }, "Copy with citations")));
}

// A card shows the words or the frame that was cited. Without either, it says so and shows no
// picture, since any frame picked for it would suggest support nobody checked.
function proof(turn, { kind, source, claim, number, start, end, frame, loose, last }, several) {
  const section = `${clock(source.start)} to ${clock(source.end)}`, picture = kind !== "section" && source.frame_urls[frame];
  const said = {
    quote: () => h("q", {}, claim.quote),
    frame: () => h("span", {}, `Shown at ${clock(start)}`),
    section: () => h("span", {}, loose ? `No exact quote or frame. Check ${section} yourself` : `Also cites ${section}`),
  }[kind]();
  const button = h("button", { type: "button", className: `proof ${kind}${loose ? " loose" : ""}`, "aria-label": `Play ${several ? `${source.title} ` : ""}from ${clock(start)}: ${said.textContent}`, onclick: () => {
    for (const other of $("thread").querySelectorAll(".proof[aria-current]")) other.removeAttribute("aria-current");
    button.setAttribute("aria-current", "true");
    setMarks(marksOf(turn.answer));
    jump(source.video_id, start, source.segment_id);
  } },
  picture && h("span", { className: "thumb" }, h("img", { src: picture, alt: "", loading: "lazy" }), h("span", { className: "time" }, clock(start))),
  h("span", { className: "words" }, h("b", { className: "number", "aria-hidden": "true" }, number), said,
    kind === "quote" && !picture && h("span", { className: "time" }, clock(start)), several && h("small", {}, source.title)));
  if (kind !== "frame" || !last) return button;
  return [button, h("button", { type: "button", className: "link context", onclick: () => jump(source.video_id, source.start, source.segment_id) }, `Play the whole section, ${section}`)];
}

const marksOf = (answer) => evidence(answer).flat().map(({ source, claim, kind, start, end, loose }) => ({
  video_id: source.video_id, segment_id: source.segment_id, start, end, loose, quoted: kind === "quote", text: kind === "quote" ? claim.quote : claim.text,
}));

async function ask(question, video_ids, variant) {
  const previous = thread.findLast((t) => t.answer);
  const turn = { question, video_ids, variant, steps: [], answer: null, error: null };
  thread.push(turn);
  asking = new AbortController();
  const mine = asking;
  renderSend();
  showThread();
  const reveal = () => { if (turn.node.isConnected) $("thread").scrollTo({ top: turn.node.offsetTop - $("thread").offsetTop - 8 }); };
  reveal();
  $("announce").textContent = "Looking for evidence";
  try {
    turn.answer = await askStream({ question, video_ids, variant, previous_id: previous?.answer.trace_id ?? null }, mine.signal, (event) => { turn.steps.push(event); draw(turn); reveal(); });
  } catch (error) {
    turn.error = error.name === "AbortError" ? "Stopped before an answer was ready." : error.message;
  }
  if (asking === mine) asking = null;
  draw(turn);
  if (thread.includes(turn)) {
    if (turn.answer) setMarks(marksOf(turn.answer));
    reveal();
    $("announce").textContent = turn.answer ? "Answer ready" : turn.error;
  }
  renderSend();
  refresh();
}

$("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  if (asking) return asking.abort();
  const question = $("question").value.trim();
  if ($("send").disabled) return;
  $("question").value = "";
  grow();
  if (matchMedia("(hover: none)").matches) $("question").blur(); // Puts the on-screen keyboard away.
  ask(question, [...state.scope], $("variant").value);
});
// Browsers without field-sizing need the box measured to grow with its text.
function grow() {
  if (CSS.supports("field-sizing", "content")) return;
  $("question").style.height = "auto";
  $("question").style.height = `${$("question").scrollHeight + 2}px`;
}
$("question").addEventListener("input", () => { grow(); renderSend(); });
$("question").addEventListener("keydown", (e) => {
  if (e.key !== "Enter" || e.shiftKey || e.isComposing) return;
  e.preventDefault();
  if (!asking) $("composer").requestSubmit();
});

function clear() {
  asking?.abort();
  thread = [];
  setMarks([]);
}
$("fresh").addEventListener("click", () => { clear(); showThread(); $("question").focus(); });
export function forget(id) {
  if (!thread.some((t) => t.video_ids.includes(id))) return;
  clear();
  showThread();
}

/* History: one entry per conversation, opened at its latest answer. */

$("history").addEventListener("click", guard(async () => {
  if (showingHistory) return showThread();
  const answers = await api("/answers?limit=200");
  const known = new Map(answers.map((a) => [a.id, a])), continued = new Set(answers.map((a) => a.previous_id));
  const chain = (a) => { const turns = []; for (let at = a; at; at = known.get(at.previous_id)) turns.unshift(at); return turns; };
  showingHistory = true;
  $("history").textContent = "Back";
  $("fresh").hidden = true;
  const rows = answers.filter((a) => !continued.has(a.id)).map((a) => {
    const turns = chain(a), when = new Date(a.created * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
    const row = h("li", {},
      h("button", { type: "button", onclick: guard(async () => {
        clear();
        thread = turns.map((t) => ({ question: t.question, video_ids: t.video_ids, variant: t.variant, steps: [], answer: t.body, error: null }));
        state.scope = new Set(a.video_ids);
        state.manualScope = true;
        renderScope();
        showThread();
        const first = a.body.sources[0]?.video_id || a.video_ids[0];
        await open(first);
        setMarks(marksOf(a.body));
      }) }, h("strong", {}, turns[0].question), h("small", {}, `${when}${turns.length > 1 ? `, ${plural(turns.length, "question")}` : ""}`)),
      h("button", { type: "button", className: "bare", "aria-label": `Delete conversation: ${turns[0].question}`, onclick: guard(async () => {
        for (const t of turns.reverse()) await api(`/answers/${t.id}`, { method: "DELETE" });
        row.remove();
      }) }, icon("trash")));
    return row;
  });
  $("thread").replaceChildren(rows.length ? h("ul", { className: "past" }, rows) : h("p", { className: "verdict" }, "Your answers are saved here."));
}));

async function copy({ question, answer }) {
  const urls = new Map();
  for (const id of new Set(answer.sources.map((s) => s.video_id))) urls.set(id, (await api(`/videos/${id}`)).url);
  const cite = ({ source, kind, start, end }) => {
    const t = Math.floor(start), url = urls.get(source.video_id);
    const label = `${source.title}, ${clock(t)}${kind === "section" ? ` to ${clock(end)}` : ""}`.replace(/[[\]]/g, "");
    if (!url || !/^https:\/\/((www\.|m\.)?youtube\.com|youtu\.be)\//.test(url)) return `(${label})`;
    const link = new URL(url);
    link.searchParams.set("t", `${t}s`);
    return `([${label}](${link}))`;
  };
  const lines = [`**${question}**`, "", ...evidence(answer).map((items) => {
    const { claim, loose } = items[0];
    return `- ${claim.text} ${items.map(cite).join(" ")}${loose ? " _(no exact quote or frame)_" : ""}${claim.quote ? `\n  > “${claim.quote}”` : ""}`;
  })];
  if (answer.limitations) lines.push("", `_${answer.limitations}_`);
  await navigator.clipboard.writeText(lines.join("\n"));
  toast("Copied as Markdown");
}
