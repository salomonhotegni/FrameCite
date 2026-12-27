import { $, api, euros, guard, toast } from "./lib.js";
import { BUSY, byId, go, hasKey, ready, state } from "./state.js";
import { open, renderProgress, showEmpty } from "./details.js";
import { placeForm, renderForm, renderLibrary } from "./library.js";
import { renderEmpty, renderScope } from "./ask.js";
import * as player from "./player.js";

let timer, started = false, running = Promise.resolve();
// One refresh at a time, so a change is never announced twice.
export function refresh() {
  const next = running.catch(() => {}).then(update);
  running = next;
  return next;
}

async function update() {
  clearTimeout(timer);
  let offline = false;
  try {
    const before = new Map(state.videos.map((v) => [v.id, v.state]));
    [state.videos, state.health] = await Promise.all([api("/videos"), api("/health")]);
    renderHealth();
    placeForm();
    renderLibrary();
    renderScope();
    for (const v of state.videos) {
      const old = before.get(v.id);
      if (!old || old === v.state) continue;
      if (v.id === state.current) await open(v.id, { reload: true });
      else if (v.state === "ready") toast(`“${v.title}” is ready`, { action: "Watch", run: guard(() => { go("watch"); return open(v.id); }) });
      if (v.state === "failed") toast(`“${v.title}” didn’t finish: ${v.error}`, { kind: "error" });
    }
    if (!byId(state.current)) await openFirst();
    renderProgress();
    started = true;
  } catch (error) {
    if (error.code === "library_busy") { /* A deletion is finishing; the next poll will succeed. */ }
    else if (error.code === "offline") { offline = true; notice(error.message); }
    else throw error;
  } finally {
    const working = state.videos.some((v) => v.state in BUSY);
    timer = setTimeout(guard(refresh), working ? 1200 : offline ? 3000 : 8000);
  }
}

async function openFirst() {
  const hash = new URLSearchParams(started ? "" : location.hash.slice(1));
  const wanted = byId(hash.get("v")) || ready()[0] || state.videos[0];
  if (!wanted) return showEmpty();
  await open(wanted.id);
  if (wanted.state === "ready" && Number(hash.get("t"))) await player.seek(Number(hash.get("t")));
}

const notice = (text) => { $("notice").textContent = text; $("notice").hidden = !text; };
let hadKey;
function renderHealth() {
  const { provider, budget } = state.health;
  $("budget").textContent = `${euros(budget.committed_eur)} of ${euros(budget.limit_eur)}`;
  const name = provider === "openai" ? "OPENAI_API_KEY" : "ANTHROPIC_API_KEY";
  notice(hasKey() ? "" : `Transcripts and moment search work now. To ask questions, set ${name} in .env and restart FrameCite.`);
  if (hadKey === hasKey()) return;
  hadKey = hasKey();
  $("visuals").checked = hadKey;
  renderForm();
}

/* Page-wide controls */

for (const button of document.querySelectorAll("[data-go]")) button.addEventListener("click", () => go(button.dataset.go));
for (const button of document.querySelectorAll("[data-close]")) button.addEventListener("click", () => button.closest("dialog").close());
$("keys").addEventListener("click", () => $("shortcuts").showModal());
$("theme").addEventListener("click", () => {
  const root = document.documentElement, dark = getComputedStyle(root).colorScheme === "dark";
  root.dataset.theme = dark ? "light" : "dark";
  localStorage.setItem("theme", root.dataset.theme);
});

const focus = (id) => { $(id).focus(); $(id).select?.(); };
const KEYS = {
  " ": player.toggle, k: player.toggle, j: () => player.nudge(-10), l: () => player.nudge(10),
  ArrowLeft: () => player.nudge(-5), ArrowRight: () => player.nudge(5),
  n: () => player.stepMark(1), p: () => player.stepMark(-1),
  c: player.toggleCaptions, m: player.mute, f: player.fullscreen,
};
document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || document.querySelector("dialog[open]")) return;
  const slider = e.target === $("seek");
  if (!slider && e.target.closest("input, textarea, select")) return;
  if (e.key === " " && e.target.closest("button, summary, a")) return; // Space presses the focused control.
  const action = { "/": () => focus("search-input"), a: () => { go("ask"); focus("question"); }, "?": () => $("shortcuts").showModal() }[e.key]
    || (document.body.dataset.view === "video" && KEYS[e.key]);
  if (!action) return;
  e.preventDefault();
  action();
});

go("watch");
renderEmpty();
renderForm();
guard(refresh)();
