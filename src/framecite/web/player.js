import { $, clock, h, icon } from "./lib.js";
import { byId, state } from "./state.js";
import { light } from "./glow.js";

const player = $("player");
let source = null; // Video whose media is loaded.
let offset = 0; // Position of a converted clip within its video.
let unplayable = false;
let captions = null;
let wanted = null; // Last requested moment, retried as a clip if the format proves unplayable.
const watchers = [];

export const onTime = (fn) => watchers.push(fn);
export const now = () => player.currentTime + offset;
const duration = () => byId(state.current)?.duration || 0;

export function unload() {
  source = null;
  player.removeAttribute("src");
  player.load(); // Closes the connection so the server can delete the file.
}

export function load(id) {
  if (source === id) return;
  source = id;
  wanted = null;
  offset = 0;
  unplayable = false;
  $("unplayable").hidden = true;
  player.poster = `/videos/${id}/poster`;
  player.src = `/videos/${id}/media`;
  light(id);
  drawFilm(id);
}

// Moves within the loaded video. Formats the browser can't decode play as converted clips.
export async function seek(time, { segment, play = false } = {}) {
  time = Math.min(Math.max(0, time), Math.max(0, duration() - 0.1));
  wanted = { time, segment, play };
  if (unplayable) {
    const clip = state.segments.find((s) => s.id === segment) || state.segments.find((s) => time >= s.start && time < s.end);
    if (clip && !player.src.endsWith(`/segments/${clip.id}/clip`)) {
      offset = clip.start;
      $("unplayable").hidden = true;
      player.src = `/segments/${clip.id}/clip`;
      drawCaptions();
    }
  }
  player.currentTime = Math.max(0, time - offset);
  tick();
  if (play) await player.play().catch(() => {}); // Autoplay may be refused; the seek still applies.
}

function checkPlayable() {
  if (!player.getAttribute("src")?.endsWith("/media")) return;
  // Some formats load without an error but play sound only, leaving the picture black.
  unplayable = Boolean(player.error) || player.videoWidth === 0;
  $("unplayable").hidden = !unplayable;
  if (unplayable && wanted) seek(wanted.time, wanted);
}
player.addEventListener("error", checkPlayable);
player.addEventListener("loadedmetadata", checkPlayable);

/* Timeline: a filmstrip carrying chapters, progress and the numbered moments of the answer. */

const FRAMES = 12; // In the server's filmstrip image.
function drawFilm(id) {
  $("film").replaceChildren(...Array.from({ length: FRAMES }, (_, i) => {
    const img = h("img", { src: `/videos/${id}/filmstrip`, alt: "", onerror: () => img.remove() });
    img.style.setProperty("--frame", i);
    return h("span", {}, img);
  }));
}

const percent = (time) => `${(100 * Math.min(time, duration())) / (duration() || 1)}%`;
let rest;
export function drawScrubber() {
  const place = (className, start, end) => {
    const node = h("span", { className });
    node.style.left = percent(start);
    if (end !== undefined) node.style.width = `calc(${percent(end)} - ${percent(start)})`;
    return node;
  };
  rest = place("rest", 0);
  $("seek").max = duration();
  const marks = state.marks.map((m, i) => ({ ...m, number: i + 1 })).filter((m) => m.video_id === state.current);
  $("lanes").replaceChildren(rest,
    ...(state.overview?.chapters || []).slice(1).map((c) => place("cut", c.start)),
    ...marks.map((m) => place(`cited${m.loose ? " loose" : ""}`, m.start, m.end)), ...pins(marks, place));
  tick();
}

// Numbers match the evidence cards. Moments too close to label apart share a pin.
function pins(marks, place) {
  const groups = [], room = (26 / ($("lanes").clientWidth || 700)) * duration();
  for (const m of [...marks].sort((a, b) => a.start - b.start)) {
    const last = groups.at(-1);
    if (last && m.start - last[0].start < room) last.push(m);
    else groups.push([m]);
  }
  return groups.map((group) => {
    const pin = place(`pin${group.every((m) => m.loose) ? " loose" : ""}`, group[0].start);
    pin.textContent = group.map((m) => m.number).sort((a, b) => a - b).join(", ");
    pin.addEventListener("click", () => seek(group[0].start, { segment: group[0].segment_id, play: true }));
    return pin;
  });
}
new ResizeObserver(() => { if (source) drawScrubber(); }).observe($("lanes"));

const chapterAt = (time) => state.overview?.chapters.findLast((c) => c.start <= time);
function tick() {
  if (!rest || !duration()) return;
  const time = now(), chapter = chapterAt(time);
  rest.style.left = percent(time);
  if (document.activeElement !== $("seek") || !dragging) $("seek").value = time;
  $("seek").setAttribute("aria-valuetext", `${clock(time)} of ${clock(duration())}`);
  $("time").textContent = `${clock(time)} / ${clock(duration())}`;
  $("chapter").hidden = !chapter;
  if (chapter && $("chapter").textContent !== chapter.title) $("chapter").replaceChildren(h("span", {}, chapter.title));
  for (const fn of watchers) fn(time);
}
player.addEventListener("timeupdate", tick);
player.addEventListener("seeked", tick);

let dragging = false;
$("seek").addEventListener("pointerdown", () => { dragging = true; });
$("seek").addEventListener("pointerup", () => { dragging = false; });
$("seek").addEventListener("input", (e) => seek(Number(e.target.value)));
$("scrub").addEventListener("pointermove", (e) => {
  if (e.pointerType === "touch") return;
  const box = $("scrub").getBoundingClientRect();
  const time = (Math.min(Math.max(0, e.clientX - box.left), box.width) / box.width) * duration();
  const slack = duration() / box.width * 4;
  const mark = state.marks.find((m) => m.video_id === state.current && time >= m.start - slack && time <= m.end + slack);
  const chapter = chapterAt(time), peek = $("peek");
  peek.replaceChildren(h("span", { className: "time" }, clock(time)), " ", mark ? h(mark.quoted ? "mark" : "span", {}, mark.text.length > 90 ? `${mark.text.slice(0, 90)}…` : mark.text) : chapter?.title || "");
  peek.hidden = false;
  const half = peek.offsetWidth / 2;
  peek.style.left = `${Math.min(Math.max(half, e.clientX - box.left), box.width - half)}px`;
});
$("scrub").addEventListener("pointerleave", () => { $("peek").hidden = true; });

export function stepMark(direction) {
  const marks = state.marks.filter((m) => m.video_id === state.current).sort((a, b) => a.start - b.start), time = now();
  const next = direction > 0 ? marks.find((m) => m.start > time + 0.5) : marks.findLast((m) => m.start < time - 2);
  if (next) seek(next.start, { segment: next.segment_id, play: true });
}

/* Buttons */

export const toggle = () => (player.paused ? player.play().catch(() => {}) : player.pause());
export const nudge = (seconds) => seek(now() + seconds);
export function mute() {
  player.muted = !player.muted;
}
export function fullscreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else if ($("screen").requestFullscreen) $("screen").requestFullscreen();
  else player.webkitEnterFullscreen?.(); // iPhone allows full screen on the video only.
}
const setButton = (id, name, label) => {
  $(id).replaceChildren(icon(name));
  $(id).setAttribute("aria-label", label);
};
for (const event of ["play", "pause"]) player.addEventListener(event, () => setButton("toggle", player.paused ? "play" : "pause", player.paused ? "Play" : "Pause"));
player.addEventListener("volumechange", () => {
  setButton("mute", player.muted ? "muted" : "sound", "Mute");
  $("mute").setAttribute("aria-pressed", String(player.muted));
});
player.addEventListener("click", toggle);
$("toggle").addEventListener("click", toggle);
$("rewind").addEventListener("click", () => nudge(-10));
$("mute").addEventListener("click", mute);
$("full").addEventListener("click", fullscreen);
const setSpeed = (value) => { player.defaultPlaybackRate = player.playbackRate = Number(value); };
$("speed").value = localStorage.getItem("speed") || "1";
setSpeed($("speed").value);
$("speed").addEventListener("change", (e) => { setSpeed(e.target.value); localStorage.setItem("speed", e.target.value); });

/* Captions come from the transcript, so every video has them. */

export function drawCaptions() {
  captions ||= player.addTextTrack("captions", "Transcript", "en");
  captions.mode = "hidden"; // Cues are only readable while the track is enabled.
  for (const cue of [...captions.cues]) captions.removeCue(cue);
  for (const c of state.cues) if (c.end > offset) captions.addCue(new VTTCue(Math.max(0, c.start - offset), c.end - offset, c.text));
  showCaptions(localStorage.getItem("captions") === "on");
}
function showCaptions(on) {
  if (captions) captions.mode = on ? "showing" : "hidden";
  $("captions").setAttribute("aria-pressed", String(on));
}
export function toggleCaptions() {
  const on = localStorage.getItem("captions") !== "on";
  localStorage.setItem("captions", on ? "on" : "off");
  showCaptions(on);
}
$("captions").addEventListener("click", toggleCaptions);
