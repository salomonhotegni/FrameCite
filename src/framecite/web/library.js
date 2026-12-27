import { $, api, clock, guard, h, icon, upload } from "./lib.js";
import { BUSY, byId, go, hasKey, state } from "./state.js";
import { open, showEmpty } from "./details.js";
import { forget } from "./ask.js";
import { refresh } from "./app.js";
import * as player from "./player.js";

/* List: an item is rebuilt only when it changes, so polling never steals focus or hover. */

const items = new Map();
export function renderLibrary() {
  const nodes = state.videos.map((v) => {
    const key = JSON.stringify([v.title, v.state, v.error, v.duration, v.undescribed, v.id === state.current]);
    let item = items.get(v.id);
    if (item?.key !== key) items.set(v.id, (item = { key, node: build(v) }));
    const bar = item.node.querySelector("progress");
    if (bar) bar.value = v.progress;
    return item.node;
  });
  const list = $("videos");
  if (nodes.length !== list.children.length || nodes.some((n, i) => n !== list.children[i])) list.replaceChildren(...nodes);
  for (const id of items.keys()) if (!byId(id)) items.delete(id);
}

function build(v) {
  const isReady = v.state === "ready", busy = v.state in BUSY;
  const note = isReady ? (v.undescribed ? "Speech only" : "") : busy ? BUSY[v.state] : "Didn’t finish";
  return h("li", { className: `video ${v.state}${v.id === state.current ? " current" : ""}` },
    h("button", { type: "button", className: "open", "aria-current": v.id === state.current && "true", onclick: guard(() => { go("watch"); return open(v.id); }) },
      h("span", { className: "thumb" }, isReady && h("img", { src: `/videos/${v.id}/poster`, alt: "", loading: "lazy" }), isReady && h("span", { className: "time" }, clock(v.duration))),
      h("span", { className: "about" }, h("strong", {}, v.title), note && h("small", {}, note), busy && h("progress", { max: 1, value: v.progress, "aria-label": `${v.title} progress` }))),
    !busy && h("button", { type: "button", className: "bare drop", "aria-label": `Delete ${v.title}`, onclick: guard(() => askDelete(v)) }, icon("trash")));
}

export async function act(video, action) {
  await api(`/videos/${video.id}/${action}`, { method: "POST" });
  await refresh();
}

export async function askDelete(video) {
  $("confirm-title").textContent = `Delete “${video.title}”?`;
  $("confirm-text").textContent = "This removes the video, its transcript, and saved answers that used it.";
  const dialog = $("confirm");
  dialog.returnValue = "";
  dialog.showModal();
  await new Promise((resolve) => dialog.addEventListener("close", resolve, { once: true }));
  if (dialog.returnValue !== "yes") return;
  if (state.current === video.id) player.unload(); // Release the file before the server deletes it.
  await api(`/videos/${video.id}`, { method: "DELETE" });
  forget(video.id);
  if (state.current === video.id) showEmpty();
  await refresh();
}

/* Adding: the same form sits in the welcome screen, then in a dialog once there are videos. */

const adder = $("adder"), form = $("add-form");
export function placeForm() {
  const home = $(state.videos.length ? "adder-form" : "welcome-form");
  if (form.parentElement !== home) home.append(form);
}

export function showAdder({ file, url } = {}) {
  reset();
  if (file) {
    const transfer = new DataTransfer();
    transfer.items.add(file);
    $("file").files = transfer.files;
  }
  if (url) $("url").value = url;
  renderForm();
  if (state.videos.length && !adder.open) adder.showModal();
  if (url || file) $("add-submit").focus();
}

function reset() {
  form.reset();
  $("visuals").checked = hasKey();
  $("add-error").hidden = true;
}

export function renderForm() {
  const file = $("file").files[0], link = $("url").value.trim();
  $("file-name").textContent = file ? file.name : "Choose a video or drop it here";
  $("file-hint").textContent = file ? `${(file.size / 1e6).toFixed(file.size < 1e7 ? 1 : 0)} MB. Click to change` : "MP4, MOV or WebM, up to 500 MB and 1 hour";
  $("url-field").hidden = Boolean(file);
  $("subs-field").hidden = !file;
  $("add-submit").disabled = !file && !link;
  $("visuals").disabled = !hasKey();
  $("visuals-hint").textContent = hasKey() ? "Finds slides and diagrams, not just speech. Uses your model budget. You can add it later." : "Needs an API key. You can add it later.";
}
form.addEventListener("input", renderForm);
form.addEventListener("change", renderForm);

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = $("file").files[0], url = $("url").value.trim(), visuals = $("visuals").checked;
  const fail = (message) => { $("add-error").textContent = message; $("add-error").hidden = false; };
  $("add-error").hidden = true;
  if (!file && !/^https:\/\/\S+$/.test(url)) return fail("Paste a full link that starts with https://");
  if (file && file.size > 500_000_000) return fail("This file is over 500 MB.");
  $("add-submit").disabled = true;
  $("add-submit").textContent = file ? "Uploading…" : "Adding…";
  try {
    let added;
    if (file) {
      const data = new FormData();
      data.append("file", file);
      if ($("subs").files[0]) data.append("subtitles", $("subs").files[0]);
      data.append("visuals", String(visuals));
      $("upload").value = 0;
      $("upload").hidden = false;
      added = await upload(data, (fraction) => { $("upload").value = fraction; });
    } else added = await api("/videos/link", { method: "POST", json: { url, visuals } });
    adder.close();
    reset();
    await refresh();
    if (!state.current || byId(state.current)?.state !== "ready") await open(added.id);
  } catch (error) { fail(error.message); } finally {
    $("add-submit").textContent = "Add video";
    $("upload").hidden = true;
    renderForm();
  }
});

$("add").addEventListener("click", () => showAdder());
const typing = (target) => target.closest?.("input, textarea, select");
document.addEventListener("paste", (e) => {
  const text = e.clipboardData.getData("text").trim();
  if (typing(e.target) || document.querySelector("dialog[open]") || !/^https:\/\/\S+$/.test(text)) return;
  e.preventDefault();
  showAdder({ url: text });
});
document.addEventListener("dragover", (e) => { if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); document.body.classList.add("dragging"); } });
document.addEventListener("dragleave", (e) => { if (!e.relatedTarget) document.body.classList.remove("dragging"); });
document.addEventListener("drop", (e) => {
  document.body.classList.remove("dragging");
  if (!e.dataTransfer.files.length) return;
  e.preventDefault();
  showAdder({ file: e.dataTransfer.files[0] });
});
