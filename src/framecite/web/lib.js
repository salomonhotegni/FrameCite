// Small helpers shared by the workspace. Text always reaches the page as text nodes,
// so titles, transcripts and model output can never be interpreted as markup.
export const $ = (id) => document.getElementById(id);

export function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key in node) node[key] = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

export function clock(seconds) {
  const s = Math.max(0, Math.floor(seconds || 0));
  const tail = String(s % 60).padStart(2, "0");
  return s < 3600
    ? `${Math.floor(s / 60)}:${tail}`
    : `${Math.floor(s / 3600)}:${String(Math.floor(s / 60) % 60).padStart(2, "0")}:${tail}`;
}

export const euros = (x) => `€${x < 0.1 && x > 0 ? x.toFixed(3) : x.toFixed(2)}`;

export class ApiError extends Error {
  constructor(message, code) {
    super(message);
    this.code = code;
  }
}

async function failure(response) {
  const body = await response.json().catch(() => ({}));
  return new ApiError(body.error?.message || `Request failed (${response.status})`, body.error?.code);
}

export async function api(path, { method = "GET", json, signal } = {}) {
  let response;
  try {
    response = await fetch(path, {
      method,
      signal,
      headers: json ? { "Content-Type": "application/json" } : {},
      body: json ? JSON.stringify(json) : undefined,
    });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError("Can’t reach FrameCite. Check that the server is running.", "offline");
  }
  if (!response.ok) throw await failure(response);
  return response.json();
}

// Reads the /ask/stream event stream and returns the final answer.
export async function askStream(request, signal, onProgress) {
  const response = await fetch("/ask/stream", {
    method: "POST",
    signal,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  if (!response.ok) throw await failure(response);
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) throw new ApiError("The connection closed before the answer arrived.", "closed");
    buffer += value;
    const events = buffer.split("\n\n");
    buffer = events.pop();
    for (const event of events) {
      const kind = /^event: (.*)$/m.exec(event)?.[1];
      if (!kind) continue;
      const data = JSON.parse(/^data: (.*)$/m.exec(event)[1]);
      if (kind === "progress") onProgress(data);
      else if (kind === "error") throw new ApiError(data.message, data.code);
      else return data;
    }
  }
}

export function upload(form, onProgress) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", "/videos/upload");
    request.responseType = "json";
    request.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    request.onerror = () => reject(new ApiError("The upload was interrupted.", "offline"));
    request.onload = () =>
      request.status < 400
        ? resolve(request.response)
        : reject(new ApiError(request.response?.error?.message || "Upload failed"));
    request.send(form);
  });
}

export function toast(message, { kind = "info", action, run } = {}) {
  const node = h("div", { className: `toast ${kind}` }, message,
    action && h("button", { type: "button", className: "link", onclick: () => { node.remove(); run(); } }, action));
  $("toasts").append(node);
  setTimeout(() => node.remove(), kind === "error" || action ? 9000 : 4000);
}

// Runs an async action and reports any failure where the user will see it.
export const guard = (fn) => async (...args) => {
  try { return await fn(...args); } catch (error) {
    if (error.name !== "AbortError") toast(error.message, { kind: "error" });
  }
};

export function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  svg.append(document.createElementNS(svg.namespaceURI, "use"));
  svg.firstChild.setAttribute("href", `/assets/icons.svg#${name}`);
  return svg;
}

export const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
