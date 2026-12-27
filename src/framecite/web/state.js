// Shared state. Modules change it, then call the render functions that depend on it.
export const state = {
  videos: [],
  health: null,
  current: null, // Video shown in the centre column, in any processing state.
  cues: [],
  segments: [],
  overview: null,
  marks: [], // Evidence of the answer being read: {video_id, start, end, text, quoted}.
  scope: new Set(), // Videos the next question covers.
  manualScope: false,
};

export const BUSY = {
  queued: "Waiting to start",
  downloading: "Downloading",
  transcribing: "Transcribing speech",
  captioning: "Preparing sections",
  indexing: "Making it searchable",
  deleting: "Deleting",
};
export const byId = (id) => state.videos.find((v) => v.id === id);
export const ready = () => state.videos.filter((v) => v.state === "ready");
export const hasKey = () => Boolean(state.health?.provider_configured);

// On small screens one section shows at a time; the video stays visible above Ask.
export function go(pane) {
  document.body.dataset.pane = pane;
  for (const button of document.querySelectorAll("[data-go]"))
    button.setAttribute("aria-current", String(button.dataset.go === pane));
}
