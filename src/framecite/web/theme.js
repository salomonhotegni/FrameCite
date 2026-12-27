// Runs before first paint so a saved theme never flashes.
const saved = localStorage.getItem("theme");
if (saved) document.documentElement.dataset.theme = saved;
