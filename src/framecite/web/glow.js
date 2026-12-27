// The page takes its light from the video: a tiny copy of the picture, blurred behind everything,
// and a hue that tints the interface. Lightness never changes, so text stays readable.
import { $ } from "./lib.js";

const canvas = $("glow"), brush = canvas.getContext("2d", { willReadFrequently: true });
const { width, height } = canvas, player = $("player");
let hue = 250, shown = 0;

function setHue(next) {
  hue += ((((next - hue + 180) % 360) + 360) % 360) - 180; // The short way around.
  document.documentElement.style.setProperty("--hue", hue.toFixed(1));
}

// Before any video: a projector lamp warming one corner of a blue room.
export function lamp() {
  shown++;
  brush.globalAlpha = 1;
  brush.fillStyle = "#5f9be0";
  brush.fillRect(0, 0, width, height);
  for (const [x, y, r, color] of [[2, 18, 16, "#3f6fd0"], [29, 0, 21, "#ffd772"], [30, 0, 10, "#fff0c2"]]) {
    const spot = brush.createRadialGradient(x, y, 0, x, y, r);
    spot.addColorStop(0, color);
    spot.addColorStop(1, `${color}00`);
    brush.fillStyle = spot;
    brush.fillRect(0, 0, width, height);
  }
  setHue(250);
}

function paint(picture, strength) {
  brush.globalAlpha = strength;
  brush.drawImage(picture, 0, 0, width, height);
}

// The hue that covers most of the picture, measured in OKLab. An average would turn a teal and
// yellow scene into a murky green that appears nowhere in it.
function readHue() {
  const { data } = brush.getImageData(0, 0, width, height);
  const linear = (v) => ((v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
  const families = Array.from({ length: 12 }, () => ({ a: 0, b: 0, weight: 0 }));
  for (let i = 0; i < data.length; i += 4) {
    const [red, green, blue] = [linear(data[i]), linear(data[i + 1]), linear(data[i + 2])];
    const l = Math.cbrt(0.4122 * red + 0.5363 * green + 0.0815 * blue);
    const m = Math.cbrt(0.2119 * red + 0.6807 * green + 0.1074 * blue);
    const s = Math.cbrt(0.0883 * red + 0.2817 * green + 0.63 * blue);
    const a = 1.978 * l - 2.4286 * m + 0.4506 * s, b = 0.0259 * l + 0.7828 * m - 0.8087 * s;
    const angle = degrees(a, b), family = families[Math.floor(angle / 30) % 12];
    // Yellows make muddy surfaces and would compete with the marker, so another hue wins if it can.
    const weight = Math.hypot(a, b) * (angle > 50 && angle < 125 ? 0.35 : 1);
    family.a += a * weight;
    family.b += b * weight;
    family.weight += weight;
  }
  const top = families.reduce((best, f) => (f.weight > best.weight ? f : best));
  setHue(top.weight / (data.length / 4) < 0.004 ? 250 : degrees(top.a, top.b));
}
const degrees = (a, b) => ((Math.atan2(b, a) * 180) / Math.PI + 360) % 360;

export async function light(id) {
  const turn = ++shown, picture = new Image();
  picture.src = `/videos/${id}/poster`;
  try { await picture.decode(); } catch { return; }
  if (turn !== shown) return; // Another video was opened meanwhile.
  paint(picture, 1);
  readHue();
}

// While playing, follow the picture gently. Each step blends in, so cuts never flash.
const still = matchMedia("(prefers-reduced-motion: reduce)");
setInterval(() => {
  if (!player.paused && !document.hidden && !still.matches && player.videoWidth && player.readyState > 1) paint(player, 0.22);
}, 400);
lamp();
