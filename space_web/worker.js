// Runs the PiDi-Edge models off the main thread, so the page stays responsive.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.bundle.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = 1; // several threads need cross-origin isolation, which a static Space does not have

const sessions = new Map();
let last = null; // { key, probability, ms }: thinning and threshold reuse the last map

/** The page downloads the model and sends its bytes: in a private Space, requests made from here are refused. */
function load(model, bytes) {
  const loading = ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  loading.catch(() => {}); // reported by the run that needs it
  sessions.set(model, loading);
}

const reflect = (i, n) => {
  if (n === 1) return 0;
  const period = 2 * (n - 1);
  i = ((i % period) + period) % period;
  return i < n ? i : period - i;
};

/** RGBA bytes → 1×3×H×W in [0, 1], mirrored on the right and bottom to a multiple of 8 (as in pidi_edge.py). */
function toTensor(rgba, width, height) {
  const w = Math.ceil(width / 8) * 8, h = Math.ceil(height / 8) * 8, data = new Float32Array(3 * w * h);
  for (let y = 0; y < h; y++) {
    const row = reflect(y, height) * width;
    for (let x = 0; x < w; x++) {
      const from = 4 * (row + reflect(x, width)), to = y * w + x;
      for (let c = 0; c < 3; c++) data[c * w * h + to] = rgba[from + c] / 255;
    }
  }
  return new ort.Tensor("float32", data, [1, 3, h, w]);
}

/** Non-maximum suppression along the image-gradient normal (same rule as the evaluator). */
export function thin(probability, rgba, width, height) {
  const n = width * height, radius = 3, sigma = 0.8, kernel = [];
  for (let i = -radius; i <= radius; i++) kernel.push(Math.exp(-(i * i) / (2 * sigma * sigma)));
  const total = kernel.reduce((a, b) => a + b);
  const xx = new Float32Array(n), yy = new Float32Array(n), xy = new Float32Array(n);
  for (let c = 0; c < 3; c++) {
    const across = new Float32Array(n), blur = new Float32Array(n);
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      let sum = 0;
      for (let k = -radius; k <= radius; k++) sum += kernel[k + radius] * rgba[4 * (y * width + reflect(x + k, width)) + c];
      across[y * width + x] = sum / (255 * total);
    }
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      let sum = 0;
      for (let k = -radius; k <= radius; k++) sum += kernel[k + radius] * across[reflect(y + k, height) * width + x];
      blur[y * width + x] = sum / total;
    }
    for (let y = 0; y < height; y++) {
      const up = reflect(y - 1, height) * width, mid = y * width, down = reflect(y + 1, height) * width;
      for (let x = 0; x < width; x++) {
        const l = reflect(x - 1, width), r = reflect(x + 1, width);
        const dx = blur[up + r] - blur[up + l] + 2 * (blur[mid + r] - blur[mid + l]) + blur[down + r] - blur[down + l];
        const dy = blur[down + l] - blur[up + l] + 2 * (blur[down + x] - blur[up + x]) + blur[down + r] - blur[up + r];
        xx[mid + x] += dx * dx; yy[mid + x] += dy * dy; xy[mid + x] += dx * dy;
      }
    }
  }
  const sample = (x, y) => { // bilinear, with OpenCV's 1/32-pixel steps
    x = Math.round(x * 32) / 32; y = Math.round(y * 32) / 32;
    const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
    const xa = reflect(x0, width), xb = reflect(x0 + 1, width), a = reflect(y0, height) * width, b = reflect(y0 + 1, height) * width;
    return (probability[a + xa] * (1 - fx) + probability[a + xb] * fx) * (1 - fy) +
           (probability[b + xa] * (1 - fx) + probability[b + xb] * fx) * fy;
  };
  const out = new Float32Array(n);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = y * width + x, theta = 0.5 * Math.atan2(2 * xy[i], xx[i] - yy[i]);
    const cos = Math.cos(theta), sin = Math.sin(theta), value = probability[i];
    if (value >= sample(x + cos, y + sin) && value > sample(x - cos, y - sin)) out[i] = value;
  }
  return out;
}

async function infer({ key, model, rgba, width, height }) {
  if (last?.key === key) return last;
  const net = await sessions.get(model);
  const input = toTensor(rgba, width, height), start = performance.now();
  const { y } = await net.run({ x: input });
  const ms = performance.now() - start, padded = input.dims[3], probability = new Float32Array(width * height);
  for (let row = 0; row < height; row++) {
    probability.set(y.data.subarray(row * padded, row * padded + width), row * width);
  }
  last = { key, probability, ms };
  return last;
}

let queue = Promise.resolve(); // one run at a time: a session cannot run twice at once
let newest = 0;
self.onmessage = ({ data }) => {
  if (data.bytes) return load(data.model, data.bytes);
  newest = data.id;
  queue = queue.then(async () => {
    if (data.id !== newest) return; // a later request replaced this one
    try {
      const { probability, ms } = await infer(data);
      const map = data.thin ? thin(probability, data.rgba, data.width, data.height) : probability;
      self.postMessage({ id: data.id, map: map.slice(), ms });
    } catch (error) {
      self.postMessage({ id: data.id, error: String(error?.message ?? error) });
    }
  });
};
