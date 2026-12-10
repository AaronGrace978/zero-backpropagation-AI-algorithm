import { GpuWorld, WebGLUnavailable } from "./gpu.js";

const id = (name) => document.getElementById(name);
const canvas = id("world");
const stage = id("stage");
const message = id("stage-message");
const stateDot = id("state-dot");
const stateLabel = id("state-label");
const sceneInput = id("scene");
const gridInput = id("grid");
const pauseButton = id("pause");
const brushInput = id("brush");
const brushSize = id("brush-size");
const ring = id("brush-ring");
const emitInput = id("emit");
const ticksLabel = id("ticks");
const fpsLabel = id("fps");
const dialog = id("shortcuts");
const materials = Array.from(document.querySelectorAll("[data-material]"));
const speeds = Array.from(document.querySelectorAll("[data-speed]"));
const number = new Intl.NumberFormat();

let gpu, wasm;
let animation = 0;
let stopped = false;
let paused = false;
let radius = Number(brushInput.value);
let activePointer = -1;
let lastX = 0;
let lastY = 0;
let frameCount = 0;
let metricTime = 0;

id("show-shortcuts").addEventListener("click", () => dialog.showModal());
id("close-shortcuts").addEventListener("click", () => dialog.close());

function visibleMessage(text) {
  message.replaceChildren();
  const paragraph = document.createElement("p");
  paragraph.textContent = text;
  message.append(paragraph);
  message.hidden = false;
}

function unavailable(text) {
  cancelAnimationFrame(animation);
  stopped = true;
  stateDot.dataset.run = "false";
  stateLabel.textContent = "Unavailable";
  visibleMessage(text);
  for (const control of document.querySelectorAll(".layout input, .layout button, .layout select, .world-actions button, .world-actions select")) {
    control.disabled = true;
  }
}

function fitCanvas() {
  const ratio = Math.min(window.devicePixelRatio || 1, gpu?.software ? 720 / canvas.clientWidth : 1.75);
  const width = Math.max(1, Math.round(canvas.clientWidth * ratio));
  const height = Math.max(1, Math.round(canvas.clientHeight * ratio));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  if (gpu) gpu.resizeLighting(width, height);
  updateRingSize();
}

function updateRingSize() {
  if (!gpu || !gpu.width) return;
  const diameter = radius * 2 * canvas.clientWidth / gpu.width;
  ring.style.width = `${diameter}px`;
  ring.style.height = `${diameter}px`;
}

function resizeGrid(width) {
  const height = width * 7 / 12;
  gpu.resize(width, height);
  id("cell-count").textContent = number.format(width * height);
  fitCanvas();
  resetWorld();
}

function resetWorld() {
  if (activePointer >= 0) releasePointer();
  wasm.set_scene(Number(sceneInput.value));
  ticksLabel.textContent = "0";
}

function setPaused(value) {
  paused = value;
  wasm.set_paused(Number(value));
  pauseButton.setAttribute("aria-pressed", String(value));
  id("pause-label").textContent = value ? "Play" : "Pause";
  stateDot.dataset.run = String(!value);
  stateLabel.textContent = value ? "Paused" : "Running";
}

function nextTick() {
  setPaused(true);
  wasm.step_once();
}

function selectMaterial(value) {
  wasm.set_material(value);
  for (const button of materials) {
    const selected = Number(button.dataset.material) === value;
    button.setAttribute("aria-pressed", String(selected));
    if (selected) {
      ring.style.setProperty("--ring-color", button.style.getPropertyValue("--swatch") || "#e1e8f3");
    }
  }
}

function setRadius(value) {
  radius = Math.min(64, Math.max(2, value));
  brushInput.value = String(radius);
  brushSize.textContent = `${radius} cells`;
  wasm.set_radius(radius);
  updateRingSize();
}

function movePointer(event) {
  const bounds = canvas.getBoundingClientRect();
  const x = event.clientX - bounds.left;
  const y = event.clientY - bounds.top;
  lastX = Math.min(gpu.width - 1, Math.max(0, Math.floor(x * gpu.width / bounds.width)));
  lastY = Math.min(gpu.height - 1, Math.max(0, gpu.height - 1 - Math.floor(y * gpu.height / bounds.height)));
  ring.hidden = x < 0 || x >= bounds.width || y < 0 || y >= bounds.height;
  ring.style.left = `${x + canvas.offsetLeft}px`;
  ring.style.top = `${y + canvas.offsetTop}px`;
}

function releasePointer() {
  if (activePointer < 0) return;
  const released = activePointer;
  activePointer = -1;
  wasm.pointer(lastX, lastY, 0);
  if (canvas.hasPointerCapture(released)) canvas.releasePointerCapture(released);
}

function wireControls() {
  for (const button of materials) button.addEventListener("click", () => selectMaterial(Number(button.dataset.material)));
  for (const button of speeds) button.addEventListener("click", () => {
    for (const other of speeds) other.setAttribute("aria-pressed", String(button === other));
    wasm.set_rate(Number(button.dataset.speed));
  });
  id("render-mode").addEventListener("change", (event) => {
    gpu.cinematic = event.target.value === "cinematic";
  });
  brushInput.addEventListener("input", () => setRadius(Number(brushInput.value)));
  emitInput.addEventListener("change", () => wasm.set_emitters(Number(emitInput.checked)));
  pauseButton.addEventListener("click", () => setPaused(!paused));
  id("reset").addEventListener("click", resetWorld);
  id("step").addEventListener("click", nextTick);
  const fullscreen = id("fullscreen");
  fullscreen.hidden = !document.fullscreenEnabled;
  fullscreen.addEventListener("click", () => {
    if (document.fullscreenElement) document.exitFullscreen().catch(console.error);
    else id("viewport").requestFullscreen().catch(console.error);
  });
  document.addEventListener("fullscreenchange", () => {
    fullscreen.setAttribute("aria-pressed", String(Boolean(document.fullscreenElement)));
    fullscreen.setAttribute("aria-label", document.fullscreenElement ? "Exit full screen" : "Full screen");
  });
  id("clear").addEventListener("click", () => {
    sceneInput.value = "2";
    resetWorld();
  });
  sceneInput.addEventListener("change", resetWorld);
  gridInput.addEventListener("change", () => {
    try {
      resizeGrid(Number(gridInput.value));
    } catch (error) {
      gridInput.value = String(gpu.width);
      stateLabel.textContent = "Grid allocation failed";
      console.error(error);
    }
  });

  canvas.addEventListener("pointerdown", (event) => {
    if (activePointer >= 0 || event.button !== 0) return;
    movePointer(event);
    activePointer = event.pointerId;
    canvas.setPointerCapture(activePointer);
    wasm.pointer(lastX, lastY, 1);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (activePointer >= 0 && event.pointerId !== activePointer) return;
    movePointer(event);
    if (activePointer >= 0) wasm.pointer(lastX, lastY, 1);
  });
  canvas.addEventListener("pointerleave", () => { ring.hidden = true; });
  canvas.addEventListener("pointerup", (event) => {
    if (event.pointerId !== activePointer) return;
    movePointer(event);
    releasePointer();
    if (event.pointerType === "touch") ring.hidden = true;
  });
  canvas.addEventListener("pointercancel", releasePointer);
  canvas.addEventListener("lostpointercapture", releasePointer);
  window.addEventListener("blur", () => { ring.hidden = true; releasePointer(); });

  window.addEventListener("keydown", (event) => {
    if (stopped || event.repeat || dialog.open || event.altKey || event.ctrlKey || event.metaKey ||
        event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return;
    const key = event.key.toLowerCase();
    if (key >= "1" && key <= "6") selectMaterial(Number(key));
    else if (key === "e") selectMaterial(0);
    else if (key === " " && !(event.target instanceof HTMLButtonElement)) {
      event.preventDefault();
      setPaused(!paused);
    } else if (key === ".") nextTick();
    else if (key === "r") resetWorld();
    else if (key === "[") setRadius(radius - 2);
    else if (key === "]") setRadius(radius + 2);
    else if (key === "?") dialog.showModal();
  });
  new ResizeObserver(fitCanvas).observe(stage);
}

function frame(now) {
  wasm.frame(now);
  const ticks = wasm.ticks();
  gpu.present(ticks);
  frameCount++;
  if (metricTime === 0) metricTime = now;
  const span = now - metricTime;
  if (span >= 400) {
    ticksLabel.textContent = number.format(ticks);
    fpsLabel.textContent = `${Math.round(frameCount * 1000 / span)} FPS`;
    frameCount = 0;
    metricTime = now;
  }
  animation = requestAnimationFrame(frame);
}

canvas.addEventListener("webglcontextlost", (event) => {
  event.preventDefault();
  unavailable("The GPU context was lost. Reload the page to restart the sandbox.");
});

async function boot() {
  const [world, wasmBytes] = await Promise.all([
    GpuWorld.create(canvas).catch(async (error) => {
      if (!(error instanceof WebGLUnavailable)) throw error;
      const { CanvasWorld } = await import("./canvas-world.js");
      return CanvasWorld.create(canvas);
    }),
    fetch(new URL("./cinder.wasm", import.meta.url)).then((result) => {
      if (!result.ok) throw new Error("The WebAssembly build is missing. Run ./build.sh first.");
      return result.arrayBuffer();
    }),
  ]);
  gpu = world;
  gridInput.value = gpu.software ? "480" : "1152";
  if (gpu.canvasFallback) {
    id("runtime-label").textContent = "Canvas 2D";
    id("architecture").textContent = "Rust/WASM · Canvas";
    for (const option of gridInput.options) option.disabled = Number(option.value) > 480;
  }
  gpu.cinematic = id("render-mode").value === "cinematic";
  const { instance } = await WebAssembly.instantiate(wasmBytes, {
    gpu: {
      seed: (scene) => gpu.seed(scene),
      paint: (x0, y0, x1, y1, material, radius, tick) => gpu.paint(x0, y0, x1, y1, material, radius, tick),
      simulate: (tick, scene, emit) => gpu.simulate(tick, scene, emit),
    },
  });
  wasm = instance.exports;
  setRadius(radius);
  selectMaterial(1);
  wasm.set_emitters(Number(emitInput.checked));
  resizeGrid(Number(gridInput.value));
  setPaused(false);
  wireControls();
  message.hidden = true;
  animation = requestAnimationFrame(frame);
}

boot().catch((error) => {
  console.error(error);
  unavailable(error.message || "The sandbox could not start.");
});
