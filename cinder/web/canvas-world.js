// Compact fallback for browsers that cannot create a WebGL2 context.
const SPACE = 0, SAND = 1, WATER = 2, STONE = 3, LAVA = 4, ACID = 5;
const POWDER = 6, STEAM = 7, FIRE = 8, OBSIDIAN = 9;
const density = [0, 6, 2, 99, 4, 3, 5, -2, -3, 99];
const colors = [
  0x0a1019, 0xd38a43, 0x238bc4, 0x384352, 0xff6321,
  0x9dc75a, 0xa978d5, 0x7399a8, 0xffaa3d, 0x493849,
];
const isSolid = (material) => material === STONE || material === OBSIDIAN;
const isFluid = (material) => material === WATER || material === LAVA || material === ACID ||
  material === STEAM || material === FIRE;
const type = (cell) => cell & 255;
const encode = (material, life) => material | (life << 8);

function noise(x, y, salt) {
  let h = Math.imul(x, 0x9e3779b9) ^ Math.imul(y, 0x85ebca6b) ^ salt;
  h = Math.imul(h ^ (h >>> 16), 0x7feb352d);
  h = Math.imul(h ^ (h >>> 15), 0x846ca68b);
  return (h ^ (h >>> 16)) >>> 0;
}

async function loadBitmap(path) {
  const response = await fetch(new URL(path, import.meta.url));
  if (!response.ok) throw new Error("The cave artwork could not be loaded.");
  return createImageBitmap(await response.blob());
}

export class CanvasWorld {
  static async create(canvas) {
    const context = canvas.getContext("2d", { alpha: false });
    if (!context) throw new Error("This browser could not create a 2D canvas.");
    const [cave, rock] = await Promise.all([
      loadBitmap("./materials/caldera.webp"), loadBitmap("./materials/basalt.webp"),
    ]);
    return new CanvasWorld(context, cave, rock);
  }

  constructor(context, cave, rock) {
    this.context = context;
    this.cave = cave;
    this.software = true;
    this.canvasFallback = true;
    this.cinematic = true;
    this.layer = document.createElement("canvas");
    this.layerContext = this.layer.getContext("2d");
    this.block = new Uint16Array(4);
    const texture = document.createElement("canvas");
    texture.width = texture.height = 96;
    const textureContext = texture.getContext("2d", { willReadFrequently: true });
    textureContext.drawImage(rock, 0, 0, 96, 96);
    this.rock = textureContext.getImageData(0, 0, 96, 96).data;
    rock.close();
  }

  resize(w, h) {
    if (w > 480 || h > 280) throw new Error("Canvas mode supports grids up to 480 × 280.");
    this.width = this.layer.width = w;
    this.height = this.layer.height = h;
    this.front = new Uint16Array(w * h);
    this.back = new Uint16Array(w * h);
    this.frame = this.layerContext.createImageData(w, h);
  }

  resizeLighting() {}

  seed(scene) {
    this.front.fill(SPACE);
    if (scene === 2) return;
    const { width: w, height: h, front } = this;
    for (let y = 0; y < h; y++) {
      const v = y / h;
      for (let x = 0; x < w; x++) {
        const u = x / w;
        const jag = 0.006 * Math.sin(u * 131) + 0.003 * Math.sin(u * 303);
        const floor = 0.105 + 0.019 * Math.sin(u * 23) + 0.012 * Math.sin(u * 61);
        const left = 0.253 + 0.33 * Math.exp(-u * 13) + 0.103 * Math.exp(-(((u - 0.389) * 35) ** 2)) + jag;
        const right = 0.207 + 0.55 * Math.exp(-(1 - u) * 11) + 0.218 * Math.exp(-(((u - 0.57) * 31) ** 2)) + jag;
        const shelf = 0.506 + 0.23 * Math.exp(-(1 - u) * 13) + 0.079 * Math.exp(-(((u - 0.684) * 35) ** 2)) + jag;
        const side = 0.063 + 0.016 * Math.sin(v * 17) + 0.012 * Math.sin(v * 38);
        let material = SPACE;
        if (v < floor || u < side || u > 1 - side * 0.82) material = STONE;
        else if (scene === 0) {
          if ((u < 0.412 && v < left && v > 0.158 + 0.23 * u + 0.024 * Math.sin(u * 17)) ||
              (u > 0.554 + 0.011 * Math.sin(v * 28) && v < right) ||
              (u > 0.657 && v < shelf && v > 0.448 + 0.22 * Math.exp(-(1 - u) * 13) + 0.025 * Math.sin(u * 19)) ||
              (v > 0.961 + 0.016 * Math.sin(u * 15) && (u < 0.25 || u > 0.61))) material = STONE;
          else if ((u > 0.09 && u < 0.398 && v > left && v < 0.344) ||
                   (Math.abs(u - 0.206 - 0.003 * Math.sin(v * 65)) < 0.007 && v > 0.344 && v < 0.92)) material = WATER;
          else if ((u > 0.572 && v > right && v < 0.382) || (u > 0.685 && v > shelf && v < 0.599) ||
                   (Math.abs(u - 0.761 + 0.003 * Math.sin(v * 56)) < 0.007 && v > 0.59 && v < 0.94)) material = LAVA;
          else if (u < 0.5 && v < floor + 0.025 + Math.max(0, 0.065 - Math.abs(u - 0.26) * 0.65)) material = SAND;
        } else if (u < 0.42 && Math.abs(v - (0.754 - 0.58 * u)) < 0.017 ||
                   u > 0.37 && u < 0.78 && Math.abs(v - (0.077 + 0.51 * u)) < 0.016) material = STONE;
        else if (u < 0.39 && v < 0.19) material = WATER;
        else if (u > 0.45 && u < 0.86 && v < 0.21) material = ACID;
        front[y * w + x] = material;
      }
    }
  }

  paint(x0, y0, x1, y1, material, radius, tick) {
    const { width: w, height: h, front } = this;
    const dx = x1 - x0, dy = y1 - y0;
    const length = Math.max(1, dx * dx + dy * dy);
    for (let y = Math.max(0, Math.min(y0, y1) - radius); y <= Math.min(h - 1, Math.max(y0, y1) + radius); y++) {
      for (let x = Math.max(0, Math.min(x0, x1) - radius); x <= Math.min(w - 1, Math.max(x0, x1) + radius); x++) {
        const t = Math.max(0, Math.min(1, ((x - x0) * dx + (y - y0) * dy) / length));
        if ((x - x0 - dx * t) ** 2 + (y - y0 - dy * t) ** 2 <= radius * radius &&
            (material === SPACE || material === STONE || (noise(x, y, tick) & 15) < 13)) {
          front[y * w + x] = material;
        }
      }
    }
  }

  react(i, j, random) {
    const b = this.block;
    const a = type(b[i]), c = type(b[j]);
    if (a === LAVA && c === WATER && (random & 7) < 3) {
      b[i] = OBSIDIAN; b[j] = encode(STEAM, 75 + (random & 31));
    } else if (c === LAVA && a === WATER && (random & 7) < 3) {
      b[j] = OBSIDIAN; b[i] = encode(STEAM, 75 + (random & 31));
    } else if (a === ACID && isSolid(c) && (random & 31) < 2) {
      b[j] = SPACE; if (random & 256) b[i] = SPACE;
    } else if (c === ACID && isSolid(a) && (random & 31) < 2) {
      b[i] = SPACE; if (random & 256) b[j] = SPACE;
    } else if (a === POWDER && (c === FIRE || c === LAVA)) {
      b[i] = encode(FIRE, 18 + (random & 23));
    } else if (c === POWDER && (a === FIRE || a === LAVA)) {
      b[j] = encode(FIRE, 18 + (random & 23));
    }
  }

  swap(a, b) {
    const cell = this.block[a];
    this.block[a] = this.block[b];
    this.block[b] = cell;
  }

  drop(lower, upper) {
    const a = type(this.block[lower]), b = type(this.block[upper]);
    if (isSolid(a) || isSolid(b) || density[b] <= density[a]) return false;
    this.swap(lower, upper);
    return true;
  }

  drift(from, to) {
    if (this.block[to] === SPACE && isFluid(type(this.block[from]))) this.swap(from, to);
  }

  read(x, y) {
    return x < 0 || y < 0 || x >= this.width || y >= this.height ? STONE : this.front[y * this.width + x];
  }

  simulate(tick, scene, emit) {
    const { width: w, height: h, block: b } = this;
    const offset = tick & 1;
    for (let y = -offset; y < h; y += 2) {
      for (let x = -offset; x < w; x += 2) {
        b[0] = this.read(x, y); b[1] = this.read(x + 1, y);
        b[2] = this.read(x, y + 1); b[3] = this.read(x + 1, y + 1);
        if ((b[0] | b[1] | b[2] | b[3]) !== SPACE &&
            !(b[0] === STONE && b[1] === STONE && b[2] === STONE && b[3] === STONE)) {
          const n = noise(x, y, tick + 9207);
          this.react(0, 2, n); this.react(1, 3, n >>> 8);
          this.react(0, 1, n >>> 16); this.react(2, 3, n >>> 4);
          const left = this.drop(0, 2), right = this.drop(1, 3);
          if (!left && !right) {
            if (n & 1) { if (!this.drop(0, 3)) this.drop(1, 2); }
            else if (!this.drop(1, 2)) this.drop(0, 3);
            if (n & 4) { this.drift(0, 1); this.drift(2, 3); }
            else { this.drift(1, 0); this.drift(3, 2); }
          }
        }
        for (let i = 0; i < 4; i++) {
          const px = x + (i & 1), py = y + (i >> 1);
          if (px < 0 || py < 0 || px >= w || py >= h) continue;
          let cell = b[i];
          const kind = type(cell);
          if (kind === FIRE || kind === STEAM) cell = cell >>> 8 <= 1 ? SPACE : cell - 256;
          if (emit && scene !== 2 && cell === SPACE && (noise(px, py, tick) & 7) < 4) {
            const u = px / w, v = py / h;
            if (scene === 0 && Math.abs(v - 0.907) < 0.003 && Math.abs(u - 0.206) < 0.009) cell = WATER;
            else if (scene === 0 && Math.abs(v - 0.929) < 0.003 && Math.abs(u - 0.761) < 0.009) cell = LAVA;
            else if (scene === 1 && Math.abs(v - 0.854) < 0.003 && Math.abs(u - 0.161) < 0.009) cell = SAND;
            else if (scene === 1 && Math.abs(v - 0.910) < 0.003 && Math.abs(u - 0.840) < 0.009) cell = WATER;
          }
          this.back[py * w + px] = cell;
        }
      }
    }
    const next = this.back;
    this.back = this.front;
    this.front = next;
  }

  present(tick) {
    const { width: w, height: h, front, frame, cinematic, context } = this;
    const pixels = frame.data;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const material = type(front[y * w + x]);
        const out = ((h - y - 1) * w + x) * 4;
        if (cinematic && material === SPACE) {
          pixels[out + 3] = 0;
          continue;
        }
        const color = colors[material];
        let r = (color >>> 16) & 255, g = (color >>> 8) & 255, b = color & 255;
        if (cinematic && isSolid(material)) {
          const i = (((h - y - 1) % 96) * 96 + (x % 96)) * 4;
          r = this.rock[i] * 0.63;
          g = this.rock[i + 1] * 0.73;
          b = this.rock[i + 2] * 0.84;
        } else if (cinematic && isFluid(material)) {
          const wave = Math.sin(x * 0.09 + y * 0.13 + tick * 0.04 + Math.sin(x * 0.044) * 2.8);
          r += wave * 11; g += wave * 22; b += wave * 12;
          if (type(this.read(x, y + 1)) === SPACE) { r += 36; g += 55; b += 21; }
        }
        pixels[out] = r; pixels[out + 1] = g; pixels[out + 2] = b;
        pixels[out + 3] = cinematic && material === STEAM ? 115 : 255;
      }
    }
    const cw = context.canvas.width, ch = context.canvas.height;
    if (cinematic) context.drawImage(this.cave, 0, 0, cw, ch);
    this.layerContext.putImageData(frame, 0, 0);
    context.imageSmoothingEnabled = cinematic;
    context.drawImage(this.layer, 0, 0, cw, ch);
  }
}
