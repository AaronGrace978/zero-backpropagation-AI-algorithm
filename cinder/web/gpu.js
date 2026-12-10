async function source(name) {
  const res = await fetch(new URL(name, import.meta.url));
  if (!res.ok) throw new Error(`Could not load ${name}.`);
  return res.text();
}

function compile(gl, type, code) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, code);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(log || "Shader compilation failed.");
  }
  return shader;
}

function pipeline(gl, vertex, code, names) {
  const fragment = compile(gl, gl.FRAGMENT_SHADER, code);
  const program = gl.createProgram();
  gl.attachShader(program, vertex);
  gl.attachShader(program, fragment);
  gl.linkProgram(program);
  gl.deleteShader(fragment);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program);
    gl.deleteProgram(program);
    throw new Error(log || "Shader linking failed.");
  }
  const uniform = Object.create(null);
  for (const name of names) uniform[name] = gl.getUniformLocation(program, name);
  gl.useProgram(program);
  gl.uniform1i(uniform.uState, 0);
  return { program, uniform };
}

async function bitmap(name) {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw new Error(`Could not load ${name}.`);
  return createImageBitmap(await response.blob());
}

function imageTexture(gl, bitmap, repeat) {
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  const wrap = repeat ? gl.REPEAT : gl.CLAMP_TO_EDGE;
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap);
  bitmap.close();
  return texture;
}

export class WebGLUnavailable extends Error {}

export class GpuWorld {
  static async create(canvas) {
    const gl = canvas.getContext("webgl2", {
      alpha: false, depth: false, stencil: false, antialias: false,
      preserveDrawingBuffer: false, powerPreference: "high-performance",
    });
    if (!gl) throw new WebGLUnavailable("WebGL2 is unavailable on this browser or device.");
    const [vertexCode, stepCode, displayCode, bloomCode, backdrop, basalt] = await Promise.all([
      source("./shaders/fullscreen.vert"),
      source("./shaders/step.frag"),
      source("./shaders/display.frag"),
      source("./shaders/bloom.frag"),
      bitmap("./materials/caldera.webp"),
      bitmap("./materials/basalt.webp"),
    ]);
    return new GpuWorld(gl, vertexCode, stepCode, displayCode, bloomCode, backdrop, basalt);
  }

  constructor(gl, vertexCode, stepCode, displayCode, bloomCode, backdrop, basalt) {
    this.gl = gl;
    this.width = 0;
    this.height = 0;
    this.front = 0;
    this.shift = 0;
    this.outputShift = 0;
    this.cinematic = true;
    this.lightWidth = 0;
    this.lightHeight = 0;
    this.lightTextures = [null, null];
    this.lightTargets = [null, null];
    this.lightDirty = true;
    this.textures = [null, null];
    this.targets = [null, null];
    const vertex = compile(gl, gl.VERTEX_SHADER, vertexCode);
    this.update = pipeline(gl, vertex, stepCode, [
      "uState", "uSize", "uMode", "uScene", "uTick", "uFrom", "uTo", "uMaterial", "uRadius", "uEmit",
      "uInputShift", "uOutputShift",
    ]);
    this.display = pipeline(gl, vertex, displayCode, [
      "uState", "uLight", "uBackdrop", "uBasalt", "uSize", "uView", "uTick", "uInputShift", "uCinematic",
    ]);
    gl.uniform1i(this.display.uniform.uLight, 1);
    gl.uniform1i(this.display.uniform.uBackdrop, 2);
    gl.uniform1i(this.display.uniform.uBasalt, 3);
    this.bloom = pipeline(gl, vertex, bloomCode, [
      "uState", "uLight", "uSize", "uView", "uAxis", "uInputShift", "uExtract",
    ]);
    gl.uniform1i(this.bloom.uniform.uLight, 1);
    gl.activeTexture(gl.TEXTURE2);
    this.backdrop = imageTexture(gl, backdrop, false);
    gl.activeTexture(gl.TEXTURE3);
    this.basalt = imageTexture(gl, basalt, true);
    gl.deleteShader(vertex);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.DITHER);
    gl.activeTexture(gl.TEXTURE0);
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    this.maxSize = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    const debug = gl.getExtension("WEBGL_debug_renderer_info");
    const renderer = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : "";
    this.software = /swiftshader|llvmpipe|software/i.test(renderer);
  }

  resize(width, height) {
    const gl = this.gl;
    const blockWidth = width / 2 + 1;
    const blockHeight = height / 2 + 1;
    if (blockWidth > this.maxSize || blockHeight > this.maxSize) throw new Error("This grid exceeds the GPU texture size limit.");
    const textures = [null, null];
    const targets = [null, null];
    try {
      for (let i = 0; i < 2; i++) {
        textures[i] = gl.createTexture();
        targets[i] = gl.createFramebuffer();
        gl.bindTexture(gl.TEXTURE_2D, textures[i]);
        gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32UI, blockWidth, blockHeight);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.bindFramebuffer(gl.FRAMEBUFFER, targets[i]);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, textures[i], 0);
        if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
          throw new Error("The GPU could not allocate this integer-texture grid.");
        }
      }
    } catch (error) {
      for (let i = 0; i < 2; i++) {
        gl.deleteTexture(textures[i]);
        gl.deleteFramebuffer(targets[i]);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      throw error;
    }
    for (let i = 0; i < 2; i++) {
      gl.deleteTexture(this.textures[i]);
      gl.deleteFramebuffer(this.targets[i]);
    }
    this.textures = textures;
    this.targets = targets;
    this.width = width;
    this.height = height;
    this.front = 0;
    this.shift = 0;
    this.blockWidth = blockWidth;
    this.blockHeight = blockHeight;
    this.lightDirty = true;
    gl.useProgram(this.update.program);
    gl.uniform2i(this.update.uniform.uSize, width, height);
    gl.useProgram(this.display.program);
    gl.uniform2i(this.display.uniform.uSize, width, height);
    gl.useProgram(this.bloom.program);
    gl.uniform2i(this.bloom.uniform.uSize, width, height);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  beginPass(mode, shift = this.shift) {
    const gl = this.gl;
    gl.useProgram(this.update.program);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.targets[1 - this.front]);
    gl.viewport(0, 0, this.blockWidth, this.blockHeight);
    gl.bindTexture(gl.TEXTURE_2D, this.textures[this.front]);
    gl.uniform1i(this.update.uniform.uMode, mode);
    gl.uniform1i(this.update.uniform.uInputShift, this.shift);
    gl.uniform1i(this.update.uniform.uOutputShift, shift);
    this.outputShift = shift;
  }

  endPass() {
    this.gl.drawArrays(this.gl.TRIANGLES, 0, 3);
    this.front = 1 - this.front;
    this.shift = this.outputShift;
    this.lightDirty = true;
  }

  seed(scene) {
    this.beginPass(2, 0);
    this.gl.uniform1i(this.update.uniform.uScene, scene);
    this.endPass();
  }

  paint(x0, y0, x1, y1, material, radius, tick) {
    this.beginPass(1);
    const gl = this.gl;
    const u = this.update.uniform;
    gl.uniform2i(u.uFrom, x0, y0);
    gl.uniform2i(u.uTo, x1, y1);
    gl.uniform1ui(u.uMaterial, material);
    gl.uniform1f(u.uRadius, radius);
    gl.uniform1ui(u.uTick, tick);
    this.endPass();
  }

  simulate(tick, scene, emit) {
    this.beginPass(0, tick & 1);
    const gl = this.gl;
    const u = this.update.uniform;
    gl.uniform1ui(u.uTick, tick);
    gl.uniform1i(u.uScene, scene);
    gl.uniform1i(u.uEmit, emit);
    this.endPass();
  }

  resizeLighting(width, height) {
    const gl = this.gl;
    const w = Math.max(1, Math.ceil(width / 6));
    const h = Math.max(1, Math.ceil(height / 6));
    if (w === this.lightWidth && h === this.lightHeight) return;
    for (let i = 0; i < 2; i++) {
      gl.deleteTexture(this.lightTextures[i]);
      gl.deleteFramebuffer(this.lightTargets[i]);
      const texture = gl.createTexture();
      const framebuffer = gl.createFramebuffer();
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, w, h);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        throw new Error("Could not create bloom framebuffers.");
      }
      this.lightTextures[i] = texture;
      this.lightTargets[i] = framebuffer;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.lightWidth = w;
    this.lightHeight = h;
    this.lightDirty = true;
  }

  lightPass() {
    const gl = this.gl;
    const u = this.bloom.uniform;
    gl.useProgram(this.bloom.program);
    gl.viewport(0, 0, this.lightWidth, this.lightHeight);
    gl.uniform2f(u.uView, this.lightWidth, this.lightHeight);
    gl.uniform1i(u.uInputShift, this.shift);
    gl.bindTexture(gl.TEXTURE_2D, this.textures[this.front]);

    // Attachments and sampler sources always differ, including extraction.
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.lightTargets[0]);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.lightTextures[1]);
    gl.uniform1i(u.uExtract, 1);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.uniform1i(u.uExtract, 0);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.lightTargets[1]);
    gl.bindTexture(gl.TEXTURE_2D, this.lightTextures[0]);
    gl.uniform2f(u.uAxis, 1.2 / this.lightWidth, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.lightTargets[0]);
    gl.bindTexture(gl.TEXTURE_2D, this.lightTextures[1]);
    gl.uniform2f(u.uAxis, 0, 1.2 / this.lightHeight);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.activeTexture(gl.TEXTURE0);
    this.lightDirty = false;
  }

  present(tick) {
    const gl = this.gl;
    if (this.cinematic && this.lightDirty) this.lightPass();
    const w = gl.drawingBufferWidth;
    const h = gl.drawingBufferHeight;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.useProgram(this.display.program);
    gl.viewport(0, 0, w, h);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.lightTextures[0]);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.textures[this.front]);
    gl.uniform2f(this.display.uniform.uView, w, h);
    gl.uniform1i(this.display.uniform.uInputShift, this.shift);
    gl.uniform1i(this.display.uniform.uCinematic, Number(this.cinematic));
    gl.uniform1ui(this.display.uniform.uTick, tick);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
