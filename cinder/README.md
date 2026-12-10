# Cinder

Cinder is a GPU falling-sand sandbox for WebGL2 browsers. Paint sand, water, stone, lava, acid, or powder into a running world. Water and lava produce steam and obsidian. Acid wears through solid terrain, and hot cells ignite powder. These are stylized cellular rules for the sandbox.

## Play locally

The download includes the compiled WebAssembly module. Open a terminal in the extracted project, serve the web directory, and visit http://localhost:8000.

```sh
python3 -m http.server 8000 --directory web
```

Select **1920 × 1120** for 2,150,400 cells on a hardware-accelerated browser. This setting uses about 17.3 MB for the two packed state textures, plus the display buffer, bloom buffers, and artwork. Frame rates depend on the device, browser, and selected grid. Cinder starts at a smaller grid when the browser reports a software renderer. If a WebGL2 context is unavailable, a compact Canvas 2D fallback runs the same Rust clock with CPU-side cellular rules and simpler lighting.

**Cinematic** shows the textured cave, flowing surfaces, heat haze, and bloom. **Cell view** displays the underlying material IDs as a flat palette. The full-screen button enlarges the world. Pause, **Step**, and scene resets are available in either mode.

## Build from source

```sh
rustup target add wasm32-unknown-unknown
./build.sh
cargo test
```

The static web bundle works on a regular HTTP server. It has no npm packages, external APIs, CDN assets, or Rust crate dependencies. For browser regression tests, install Playwright separately and run `node tests/browser.cjs http://localhost:8000/` with the sandbox running. Set `CINDER_CHROMIUM` to use an existing Chromium executable.

## Engine

Rust owns the fixed-tick clock, scene resets, material selection, and queued brush stroke. Its freestanding WebAssembly module has three scalar GPU imports. It does not use an allocator or transfer simulation cells to the CPU.

WebGL2 runs GLSL fragment passes against two ping-pong `RGBA32UI` textures. Each texel represents a 2×2 block of cells, with a material ID and life counter in each channel. The shader alternates two non-overlapping block partitions. A fragment computes its entire block, so simultaneous moves never compete for an output cell. Boundary blocks include a one-cell solid halo as needed for the offset partition.

The shader writes brush strokes into the same grid; it can paint a continuous segment in one pass, including while paused. Simulation runs at a nominal 60 ticks per second at 1× speed and drops excess catch-up work on slow frames. Input, speed, and resolution changes are handled outside the tick loop. Grid state, GPU programs, and bloom targets are reused between ticks. GPU allocations happen at startup or when the grid or viewport is resized; browser and driver internals manage their own memory.

The cinematic renderer samples locally bundled cave and basalt art, applies animated material shading, and composites emission through downsampled separable bloom. The art layer has no effect on collisions or chemical rules.
