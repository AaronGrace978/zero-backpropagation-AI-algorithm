const assert = require("node:assert/strict");
const { chromium } = require("playwright");

const url = process.argv[2] || "http://127.0.0.1:8000/";

async function test() {
  const browser = await chromium.launch({
    executablePath: process.env.CINDER_CHROMIUM,
    headless: true,
    args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
    await page.goto(url);
    await page.waitForFunction(() => document.querySelector("#state-label").textContent === "Running");
    await page.locator("#pause").click();
    await page.locator("#scene").selectOption("2");
    await page.locator("#render-mode").selectOption("cells");
    await page.locator("#palette [data-material='2']").click();
    assert.equal(await page.locator("#palette [data-material='2']").getAttribute("aria-pressed"), "true");

    const box = await page.locator("#world").boundingBox();
    await page.mouse.move(box.x + box.width * 0.43, box.y + box.height * 0.45);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width * 0.58, box.y + box.height * 0.47, { steps: 4 });
    await page.mouse.up();
    await page.locator("#step").click();
    await page.waitForFunction(() => document.querySelector("#ticks").textContent === "1");
    assert.equal(await page.locator("#state-label").textContent(), "Paused");
    await page.locator("#grid").selectOption("1920");
    assert.equal(await page.locator("#cell-count").textContent(), "2,150,400");
    await page.locator("#grid").selectOption("480");
    await page.locator("#clear").click();
    assert.equal(await page.locator("#scene").inputValue(), "2");
    await page.locator("#show-shortcuts").click();
    assert.equal(await page.locator("#shortcuts").evaluate(dialog => dialog.open), true);
    await page.keyboard.press("Escape");
    assert.equal(await page.locator("#shortcuts").evaluate(dialog => dialog.open), false);

    const proof = await page.evaluate(async () => {
      const { GpuWorld } = await import(new URL("gpu.js", location.href));
      const canvas = document.createElement("canvas");
      const world = await GpuWorld.create(canvas);
      const gl = world.gl;
      world.resize(64, 48);
      world.seed(2);
      function stats() {
        gl.bindFramebuffer(gl.FRAMEBUFFER, world.targets[world.front]);
        const values = new Uint32Array(world.blockWidth * world.blockHeight * 4);
        gl.readPixels(0, 0, world.blockWidth, world.blockHeight, gl.RGBA_INTEGER, gl.UNSIGNED_INT, values);
        const count = Array(10).fill(0);
        let sandY = 0;
        for (let y = 0; y < world.height; y++) {
          for (let x = 0; x < world.width; x++) {
            const sx = x + world.shift;
            const sy = y + world.shift;
            const block = (sy >> 1) * world.blockWidth + (sx >> 1);
            const lane = (sx & 1) + 2 * (sy & 1);
            const m = values[block * 4 + lane] & 255;
            count[m]++;
            if (m === 1) sandY += y;
          }
        }
        return { count, sandY };
      }
      const blank = stats().count[0];
      world.paint(20, 36, 41, 36, 1, 3, 0);
      const before = stats();
      for (let tick = 0; tick < 20; tick++) world.simulate(tick, 2, 0);
      const after = stats();
      world.seed(2);
      world.paint(16, 4, 47, 4, 3, 4, 0);
      world.paint(23, 11, 32, 11, 2, 5, 0);
      world.paint(34, 11, 43, 11, 4, 5, 0);
      for (let tick = 0; tick < 24; tick++) world.simulate(tick, 2, 0);
      return { blank, before, after, reacted: stats(), glError: gl.getError() };
    });
    assert.equal(proof.glError, 0);
    assert.equal(proof.blank, 64 * 48);
    assert.ok(proof.before.count[1] > 100);
    assert.equal(proof.before.count[1], proof.after.count[1], "painting must conserve sand across changing partitions");
    assert.ok(proof.after.sandY < proof.before.sandY - proof.before.count[1] * 8);
    assert.ok(proof.reacted.count[9] > 0 && proof.reacted.count[7] > 0, "water/lava reaction should produce obsidian and steam");
    assert.deepEqual(errors, []);

    const mobile = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true });
    await mobile.goto(url);
    await mobile.waitForFunction(() => document.querySelector("#state-label").textContent === "Running");
    assert.ok(await mobile.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await mobile.locator("#palette [data-material='4']").tap();
    assert.equal(await mobile.locator("#palette [data-material='4']").getAttribute("aria-pressed"), "true");
    console.log(`Browser controls, desktop/mobile layout, and GPU rules passed. Conserved ${proof.after.count[1]} sand cells; reaction made ${proof.reacted.count[9]} obsidian and ${proof.reacted.count[7]} steam cells.`);
  } finally {
    await browser.close();
  }
}

async function testFallback() {
  const browser = await chromium.launch({
    executablePath: process.env.CINDER_CHROMIUM,
    headless: true,
    args: ["--disable-webgl"],
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1000, height: 700 } });
    await page.goto(url);
    await page.waitForFunction(() => document.querySelector("#state-label").textContent === "Running");
    assert.equal(await page.locator("#runtime-label").textContent(), "Canvas 2D");
    assert.equal(await page.locator("#grid option[value='1920']").evaluate(option => option.disabled), true);
    await page.locator("#pause").click();
    await page.locator("#clear").click();
    await page.locator("#render-mode").selectOption("cells");
    const box = await page.locator("#world").boundingBox();
    await page.mouse.click(box.x + box.width / 2, box.y + box.height / 3);
    await page.locator("#step").click();
    await page.waitForFunction(() => document.querySelector("#ticks").textContent === "1");
    const painted = await page.locator("#world").evaluate(canvas => {
      const x = Math.floor(canvas.width / 2);
      const y = Math.floor(canvas.height / 3);
      const pixel = canvas.getContext("2d").getImageData(x - 2, y - 3, 5, 7).data;
      return pixel.some((component, index) => index % 4 === 0 && component > 100);
    });
    assert.equal(painted, true);
    console.log("Canvas fallback started, painted, and single-stepped with WebGL disabled.");
  } finally {
    await browser.close();
  }
}

test().then(testFallback).catch(error => { console.error(error); process.exitCode = 1; });
