const mac = process.platform === "darwin";
const { _electron } = require("playwright-core"),
  path = require("path"),
  assert = require("assert"),
  fs = require("fs");
// Sample both images in the same display space. A missing P3 profile
// changes rendered saturation even if the stored RGB values match.
async function checkColor(page) {
  const values = await page.evaluate(async () => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 256;
    const ctx = canvas.getContext("2d", {
      colorSpace: "srgb",
      willReadFrequently: true,
    });
    const means = [];
    for (const id of ["before", "after"]) {
      const img = document.getElementById(id);
      await img.decode();
      ctx.drawImage(img, 0, 0, 256, 256);
      const { data } = ctx.getImageData(0, 0, 256, 256);
      let chroma = 0;
      for (let i = 0; i < data.length; i += 4) {
        const r = data[i],
          g = data[i + 1],
          b = data[i + 2];
        chroma += Math.max(r, g, b) - Math.min(r, g, b);
      }
      means.push(chroma / (256 * 256));
    }
    return means;
  });
  console.log("Display RGB channel spread", values);
  assert(Math.abs(values[0] - values[1]) < 1, "Color shift on P3 source");
}

(async () => {
  const app = await _electron.launch(
    process.argv.includes("--dist")
      ? {
          executablePath: path.resolve(
            mac
              ? "dist/Denoiser.app/Contents/MacOS/Denoiser"
              : "dist/Denoiser/Denoiser.exe",
          ),
        }
      : { args: ["."] },
  );
  try {
    const p = await app.firstWindow();
    p.on("pageerror", console.error);
    p.on("console", (m) => {
      if (m.type() === "error") console.log(m.text());
    });
    await p.waitForTimeout(900);
    const original = await p.getAttribute("html", "lang");
    await p.click('[data-lang="en"]');
    await p.reload();
    await p.waitForSelector('html[lang="en"]');
    await p.click("#help");
    assert(!/[а-яё]/i.test(await p.innerText("body")));
    await p.click("#dismiss");
    await p.click("#clean");
    assert.equal(
      await p.innerText("#status"),
      "Enable noise reduction or upscaling",
    );
    await p.click("#clean");
    await p.click('[data-lang="ru"]');
    assert.equal(await p.innerText("#open"), "Открыть");
    await p.screenshot({ path: "screen.png" });
    console.log(await p.locator("body").innerText());
    await p.waitForFunction(
      () => !document.getElementById("run").disabled,
      null,
      { timeout: 25000 },
    );
    await p.screenshot({ path: "screen.png" });
    await checkColor(p);
    const line = await p.locator("#line").boundingBox();
    await p.mouse.move(line.x + 14, line.y + 70);
    await p.mouse.down();
    await p.mouse.move(line.x + 100, line.y + 70);
    await p.mouse.up();
    assert(Number(await p.getAttribute("#line", "aria-valuenow")) > 50);
    const oldZoom = await p.innerText("#zoom");
    await p.mouse.wheel(0, -100);
    await p.waitForFunction(
      (z) => document.querySelector("#zoom").innerText !== z,
      oldZoom,
    );
    await p.click("#fit");
    assert.equal(await p.innerText("#zoom"), oldZoom);
    await p.keyboard.down("Space");
    assert(await p.isHidden("#line"));
    await p.keyboard.up("Space");
    assert(await p.isVisible("#line"));
    console.log("Comparison OK");
    await p.click("#run");
    await p.click('[data-lang="en"]');
    assert(!/[а-яё]/i.test(await p.innerText("#action")));
    await p.click('[data-lang="ru"]');
    await p.waitForSelector("#run:enabled", { timeout: mac ? 900000 : 90000 });
    console.log(
      await p.locator("#status").innerText(),
      await p.locator("#toast").innerText(),
    );
    assert((await p.locator("#status").innerText()).includes("Готово"));
    await checkColor(p);
    await p.setInputFiles("#file", "assets/icon.png");
    await p.waitForFunction(
      () => document.querySelector("#name").innerText === "icon.png",
    );
    await p.click("#up");
    await p.click("#clean");
    const models = await p.evaluate(
      async () => (await window.desktop.info()).models,
    );
    assert.deepEqual(
      models.map((m) => m.key),
      ["animesharp4-2x"],
    );
    assert.equal(await p.innerText("#out"), "512 × 512 px");
    await p.click("#run");
    await p.waitForSelector("#save:enabled", { timeout: 180000 });
    await p.click('[data-bit="16"]');
    await p.click('[data-lang="en"]');
    assert.equal(await p.innerText("#save"), "Save PNG");
    await p.screenshot({ path: "screen-en.png" });
    const tmp = fs.mkdtempSync(path.join(require("os").tmpdir(), "png-test-"));
    try {
      for (const bits of [16, 8]) {
        const out = path.join(tmp, bits + ".png");
        await p.click('[data-bit="' + bits + '"]');
        await app.evaluate(({ dialog }, filePath) => {
          dialog.showSaveDialog = async (_, options) => {
            if (options.title !== "Save PNG") throw Error("Wrong language");
            return { filePath };
          };
        }, out);
        await p.evaluate(() => {
          document.querySelector("#toast").textContent = "";
        });
        await p.click("#save");
        await p.waitForFunction(() =>
          document.querySelector("#toast").innerText.includes("PNG saved"),
        );
        const png = fs.readFileSync(out);
        assert(
          png.readUInt32BE(16) === 512 &&
            png.readUInt32BE(20) === 512 &&
            png[24] === bits &&
            png[25] === 6,
        );
      }
      require("child_process").execFileSync(
        mac
          ? "dist/Denoiser.app/Contents/Resources/python/bin/python3.12"
          : "dist/Denoiser/resources/python/python.exe",
        ["-I", "-B", "test_engine.py", tmp],
        { stdio: "inherit" },
      );
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
    await p.click('[data-lang="' + original + '"]');
    console.log("Export OK");
  } finally {
    await app.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
