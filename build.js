const fs = require("fs");
const path = require("path");
const { execFileSync } = require("child_process");
const research = path.resolve("../research");
const venv = research + "/.venv";
const home = fs
  .readFileSync(venv + "/pyvenv.cfg", "utf8")
  .match(/^home = (.+)$/m)[1]
  .trim();
const target = path.resolve("dist/Denoiser");

function copy(from, to, include = () => true) {
  fs.cpSync(from, to, {
    recursive: true,
    dereference: true,
    filter: (p) =>
      ![
        "__pycache__",
        "default_app.asar",
        "tests",
        "test",
        "site-packages",
      ].includes(path.basename(p)) &&
      !/\.(pyc|lib|pyi)$/i.test(p) &&
      include(p),
  });
}

function python(res) {
  const py = res + "/python";
  const site = py + "/Lib/site-packages";
  const packages = venv + "/Lib/site-packages";
  for (const file of fs.readdirSync(home)) {
    if (/^(python.exe|LICENSE.txt|.*\.dll)$/i.test(file))
      copy(home + "/" + file, py + "/" + file);
  }
  copy(
    home + "/Lib",
    py + "/Lib",
    (p) =>
      !["idlelib", "tkinter", "ensurepip", "turtledemo"].includes(
        path.basename(p),
      ),
  );
  copy(
    home + "/DLLs",
    py + "/DLLs",
    (p) => !/^(_test|_tkinter|tk86|tcl86)/i.test(path.basename(p)),
  );
  for (const f of ["numpy", "numpy.libs", "typing_extensions.py", "packaging"])
    copy(packages + "/" + f, site + "/" + f);
  copy(
    ".build-deps/cv2",
    site + "/cv2",
    (p) =>
      !path.basename(p).startsWith("opencv_videoio_ffmpeg") &&
      !p.endsWith(".xml"),
  );
  // Only the 2D skeletonizer is needed from scikit-image.
  const morph = packages + "/skimage/morphology";
  const ext = fs
    .readdirSync(morph)
    .find((f) => /^_skeletonize_various_cy\..*\.pyd$/.test(f));
  if (!ext) throw Error("Missing scikit-image skeletonizer");
  copy(morph + "/" + ext, site + "/" + ext);
  for (const f of [
    "onnxruntime",
    "pyopencl",
    "pyopencl.libs",
    "pytools",
    "platformdirs",
  ])
    copy(
      ".build-deps/" + f,
      site + "/" + f,
      (p) =>
        ![
          "transformers",
          "datasets",
          "quantization",
          "tools",
          "backend",
        ].includes(path.basename(p)),
    );
  for (const f of fs.readdirSync(".build-deps"))
    if (/^siphash24\..*\.pyd$/.test(f))
      copy(".build-deps/" + f, site + "/" + f);
  for (const src of [packages, ".build-deps"]) {
    for (const f of fs.readdirSync(src))
      if (
        /^(numpy|opencv_python_headless|scikit_image|typing_extensions|packaging|onnxruntime_directml|pyopencl|pytools|platformdirs|siphash24)-.*\.dist-info$/.test(
          f,
        )
      )
        copy(src + "/" + f, site + "/" + f);
  }
}

async function build() {
  fs.mkdirSync("dist", { recursive: true });
  const update = process.argv.includes("--app-only");
  const root = update ? target : fs.mkdtempSync(path.resolve("dist/stage-"));
  const res = root + "/resources";
  const exe = root + "/Denoiser.exe";
  if (!update) {
    copy(
      "node_modules/electron/dist",
      root,
      (p) =>
        !p.endsWith(".pak") ||
        path.basename(path.dirname(p)) !== "locales" ||
        /^(ru|en-US)\.pak$/.test(path.basename(p)),
    );
    fs.renameSync(root + "/electron.exe", exe);
    await require("rcedit").rcedit(exe, { icon: "assets/icon.ico" });
    python(res);
    execFileSync(
      venv + "/Scripts/python.exe",
      ["-I", "export_models.py", res + "/denoiser/models"],
      { stdio: "inherit" },
    );
  } else if (!fs.existsSync(res + "/denoiser/models/anime.onnx")) {
    throw Error("Run a full build first");
  }
  for (const f of [
    "assets",
    "main.js",
    "preload.js",
    "index.html",
    "style.css",
    "ui.js",
    "locale.js",
    "worker.py",
    "package.json",
    "node_modules/lucide/dist/umd/lucide.min.js",
    "node_modules/lucide/LICENSE",
  ])
    copy(f, res + "/app/" + f);
  copy("engine", res + "/denoiser", (p) => !p.endsWith(".cpp"));
  // Import the worker in isolation before replacing a working build.
  const ready = execFileSync(
    res + "/python/python.exe",
    ["-I", "-B", "-X", "utf8", res + "/app/worker.py", res + "/denoiser", root],
    { input: "", encoding: "utf8" },
  );
  if (JSON.parse(ready).models[0].key !== "animesharp4-2x")
    throw Error("Worker startup failed");
  if (!update) {
    const old = root + "-previous";
    if (fs.existsSync(target)) fs.renameSync(target, old);
    try {
      fs.renameSync(root, target);
    } catch (error) {
      if (fs.existsSync(old)) fs.renameSync(old, target);
      throw error;
    }
    fs.rmSync(old, { recursive: true, force: true });
  }
  console.log("Built", target);
}
build().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
