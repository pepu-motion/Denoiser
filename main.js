const { app, BrowserWindow, ipcMain, dialog } = require("electron");
const fs = require("fs"),
  path = require("path"),
  { spawn } = require("child_process");
const mac = process.platform === "darwin";
const root = app.isPackaged
  ? process.resourcesPath
  : path.resolve(
      __dirname,
      mac ? "dist/Denoiser.app/Contents/Resources" : "dist/Denoiser/resources",
    );
let win, worker, tmp, pending, ready, latest;
function boot() {
  const exe = path.join(
    root,
    mac ? "python/bin/python3.12" : "python/python.exe",
  );
  const proc = (worker = spawn(
    exe,
    [
      "-I",
      "-B",
      "-X",
      "utf8",
      "-u",
      path.join(__dirname, "worker.py"),
      path.join(root, "denoiser"),
      tmp,
    ],
    { windowsHide: true },
  ));
  let output = "";
  proc.stderr.on("data", (d) => {
    output = (output + d).slice(-1500);
    console.error(d.toString());
  });
  function failed() {
    if (worker !== proc) return;
    worker = null;
    const error = "Движок остановлен. " + output;
    pending?.({ error });
    pending = null;
    ready = { error };
  }
  proc.on("error", (e) => {
    output = e.message;
    failed();
  });
  proc.on("exit", failed);
  proc.stdin.on("error", failed);
  require("readline")
    .createInterface({ input: proc.stdout })
    .on("line", (line) => {
      let msg;
      try {
        msg = JSON.parse(line);
      } catch {
        return;
      }
      if (msg.models) ready = msg;
      else if (msg.stage) win?.webContents.send("progress", msg);
      else if (msg.error || msg.result || msg.preview) {
        if (msg.result) latest = msg.result.id;
        pending?.(msg);
        pending = null;
      }
    });
}
ipcMain.handle("info", () => ready);
ipcMain.handle("tiff", async (e, data) => {
  const msg = await request(data, { clean: 0, sharpen: 1, preview: true });
  if (msg.error) throw Error(msg.error);
  return fs.promises.readFile(path.join(tmp, "preview.png"));
});
ipcMain.handle("process", (e, data, cfg) =>
  request(data, { clean: cfg.clean, sharpen: cfg.sharpen, up: cfg.up }),
);
function request(data, cfg) {
  if (
    !worker ||
    !ready?.models ||
    pending ||
    !data.length ||
    data.length > 80 * 1024 ** 2 ||
    !(cfg.clean >= 0 && cfg.clean <= 50 && cfg.sharpen >= 1 && cfg.sharpen <= 2)
  )
    throw Error("Проверьте параметры обработки");
  return new Promise((resolve, reject) => {
    pending = resolve;
    fs.writeFile(path.join(tmp, "input"), data, (err) => {
      if (err || !worker) {
        pending = null;
        return reject(err || Error("Движок остановлен"));
      }
      worker.stdin.write(JSON.stringify(cfg) + "\n");
    });
  });
}
function result(id, bits) {
  if (![8, 16].includes(bits)) throw Error("PNG");
  if (id === "demo")
    return path.join(__dirname, "assets/demo_" + bits + ".png");
  if (!latest || id !== latest) throw Error("Нет результата");
  return path.join(tmp, id + "_" + bits + ".png");
}
ipcMain.handle("preview", (e, id) => fs.promises.readFile(result(id, 8)));
ipcMain.handle("save", async (e, id, bits, name, lang) => {
  const src = result(id, bits);
  const { filePath } = await dialog.showSaveDialog(win, {
    title: lang === "en" ? "Save PNG" : "Сохранить PNG",
    buttonLabel: lang === "en" ? "Save" : "Сохранить",
    defaultPath:
      path.basename(name).replace(/\.[^.]*$/, "") +
      "_clean_" +
      bits +
      "bit.png",
    filters: [{ name: "PNG", extensions: ["png"] }],
  });
  if (filePath) {
    await fs.promises.copyFile(src, filePath);
    return true;
  }
});
ipcMain.on("window", (e, action) => {
  if (action === "close") win.close();
  if (action === "min") win.minimize();
  if (action === "max") {
    if (win.isMaximized()) win.unmaximize();
    else win.maximize();
  }
});
app.whenReady().then(() => {
  tmp = fs.mkdtempSync(path.join(app.getPath("temp"), "denoiser-"));
  boot();
  win = new BrowserWindow({
    width: 1360,
    height: 900,
    minWidth: 910,
    minHeight: 640,
    frame: false,
    backgroundColor: "#161719",
    icon: path.join(__dirname, "assets/icon.png"),
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      sandbox: true,
    },
  });
  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  win.webContents.on("will-navigate", (e) => e.preventDefault());
  win.loadFile("index.html");
  win.on("closed", () => {
    win = null;
    app.quit();
  });
});
app.on("will-quit", () => {
  worker?.kill();
  try {
    fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 4 });
  } catch {}
});
