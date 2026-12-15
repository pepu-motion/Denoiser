lucide.createIcons();
const $ = (s) => document.getElementById(s),
  all = (s) => [...document.querySelectorAll(s)];
const view = $("view"),
  paper = $("paper"),
  line = $("line"),
  before = $("before"),
  after = $("after");
let mode = "split",
  ratio = 0.5,
  zoom = 1,
  fit = true,
  x = 0,
  y = 0,
  drag,
  holding = false;
let file,
  demo = true,
  model,
  bit = 8,
  busy = false,
  ready = false,
  result = { id: "demo" },
  last,
  timer;
const dialog = document.querySelector("dialog");
let stage = "Подготовка",
  fraction = 0,
  gpu = "",
  startupFailed = false,
  toastKey;
function translateState() {
  select("lang", lang);
  $("gpu").textContent =
    gpu || t(startupFailed ? "Ошибка запуска" : "Запуск движка…");
  $("action").textContent = busy
    ? t(stage) +
      (stage === "Увеличение" ? " " + Math.round(100 * fraction) + "%" : "…")
    : t("Обработать");
  if (toastKey) $("toast").textContent = t(toastKey);
}
for (const button of all("[data-lang]")) {
  button.onclick = () => {
    lang = button.dataset.lang;
    localStorage.setItem("language", lang);
    translatePage();
    update();
  };
}
function toast(msg) {
  toastKey = msg;
  $("toast").textContent = t(msg);
  $("toast").hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => ($("toast").hidden = true), 4500);
}
function showError(error, fallback) {
  console.error(error);
  toast(
    Object.keys(english).find((key) => error.message.includes(key)) || fallback,
  );
}
function select(key, value) {
  all("[data-" + key + "]").forEach((b) => {
    const selected = b.dataset[key] == value;
    b.classList.toggle("active", selected);
    b.setAttribute("aria-pressed", selected);
  });
}
for (const b of all("[data-act]"))
  b.onclick = () => desktop.window(b.dataset.act);
$("help").onclick = () => dialog.showModal();
$("dismiss").onclick = () => dialog.close();
function dimensions() {
  return result?.out || [before.naturalWidth, before.naturalHeight];
}
function render() {
  const [w, h] = dimensions(),
    W = view.clientWidth,
    H = view.clientHeight;
  if (!w) return;
  if (fit) {
    zoom = Math.min((W - 66) / w, (H - 58) / h, 1);
    x = y = 0;
  }
  const a = w * zoom,
    b = h * zoom;
  x = Math.max(
    -Math.max(0, (a - W) / 2),
    Math.min(x, Math.max(0, (a - W) / 2)),
  );
  y = Math.max(
    -Math.max(0, (b - H) / 2),
    Math.min(y, Math.max(0, (b - H) / 2)),
  );
  const l = (W - a) / 2 + x,
    t = (H - b) / 2 + y;
  Object.assign(paper.style, {
    width: a + "px",
    height: b + "px",
    top: t + "px",
    left: l + "px",
  });
  const m = holding || !result ? "before" : mode;
  const L = Math.max(l, 0),
    R = Math.min(W, l + a),
    T = Math.max(0, t) + 14;
  const split = L + ratio * (R - L);
  line.hidden = m !== "split";
  line.style.left = split - l + "px";
  line.style.top = Math.max(0, -t) + "px";
  line.style.height = Math.min(H, b) + "px";
  line.setAttribute("aria-valuenow", Math.round(ratio * 100));
  before.style.clipPath =
    m === "before"
      ? "none"
      : "inset(0 " + (m === "after" ? a : a + l - split) + "px 0 0)";
  after.hidden = m === "before";
  $("left").hidden =
    m === "after" || (m === "split" && split - L < 70) || a < 120;
  $("right").hidden =
    m === "before" || (m === "split" && R - split < 90) || a < 120;
  $("left").style.left = L + 14 + "px";
  $("right").style.right = W - R + 14 + "px";
  $("right").style.top = $("left").style.top = T + "px";
  $("zoom").textContent = Math.round(zoom * 100) + "%";
  select("mode", m);
}
function magnify(z, dx = 0, dy = 0) {
  fit = false;
  z = Math.max(0.01, Math.min(32, z));
  x = dx + ((x - dx) * z) / zoom;
  y = dy + ((y - dy) * z) / zoom;
  zoom = z;
  render();
}
view.onwheel = (e) => {
  e.preventDefault();
  const rect = view.getBoundingClientRect();
  magnify(
    zoom * (e.deltaY > 0 ? 1 / 1.15 : 1.15),
    e.clientX - rect.left - rect.width / 2,
    e.clientY - rect.top - rect.height / 2,
  );
};
view.onpointerdown = (e) => {
  drag = { split: line.contains(e.target), x: e.clientX - x, y: e.clientY - y };
  view.setPointerCapture(e.pointerId);
};
view.onpointermove = (e) => {
  if (!drag) return;
  if (drag.split) {
    const r = paper.getBoundingClientRect(),
      l = Math.max(r.left, 0);
    ratio = Math.min(
      1,
      Math.max(0, (e.clientX - l) / (Math.min(view.clientWidth, r.right) - l)),
    );
  } else {
    x = e.clientX - drag.x;
    y = e.clientY - drag.y;
  }
  render();
};
view.onlostpointercapture = () => (drag = null);
line.onkeydown = (e) => {
  if (e.key.startsWith("Arrow")) {
    ratio = Math.max(
      0,
      Math.min(1, ratio + (e.key === "ArrowLeft" ? -0.03 : 0.03)),
    );
    render();
  }
};
$("fit").onclick = () => {
  fit = true;
  render();
};
$("zoom").onclick = () => magnify(1);
$("plus").onclick = () => magnify(zoom * 1.25);
$("minus").onclick = () => magnify(zoom / 1.25);
window.onresize = render;
for (const b of all("[data-mode]"))
  b.onclick = () => {
    mode = b.dataset.mode;
    render();
  };
function config() {
  return {
    clean: $("clean").checked ? +$("strength").value : 0,
    sharpen: +$("sharp").value,
    up: $("up").checked && model ? model.key : "",
  };
}
function update() {
  translateState();
  const c = config(),
    s = $("up").checked ? 2 : 1,
    w = before.naturalWidth,
    h = before.naturalHeight;
  const changed = JSON.stringify(c) !== last;
  $("size").textContent = w + " × " + h + " px";
  $("format").textContent = demo
    ? "PNG"
    : (file.type.split("/")[1] || file.name.split(".").pop()).toUpperCase();
  $("out").textContent = w * s + " × " + h * s + " px";
  $("adjust").hidden = !c.clean;
  $("upOptions").hidden = s === 1;
  $("sv").textContent = c.clean;
  $("hv").textContent =
    Number(c.sharpen.toFixed(2)).toLocaleString(lang, {
      minimumFractionDigits: 1,
    }) + "×";
  for (const r of all("input[type=range]"))
    r.style.setProperty(
      "--p",
      (100 * (r.value - r.min)) / (r.max - r.min) + "%",
    );
  select("val", c.clean);
  select("bit", bit);
  const reason =
    ready && s === 2 && !model
      ? "Файл AnimeSharp V4 не найден"
      : w * h * s * s > 64000000
        ? "Результат превышает 64 Мп"
        : !c.clean && s === 1
          ? "Включите очистку или увеличение"
          : "";
  $("run").disabled = busy || !ready || !!reason || !w;
  $("open").disabled = busy;
  $("save").disabled = busy || !result || changed;
  for (const b of all("[data-mode]"))
    b.disabled = !result && b.dataset.mode !== "before";
  for (const b of all(
    "aside input, aside select, aside button:not(.actions button)",
  ))
    b.disabled = busy;
  if (!busy) {
    $("status").textContent =
      t(reason) ||
      (result && changed
        ? t("На холсте предыдущий результат")
        : result?.seconds != null
          ? lang === "en"
            ? "Done in " + result.seconds + " s"
            : "Готово за " + result.seconds.toLocaleString(lang) + " с"
          : "");
  }
  render();
}
$("reset").onclick = () => {
  $("clean").checked = true;
  $("strength").value = 18;
  $("sharp").value = 1.2;
  $("up").checked = false;
  bit = 8;
  update();
};
for (const b of all("[data-val]"))
  b.onclick = () => {
    $("strength").value = b.dataset.val;
    update();
  };
for (const b of all("[data-bit]"))
  b.onclick = () => {
    bit = +b.dataset.bit;
    update();
  };
for (const b of all("aside input,select")) b.oninput = update;
function release(url) {
  if (url.startsWith("blob:")) URL.revokeObjectURL(url);
}
async function load(f) {
  if (busy || !f) return;
  if (!f.size || f.size > 80 * 1024 ** 2)
    return toast("Нужен файл размером до 80 МБ");
  let url = URL.createObjectURL(f);
  stage = "Подготовка";
  busy = true;
  update();
  try {
    const img = new Image();
    img.src = url;
    try {
      await img.decode();
    } catch {
      if (!/\.tiff?$/i.test(f.name))
        throw Error("Не удалось открыть изображение");
      release(url);
      url = URL.createObjectURL(
        new Blob([await desktop.tiff(new Uint8Array(await f.arrayBuffer()))], {
          type: "image/png",
        }),
      );
      img.src = url;
      await img.decode();
    }
    release(before.src);
    release(after.src);
    before.src = url;
    await before.decode();
    file = f;
    demo = false;
    result = null;
    fit = true;
    ratio = 0.5;
    mode = "before";
    $("name").textContent = f.name;
  } catch (e) {
    release(url);
    showError(e, "Не удалось открыть изображение");
  } finally {
    busy = false;
    update();
  }
}
$("open").onclick = () => $("file").click();
$("file").onchange = (e) => {
  load(e.target.files[0]);
  e.target.value = "";
};
window.ondragover = (e) => {
  e.preventDefault();
  $("drop").hidden = busy;
};
window.ondragleave = (e) => {
  if (!e.relatedTarget) $("drop").hidden = true;
};
window.ondrop = (e) => {
  e.preventDefault();
  $("drop").hidden = true;
  load(e.dataTransfer.files[0]);
};
window.onpaste = (e) => load(e.clipboardData.files[0]);
desktop.progress((progress) => {
  stage = progress.stage;
  fraction = progress.frac;
  translateState();
});
$("run").onclick = async () => {
  stage = "Подготовка";
  busy = true;
  update();
  $("status").textContent = "";
  try {
    const data = demo
      ? await (await fetch("assets/source.png")).arrayBuffer()
      : await file.arrayBuffer();
    const c = config(),
      r = await desktop.process(new Uint8Array(data), c);
    if (r.error) throw Error(r.error);
    const url = URL.createObjectURL(
      new Blob([await desktop.preview(r.result.id)], { type: "image/png" }),
    );
    release(after.src);
    after.src = url;
    await after.decode();
    result = r.result;
    last = JSON.stringify(c);
    mode = "split";
    fit = true;
    ratio = 0.5;
  } catch (e) {
    showError(e, "Не удалось обработать изображение");
  } finally {
    busy = false;
    update();
  }
};
$("save").onclick = async () => {
  try {
    if (await desktop.save(result.id, bit, $("name").textContent, lang))
      toast("PNG сохранён");
  } catch (e) {
    showError(e, "Не удалось сохранить PNG");
  }
};
if (navigator.platform.startsWith("Mac")) {
  for (const key of document.querySelectorAll("kbd"))
    key.textContent = key.textContent.replace("Ctrl", "⌘");
}
window.onkeydown = (e) => {
  if (dialog.open || e.target.tagName === "SELECT") return;
  const shortcut = e.ctrlKey || e.metaKey;
  if (shortcut && e.code === "KeyO") $("open").click();
  if (shortcut && e.code === "KeyS") $("save").click();
  if (shortcut && e.code === "Digit0") $("fit").click();
  if (
    e.code === "Enter" &&
    !e.repeat &&
    (!e.target.matches("button") || !e.target.matches(":focus-visible"))
  ) {
    e.preventDefault();
    $("run").click();
  }
  if (e.code === "Space") {
    e.preventDefault();
    holding = true;
    render();
  }
};
window.onkeyup = (e) => {
  if (e.code === "Space") {
    holding = false;
    render();
  }
};
window.onblur = () => {
  holding = false;
  render();
};
last = JSON.stringify(config());
translateState();
before.decode().then(update);
async function init() {
  const info = await desktop.info();
  if (!info) return setTimeout(init, 300);
  if (info.error) {
    startupFailed = true;
    translateState();
    return showError(Error(info.error), "Ошибка запуска");
  }
  gpu = info.gpu;
  model = info.models[0];
  ready = true;
  update();
}
init();
