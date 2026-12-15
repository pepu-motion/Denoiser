const { contextBridge, ipcRenderer } = require("electron");
contextBridge.exposeInMainWorld("desktop", {
  info: () => ipcRenderer.invoke("info"),
  tiff: (data) => ipcRenderer.invoke("tiff", data),
  process: (data, cfg) => ipcRenderer.invoke("process", data, cfg),
  preview: (id) => ipcRenderer.invoke("preview", id),
  save: (...args) => ipcRenderer.invoke("save", ...args),
  window: (a) => ipcRenderer.send("window", a),
  progress: (fn) => ipcRenderer.on("progress", (e, v) => fn(v)),
});
