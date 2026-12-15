const english = {
  "Язык интерфейса": "Interface language",
  Открыть: "Open",
  "Горячие клавиши": "Keyboard shortcuts",
  Свернуть: "Minimize",
  Развернуть: "Maximize",
  Закрыть: "Close",
  Сравнение: "Compare",
  До: "Before",
  После: "After",
  Оригинал: "Original",
  Сравнить: "Compare",
  Результат: "Output",
  Отдалить: "Zoom out",
  "Реальный размер": "Actual size",
  Приблизить: "Zoom in",
  "Вписать в окно": "Fit to window",
  "Запуск движка…": "Starting engine…",
  "Отпустите изображение": "Drop image here",
  Настройки: "Settings",
  "Сбросить настройки": "Reset settings",
  Сбросить: "Reset",
  Шумоподавление: "Noise reduction",
  Мягко: "Gentle",
  Стандарт: "Standard",
  Сильно: "Strong",
  "Сила очистки": "Strength",
  "Резкость краёв": "Edge sharpness",
  "Увеличение 2×": "Upscale 2×",
  "Для некоммерческого использования": "For non-commercial use only",
  Размер: "Dimensions",
  Формат: "Format",
  "Глубина цвета": "Bit depth",
  "8 бит": "8-bit",
  "16 бит": "16-bit",
  Обработать: "Process",
  "Сохранить PNG": "Save PNG",
  "Открыть изображение": "Open image",
  "Вставить из буфера": "Paste image",
  "Показать оригинал": "Show original",
  "Зажать пробел": "Hold Space",
  Масштаб: "Zoom",
  "Колесо мыши": "Mouse wheel",
  "Файл AnimeSharp V4 не найден": "AnimeSharp V4 model file missing",
  "Результат превышает 64 Мп": "Output exceeds 64 MP",
  "Включите очистку или увеличение": "Enable noise reduction or upscaling",
  "На холсте предыдущий результат": "Showing the previous result",
  "Нужен файл размером до 80 МБ": "Choose a non-empty file up to 80 MB",
  "Не удалось открыть изображение": "Could not open the image",
  "PNG сохранён": "PNG saved",
  Подготовка: "Preparing",
  "Очистка шума": "Reducing noise",
  Увеличение: "Upscaling",
  Сохранение: "Saving",
  "Ошибка запуска": "Startup failed",
  "Движок остановлен": "Processing engine stopped",
  "Проверьте параметры обработки": "Check the processing settings",
  "Нет результата": "No output available",
  "Не хватает видеопамяти. Уменьшите масштаб.":
    "Insufficient GPU memory. Disable upscaling or use a smaller image.",
  "Не удалось прочитать файл как изображение": "Could not decode the image",
  "Не удалось сохранить PNG": "Could not save the PNG",
  "Не удалось обработать изображение": "Could not process the image",
};
let lang = localStorage.getItem("language") === "en" ? "en" : "ru";
function t(key) {
  return lang === "en" ? (english[key] ?? key) : key;
}
// Bind only the original interface copy, leaving filenames and device names intact.
const localizedNodes = [];
const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
while (walker.nextNode()) {
  const node = walker.currentNode;
  if (["action", "gpu"].includes(node.parentElement.id)) continue;
  const key = node.data.trim().replace(/\s+/g, " ");
  if (Object.hasOwn(english, key)) localizedNodes.push([node, key]);
}
for (const el of document.querySelectorAll("[title],[aria-label]")) {
  for (const attr of el.attributes) {
    if (
      ["title", "aria-label"].includes(attr.name) &&
      Object.hasOwn(english, attr.value)
    )
      localizedNodes.push([attr, attr.value]);
  }
}
function translatePage() {
  document.documentElement.lang = lang;
  for (const [node, key] of localizedNodes) node.nodeValue = t(key);
}
translatePage();
