# Denoiser для macOS и Windows

Локальная очистка иллюстраций с DRUNet и увеличение в два раза с AnimeSharp V4. Модели входят в готовые сборки. Интернет, системный Python и отдельная установка PyTorch для работы приложения не нужны.

## Запуск

- **macOS 15 и новее**. На Mac с чипом Apple выберите `Denoiser-macOS-arm64.zip`, на Mac с процессором Intel выберите `Denoiser-macOS-x86_64.zip`. Распакуйте архив и перенесите Denoiser.app в «Программы». Подпись ad hoc, без Developer ID и нотариального заверения Apple. macOS может запросить разрешение на открытие приложения. На Apple Silicon используется ONNX Runtime с Core ML при наличии поддержки, на Intel — CPU. Для расчёта цвета вдоль контуров используется CPU с двойной точностью.
- **Windows x64**. Распакуйте всю папку Denoiser в отдельный каталог и запустите Denoiser.exe. Версия с DirectML и OpenCL проверена на RTX 4090. В отсутствие подходящего OpenCL-устройства используется медленный режим CPU. См. [сравнение версий для Windows](BENCHMARK.md).

Выбор языка RU / EN находится в верхней панели рядом со справкой. Приложение запоминает выбор. По умолчанию используется русский язык.

## Работа с изображениями

При запуске открыт пример из `assets/source.png`. Правая половина показывает заранее рассчитанный результат DRUNet с силой 18 и резкостью 1,2×. Перетащите свой файл в окно, вставьте его из буфера или нажмите Ctrl+O. На Mac вместо Ctrl можно использовать ⌘.

1. Выберите силу очистки и резкость. Для увеличения без очистки выключите шумоподавление.
2. По необходимости включите увеличение 2× с AnimeSharp V4. Ограничения исходного движка — файл до 80 МБ и результат до 64 Мп.
3. Нажмите «Обработать». После изменения параметров повторите обработку, чтобы обновить сравнение.
4. Перемещайте разделитель, приближайте колесом мыши и двигайте увеличенное изображение перетаскиванием. Пробел временно показывает оригинал, Ctrl+0 вписывает изображение в окно.
5. Выберите 8 или 16 бит и нажмите Ctrl+S. Оригинал остаётся без изменений при сохранении в новый файл. До закрытия приложения сохраните нужный результат.

Единственный апскейлер в сборке — AnimeSharp V4 2×. Согласно исходному каталогу, лицензия CC BY-NC-SA 4.0 ограничивает его применение некоммерческими задачами.

При обработке сохраняются встроенные RGB-профили ICC, включая Display P3, и метки cICP, доступные декодеру OpenCV. Предпросмотр и PNG обеих разрядностей используют один и тот же профиль. Для проверки цвета открывайте результат в программе с поддержкой ICC.

## Сборка macOS

Нужны Mac с macOS 15+, Node.js 24, утилиты командной строки Xcode и авторизованный GitHub CLI. Работайте из корня репозитория. Веса ONNX хранятся в [релизе models-v1](https://github.com/pepu-motion/Denoiser/releases/tag/models-v1). Сборщик проверяет SHA-256 моделей и переносимого Python.

```bash
npm ci
gh release download models-v1 -R pepu-motion/Denoiser -p '*.onnx' -D models
npm run build:mac
npm test -- --dist
```

Сборка под архитектуру текущего компьютера создаёт `dist/Denoiser.app` и ZIP. Для двух архитектур запустите [macOS в GitHub Actions](https://github.com/pepu-motion/Denoiser/actions/workflows/mac.yml). Проверки выполняются на приложениях, заново извлечённых из ZIP.

## Сборка Windows

Нужны Node.js 24, uv, GitHub CLI и PowerShell. Здесь исходные веса для экспорта размещаются рядом с репозиторием. При наличии готового окружения research шаги его подготовки можно пропустить.

```powershell
uv venv --python 3.12 ../research/.venv
$py = '../research/.venv/Scripts/python.exe'
uv pip install --python $py --torch-backend cpu torch==2.11.0 torchvision==0.26.0 spandrel==0.4.2 numpy==2.5.5 scikit-image==0.26.0 opencv-python-headless==5.1.0.95 typing-extensions==4.16.0 packaging==26.4
gh release download models-v1 -R pepu-motion/Denoiser -p drunet_color.pth -D ../research/denoiser
gh release download models-v1 -R pepu-motion/Denoiser -p '*.safetensors' -D ../research/denoiser/models
npm ci
uv pip install --python $py --target .build-deps --no-deps -r build-requirements.txt
npm run build
npm test -- --dist
```

Полная сборка начинает с пустого каталога, экспортирует модели и проверяет запуск обработчика перед заменой dist/Denoiser. Перед заменой закройте программу. Для обновления кода Windows без повторного экспорта используйте `npm run build -- --app-only`.

## Устройство проекта

- `main.js`, `preload.js`, `ui.js` и `locale.js` отвечают за окно Electron, сравнение и переключение языка. Для разработки интерфейса после сборки доступны `npm start` и `npm test`.
- `worker.py` общается с Electron по стандартным потокам. Временные изображения находятся в отдельной папке на время сеанса.
- `engine/` содержит обработку, декодирование, перенос цветового профиля и экспорт PNG. При экспорте AnimeSharp в ONNX некоторые константы хранятся в FP16 после проверки побитового совпадения при восстановлении в FP32.
- Исходный файл [DRUNet Color](https://github.com/cszn/KAIR/releases/download/v1.0/drunet_color.pth) взят из KAIR. Для AnimeSharp V4 действуют ограничения CC BY-NC-SA 4.0 согласно исходному каталогу.
