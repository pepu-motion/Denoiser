#!/bin/bash
# Build natively on a Mac. The portable Python distribution moves with the .app.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(uname)" == Darwin ]] || { echo "Run on macOS"; exit 1; }
arch="$(uname -m)"
case "$arch" in
  arm64) triple=aarch64; sha=2f11b8aa3726bdbd87dd9eb76568412faddf4f47e26913fa45d6a2e424972acd ;;
  x86_64) triple=x86_64; sha=b78a4c479f1964ec484880bee567568266f68da102269fb93a05fe8716b45f91 ;;
  *) echo "Unsupported architecture: $arch"; exit 1 ;;
esac
mkdir -p dist
stage="$(mktemp -d "$PWD/dist/macos.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
bundle="$stage/Denoiser.app"
res="$bundle/Contents/Resources"
plist="$bundle/Contents/Info.plist"
node node_modules/electron/install.js
ditto node_modules/electron/dist/Electron.app "$bundle"
mv "$bundle/Contents/MacOS/Electron" "$bundle/Contents/MacOS/Denoiser"
for field in CFBundleName CFBundleDisplayName CFBundleExecutable; do
  plutil -replace "$field" -string Denoiser "$plist"
done
plutil -replace CFBundleIdentifier -string com.pepu-motion.denoiser "$plist"
plutil -replace CFBundleShortVersionString -string "$(node -p 'require("./package.json").version')" "$plist"
plutil -replace LSMinimumSystemVersion -string 15.0 "$plist"
rm -f "$res/default_app.asar"
mkdir -p "$stage/AppIcon.iconset" "$res/app/node_modules/lucide/dist/umd" "$res/denoiser/models"
for n in 16 32 128 256 512; do
  sips -z "$n" "$n" assets/icon.png --out "$stage/AppIcon.iconset/icon_${n}x${n}.png" >/dev/null
  sips -z "$((n*2))" "$((n*2))" assets/icon.png --out "$stage/AppIcon.iconset/icon_${n}x${n}@2x.png" >/dev/null
done
iconutil -c icns "$stage/AppIcon.iconset" -o "$res/Denoiser.icns"
plutil -replace CFBundleIconFile -string Denoiser.icns "$plist"
cp -R assets main.js preload.js index.html style.css ui.js locale.js worker.py package.json "$res/app/"
cp node_modules/lucide/dist/umd/lucide.min.js "$res/app/node_modules/lucide/dist/umd/"
cp node_modules/lucide/LICENSE "$res/app/node_modules/lucide/"
cp engine/*.py "$res/denoiser/"
clang++ -O3 -std=c++17 -ffp-contract=off -dynamiclib engine/solver_cpu.cpp -o "$res/denoiser/solver_cpu.dylib"
codesign --force -s - "$res/denoiser/solver_cpu.dylib"
(cd models && shasum -a 256 -c ../scripts/models.sha256)
cp models/{anime,drunet}.onnx "$res/denoiser/models/"
url="https://releases.astral.sh/github/python-build-standalone/releases/download/20261110/cpython-3.12.16%2B20261110-${triple}-apple-darwin-install_only_stripped.tar.gz"
curl -fLsS --retry 3 "$url" -o "$stage/python.tar.gz"
echo "$sha  $stage/python.tar.gz" | shasum -a 256 -c -
tar -xzf "$stage/python.tar.gz" -C "$res"
py="$res/python/bin/python3.12"
site="$res/python/lib/python3.12/site-packages"
"$py" -I -B -m pip install --only-binary=:all: --no-compile --no-deps --disable-pip-version-check -r scripts/mac-requirements.txt
cp "$site"/skimage/morphology/_skeletonize_various_cy*.so "$site/"
rm -rf "$site/skimage" "$site/numpy/tests" "$site/cv2/data/"*.xml
cp node_modules/electron/dist/LICENSE* "$res/"
"$py" -I -B -X utf8 "$res/app/worker.py" "$res/denoiser" "$stage" </dev/null
codesign --force --deep --sign - "$bundle"
codesign --verify --deep --strict --verbose=2 "$bundle"
if [[ -e dist/Denoiser.app ]]; then mv dist/Denoiser.app "$stage/previous.app"; fi
mv "$bundle" dist/Denoiser.app
ditto -c -k --keepParent dist/Denoiser.app "dist/Denoiser-macOS-$arch.zip"
