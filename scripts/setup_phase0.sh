#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="/Users/enginozguz/ComfyUI-Installs/ComfyUI/ComfyUI/.venv/bin/python"
SHARED_MODELS="/Users/enginozguz/ComfyUI-Shared/models"
WITH_LIPSYNC=false

if [[ "${1:-}" == "--with-lipsync" ]]; then
    WITH_LIPSYNC=true
fi

echo "ℹ️  [Faz 0] Çalışma zamanı doğrulanıyor..."
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "❌ [Hata] Beklenen Python venv bulunamadı: $PYTHON_BIN"
    exit 1
fi

mkdir -p "$PROJECT_DIR/bin"
mkdir -p "$SHARED_MODELS/hyperswap" "$SHARED_MODELS/sams" "$SHARED_MODELS/facerestore_models/KEEP" \
         "$SHARED_MODELS/musetalk/musetalkV15" "$SHARED_MODELS/latentsync/whisper"

# 1. Statik arm64 FFmpeg (VideoToolbox destekli) kurulumu
FFMPEG_SRC="$("$PYTHON_BIN" -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")"
if [[ ! -x "$FFMPEG_SRC" ]]; then
    echo "❌ [Hata] Statik FFmpeg kaynağı bulunamadı."
    exit 1
fi
cp -f "$FFMPEG_SRC" "$PROJECT_DIR/bin/ffmpeg"
chmod +x "$PROJECT_DIR/bin/ffmpeg"
echo "✅ [FFmpeg] Kuruldu: $PROJECT_DIR/bin/ffmpeg"

"$PROJECT_DIR/bin/ffmpeg" -hide_banner -encoders 2>/dev/null | grep -q "h264_videotoolbox"
echo "✅ [FFmpeg] h264_videotoolbox / hevc_videotoolbox donanım kodlaması aktif."

# 2. cv2 (libavdevice.61) izolasyon kontrolü (av modülü yasaklı -> sıfır dylib çakışması)
DYLIB_CHECK="$("$PYTHON_BIN" -c "import sys; sys.path.insert(0, '$PROJECT_DIR'); from backend.core.env_guard import install_dylib_import_guard, verify_cv2_isolation; install_dylib_import_guard(); print(verify_cv2_isolation())" 2>&1)"
if echo "$DYLIB_CHECK" | grep -q "AVFFrameReceiver"; then
    echo "❌ [Hata] Objective-C AVFFrameReceiver dylib çakışması tespit edildi!"
    echo "$DYLIB_CHECK"
    exit 1
fi
echo "✅ [Güvenlik] OpenCV (cv2) sıfır dylib çakışması ile doğrulandı."

# 3. Eksik / yeni Faz 0 modellerini indir (mevcut geçerli dosyaları atla)
download_if_missing() {
    local url="$1"
    local dest="$2"
    local min_bytes="$3"
    if [[ -f "$dest" ]]; then
        local actual
        actual="$(stat -f%z "$dest" 2>/dev/null || echo 0)"
        if (( actual >= min_bytes )); then
            echo "⏭️  [Atlandı] Zaten mevcut ($(du -h "$dest" | cut -f1)): $dest"
            return 0
        fi
        echo "⚠️  [Yeniden İndiriliyor] Eksik/bozuk dosya ($actual bayt < $min_bytes): $dest"
        rm -f "$dest"
    fi
    echo "⬇️  [İndiriliyor] $(basename "$dest") ..."
    curl -L --fail --retry 3 --progress-bar "$url" -o "${dest}.part"
    mv "${dest}.part" "$dest"
    echo "✅ [Hazır] $dest ($(du -h "$dest" | cut -f1))"
}

# AlphaFace 256 (FaceFusion models-3.9.0)
download_if_missing \
    "https://huggingface.co/facefusion/models-3.9.0/resolve/main/alphaface_256.onnx" \
    "$SHARED_MODELS/hyperswap/alphaface_256.onnx" \
    500000000

# SimSwap 512 + CrossFace SimSwap (FS001'deki 138MB bozuk dosyadan bağımsız temiz kopya)
download_if_missing \
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/simswap_unofficial_512.onnx" \
    "$SHARED_MODELS/hyperswap/simswap_unofficial_512.onnx" \
    220000000

download_if_missing \
    "https://huggingface.co/facefusion/models-3.4.0/resolve/main/crossface_simswap.onnx" \
    "$SHARED_MODELS/hyperswap/crossface_simswap.onnx" \
    20000000

# SAM 2.1 Hiera Small
download_if_missing \
    "https://huggingface.co/facebook/sam2.1-hiera-small/resolve/main/sam2.1_hiera_small.pt" \
    "$SHARED_MODELS/sams/sam2.1_hiera_small.pt" \
    170000000

# KEEP Video-Aware Face Restoration
download_if_missing \
    "https://github.com/jnjaby/KEEP/releases/download/v1.0.0/KEEP-b76feb75.pth" \
    "$SHARED_MODELS/facerestore_models/KEEP/KEEP-b76feb75.pth" \
    600000000

if [[ ! -d "$PROJECT_DIR/vendor/KEEP" ]]; then
    echo "⬇️  [Klonlanıyor] KEEP PyTorch mimari kodu..."
    mkdir -p "$PROJECT_DIR/vendor"
    git clone --recursive --depth 1 https://github.com/jnjaby/KEEP.git "$PROJECT_DIR/vendor/KEEP"
    "$PYTHON_BIN" -c "
p = '$PROJECT_DIR/vendor/KEEP/basicsr/archs/keep_arch.py'
txt = open(p).read().replace('from re import T\n', '')
open(p, 'w').write(txt)
init_p = '$PROJECT_DIR/vendor/KEEP/basicsr/__init__.py'
open(init_p, 'w').write('from .archs import *\nfrom .ops import *\nfrom .utils import *\nfrom .version import __gitsha__, __version__\n')
"
    echo "✅ [Hazır] KEEP mimari kodu eklendi."
fi

if [[ "$WITH_LIPSYNC" == true ]]; then
    download_if_missing \
        "https://huggingface.co/TMElyralab/MuseTalk/resolve/main/musetalkV15/musetalk.json" \
        "$SHARED_MODELS/musetalk/musetalkV15/musetalk.json" \
        100
    download_if_missing \
        "https://huggingface.co/TMElyralab/MuseTalk/resolve/main/musetalkV15/unet.pth" \
        "$SHARED_MODELS/musetalk/musetalkV15/unet.pth" \
        3000000000
    download_if_missing \
        "https://huggingface.co/ByteDance/LatentSync-1.5/resolve/main/latentsync_unet.pt" \
        "$SHARED_MODELS/latentsync/latentsync_unet.pt" \
        4500000000
    download_if_missing \
        "https://huggingface.co/ByteDance/LatentSync-1.5/resolve/main/whisper/tiny.pt" \
        "$SHARED_MODELS/latentsync/whisper/tiny.pt" \
        70000000
fi

echo "✅ [Faz 0] Tüm ön-koşullar tamamlandı."
