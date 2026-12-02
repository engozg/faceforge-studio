<div align="center">

<img src="docs/assets/hero-banner.png" alt="FaceForge Studio Banner" width="100%" />

# FaceForge Studio

**Apple Silicon (M1–M5) için %100 Yerel, Çevrimdışı AI Video, Fotoğraf ve Canlı Kamera Yüz Değiştirme Stüdyosu**

[![Platform](https://img.shields.io/badge/macOS-14.0%2B%20Apple%20Silicon-0A84FF?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/engozg/faceforge-studio/releases/latest)
[![Swift](https://img.shields.io/badge/Swift-AppKit%20%2B%20Metal-F05138?style=for-the-badge&logo=swift&logoColor=white)](#mimari--apple-silicon-optimizasyonları)
[![CoreML](https://img.shields.io/badge/CoreML%20%2B%20MPS-GPU%20%2B%20ANE-7C3AED?style=for-the-badge)](#apple-silicon-coreml-hızlandırmaları)
[![Languages](https://img.shields.io/badge/Diller-6%20(TR%2FEN%2FDE%2FES%2FFR%2FIT)-0EA5E9?style=for-the-badge)](#çoklu-dil-desteği-6-dil)
[![Release](https://img.shields.io/badge/Release-v1.1.0%20(.dmg%20%2F%20.zip)-10B981?style=for-the-badge)](https://github.com/engozg/faceforge-studio/releases/latest)

[Özellikler](#öne-çıkan-özellikler) • [Arayüz Vitrini](#arayüz-vitrini) • [Mimari](#mimari) • [Performans](#ölçülen-apple-m5-max-performansı) • [Model Havuzu](#model-havuzu) • [Kurulum](#derleme-ve-kurulum)

</div>

---

> [!IMPORTANT]
> **%100 Cihaz İçi Gizlilik:** FaceForge Studio tamamen çevrimdışı çalışır. Yüz fotoğraflarınız, videolarınız ve kamera akışınız hiçbir bulut sunucusuna yüklenmez; kredi, abonelik veya telemetri içermez.

## Arayüz Vitrini

<p align="center">
  <img src="docs/assets/studio-ui-preview.png" alt="FaceForge Studio Karanlık Mod Stüdyo Arayüzü" width="100%" />
</p>

## Öne Çıkan Özellikler

| Modül | Yetenekler |
| :--- | :--- |
| **🎬 Video Modu** | Sahnedeki kişileri otomatik kümeleme (`A→X, B→Y`), çoklu referans açı ortalaması, kare kare sürüklenebilir Önce/Sonra bölünmüş önizleme, VFR zaman damgası koruma |
| **📸 Fotoğraf Modu** | Yüksek çözünürlüklü PNG / JPEG / HEIC desteği, FFHQ `512` / `1024` ikinci aşama restorasyon ve anlık karşılaştırmalı dışa aktarma |
| **📷 Canlı Kamera Sekmesi** | Paylaşımlı `LiveSwapCore` motoru ile doğrudan webcam önizleme, tek tıkla referans kimlik değiştirme, 9 yerel `Restyle` stili ve OBS Sanal Kamera çıkışı |
| **🎭 Maske & Renk** | `XSeg (1/2/3 + Ensemble)`, `BiSeNet (ResNet-18/34)`, zor sahnelerde `SAM 2.1`, gözlük/göz/ağız koruma, cilt-odaklı CIE-LAB renk uyumu ve **Ters-Afin Poisson Harmanlama** |
| **🎞️ Sıfır-Disk VideoToolbox** | Diske geçici PNG yazmadan bellek içi boru hattı, Apple donanım `h264_videotoolbox` / `hevc_videotoolbox` kodlama ve orijinal sesi kayıpsız aktarma (`-c:a copy`) |
| **✨ Yaratıcı Modüller** | `FRAN` yaş değiştirme (`-25` / `+40` yıl), `LivePortrait` ifade aktarımı ve isteğe bağlı yerel `MuseTalk` / `LatentSync` dudak senkronu |
| **🌐 6 Dil Anlık Geçiş** | Yeniden başlatma gerektirmeden **Türkçe, English, Deutsch, Español, Français, Italiano** arayüz ve sistem dili otomatik algılama |

---

## Çoklu Dil Desteği (6 Dil)

Sağ üstteki `🌐` dil seçiciden veya macOS menü çubuğundaki **Dil / Language** menüsünden Video, Fotoğraf ve Canlı Kamera sekmelerinin tamamını anlık olarak değiştirebilirsiniz:

🇹🇷 **Türkçe (`TR`)** • 🇬🇧 **English (`EN`)** • 🇩🇪 **Deutsch (`DE`)** • 🇪🇸 **Español (`ES`)** • 🇫🇷 **Français (`FR`)** • 🇮🇹 **Italiano (`IT`)**

---

## Mimari & Apple Silicon Optimizasyonları

<p align="center">
  <img src="docs/assets/pipeline-architecture.png" alt="FaceForge Studio GPU + ANE Boru Hattı" width="100%" />
</p>

```mermaid
flowchart LR
    UI["Native macOS AppKit UI\n(Video • Fotoğraf • Canlı Kamera)"] -->|HTTP / WebSocket LSF1| SRV["Python 3.13 Singleton Warm Engine\n(backend/server.py :8795)"]
    SRV --> OPT["CoreML ONNX Grafik Optimizatörü\n(~/Library/Caches/FaceForgeStudio)"]
    OPT -->|MLComputeUnits: CPUAndGPU| DET["Tespit: YuNet / Buffalo-L det_10g"]
    OPT -->|MLComputeUnits: ALL / ANE| SWP["Swap: HyperSwap / SimSwap / AlphaFace / Ghost / InSwapper"]
    DET --> MSK["Oklüzyon & Renk\nXSeg + BiSeNet + SAM 2.1 + LAB + Poisson"]
    SWP --> MSK
    MSK -->|MPS / CoreML| RST["Restorasyon\nCodeFormer / KEEP / GPEN-1024 / RestoreFormer++"]
    RST -->|Bellek İçi Pipe| FFM["Statik arm64 FFmpeg\nVideoToolbox H.264 / HEVC + -c:a copy"]
```

### Apple Silicon CoreML Hızlandırmaları
- **CoreML Grafik Optimizatörü** ([onnx_coreml_optimizer.py](backend/core/onnx_coreml_optimizer.py)): Paylaşımlı disk havuzlarına (`ComfyUI-Shared` / `FS001`) **hiçbir dosya yazmadan** optimize grafikleri `~/Library/Caches/FaceForgeStudio/onnx_coreml/` içinde önbellekler (`Shape→Gather` katlama, `Pad(reflect)→Slice+Concat`, `Split→Slice`, skaler `Gather` genişletme ve `inswapper_128` `emap` matrisi koruma).
- **Paralel GPU / ANE Ayrımı** ([detector.py](backend/engine/detector.py), [model_registry.py](backend/core/model_registry.py)): `YuNet` ve `Buffalo-L det_10g` tespit modelleri `CPUAndGPU` üzerinde, swapper modelleri `ALL (ANE)` üzerinde `AllowLowPrecisionAccumulationOnGPU=1` ile paralel çalışır; gereksiz `1k3d68` ve `genderage` yüklenmez.
- **Ters-Afin Poisson Harmanlama** ([color_harmonizer.py](backend/engine/color_harmonizer.py)): Landmark titremesinden bağımsız olarak swapper'ın kendi afin matrisinden üretilen önbellekli eliptik maske ile `cv2.seamlessClone` uygular.

---

## Ölçülen Apple M5 Max Performansı

> [!NOTE]
> Aşağıdaki değerlerin tamamı **Apple M5 Max (64 GB RAM)** üzerinde gerçek test görselleri ve sıcak CoreML oturumlarıyla doğrudan ölçülmüştür.

| Senaryo / Konfigürasyon | Süre / Hız | Not |
| :--- | :---: | :--- |
| `YuNet` (CoreML `CPUAndGPU` + ONNXRuntime) | **2.8 ms** | OpenCV 5.0 `cls_8` uyumsuzluğunu aşan doğrudan çözücü |
| `Restyle` (Canlı `640×360` HTTP `/live/frame`) | **4.01 ms** | Sunucu işleme süresi (`6.18 ms` toplam HTTP gidiş-dönüş) |
| `SimSwap 512 + Buffalo-L (CoreML Opt)` *(2 yüz)* | **124.0 ms/kare** | CoreML optimizasyonu öncesi `145.7 ms` idi (**~%15 hızlanma**) |
| `InSwapper 128 + YuNet (CPUAndGPU)` *(3 yüz)* | **127.3 ms/kare** | Çoklu yüzde `7.9 FPS` |
| `SimSwap 512 + YuNet + Poisson` *(3 yüz)* | **179.4 ms/kare** | Ters-afin Poisson ek maliyeti yüz başına ~`5 ms` |
| Fotoğraf Yüz Değiştirme (`576×1024`) | **672.1 ms** | ArcFace benzerlik skoru `sim=0.712` |

---

## Model Havuzu

<details>
<summary><b>Desteklenen Tüm Yerel Modelleri ve Yetenekleri Görüntüle</b></summary>

| Kategori | Modeller |
| :--- | :--- |
| **Swapper Motorları (8)** | `hyperswap_1a_256`, `hyperswap_1b_256`, `hyperswap_1c_256`, `alphaface_256`, `simswap_512`, `ghost_1_256`, `uniface_256`, `inswapper_128` |
| **Dedektör & Landmark** | `buffalo_l` (`SCRFD` + `ArcFace` + `2d106`), `yunet_2023_mar.onnx`, `2dfan4`, `peppa_wutz`, `fan_68_5` |
| **Oklüzyon & Maskeleme** | `xseg_1`, `xseg_2`, `xseg_3` (tekil + Ensemble), `bisenet_resnet_34`, `bisenet_resnet_18`, `sam2.1_hiera_small` (MPS) |
| **FFHQ Restorasyon (6)** | `codeformer`, `restoreformer_pp`, `gpen_bfr_1024`, `gpen_bfr_512`, `gfpgan_1.4`, `KEEP` (Video-Aware MPS) |
| **Yaratıcı & Dudak Senkronu** | `fran.onnx` (Yaş), `LivePortrait` (İfade), `MuseTalk v1.5` / `LatentSync 1.5` (isteğe bağlı indirme) |

</details>

<details>
<summary><b>API Uç Noktaları (Port 8795)</b></summary>

- `GET /health` • `GET /models` • `POST /models/download`
- `POST /analyze-video` • `POST /analyze-image` • `POST /preview-frame` • `POST /swap-photo`
- `POST /jobs/start` • `GET /jobs/{job_id}` • `POST /jobs/{job_id}/cancel`
- Canlı Kamera API: `GET /live/presets` • `GET/POST /live/config` • `GET/POST/DELETE /live/references` • `POST /live/frame` • `GET /live/ws` • `GET /live/stream.mjpg`

</details>

---

## Derleme ve Kurulum

### Hazır Kurulum (Önerilen)
[v1.1.0 Releases](https://github.com/engozg/faceforge-studio/releases/latest) sayfasından **`FaceForge-Studio-v1.1.0-macOS-arm64.dmg`** veya **`.zip`** dosyasını indirin.

### Kaynaktan Derleme
> [!TIP]
> `FaceForgeStudio` yerel SwiftPM bağımlılığı olarak yan klasördeki [`../LiveSwapStudio`](https://github.com/engozg/liveswap-studio) paketini kullanır; modeller kopyalanmadan paylaşımlı dizinlerden okunur (`scripts/setup_phase0.sh` ile FFmpeg/KEEP ortamı hazırlanabilir).

```bash
# 1. Her iki depoyu yan yana klonlayın
git clone https://github.com/engozg/liveswap-studio.git LiveSwapStudio
git clone https://github.com/engozg/faceforge-studio.git FaceForgeStudio

# 2. Tüm Python + Swift testlerini çalıştırın ve /Applications/FaceForge Studio.app kurun
cd FaceForgeStudio
./build_app.sh
```

**Doğrulanan Test Kapsamı:**
- Python Birim & Boru Hattı Testleri (`tests/test_backend_pipeline.py` + `tests/test_live_backend.py`): **13/13 geçti**
- Swift Çekirdek, Arayüz & 6-Dil Yerelleştirme Testleri (`Tests/FaceForgeStudioTests/StudioCoreTests.swift`): **8/8 geçti**
- Kod İmzalama: `codesign --verify --deep --strict` ve `plutil -lint` doğrulandı (`65 MB` uygulama paketi).
