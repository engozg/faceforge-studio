# FaceForge Studio

Apple Silicon (M serisi, CoreML + MPS + VideoToolbox) için %100 yerel, çevrimdışı çalışan native macOS (**Swift / AppKit** + **Python 3.13 Singleton Warm Engine**) video, fotoğraf ve canlı kamera yüz değiştirme stüdyosu.

## Öne Çıkan Özellikler

- **Üçlü Çalışma Modu**: `🎬 Video Modu`, `📸 Fotoğraf Modu` ve paylaşılabilir `LiveSwapCore` tabanlı `📷 Canlı Kamera` sekmesi.
- **Çoklu Yüz Değiştirme Motorları**: `HyperSwap 1A/1B/1C (256)`, `AlphaFace (256)`, `SimSwap (512)`, `Ghost 1 (256)`, `UniFace (256)`, `InSwapper (128)` + `Pixel Boost` (`512×512`, `768×768`, `1024×1024`).
- **CoreML Grafik Optimizasyonu & GPU/ANE Ayrımı**: `Shape -> Gather` katlama, `Pad(reflect) -> Slice+Concat`, `Split -> Slice`, skaler `Gather` genişletme ve `CPUAndGPU` (tespit) + `ALL/ANE` (swap) paralel çalışması.
- **Hassas Maskeleme & Renk**: `YuNet` (ONNXRuntime CoreML) & `Buffalo-L`, `68→5` hassas landmark (`2dfan4` / `peppa_wutz`), `XSeg (1/2/3 + Ensemble)`, `BiSeNet (18/34)`, `SAM 2.1`, gözlük/göz/ağız koruma, cilt-odaklı LAB renk uyumu, ters-afin `Poisson Harmanlama` ve `One-Euro` zamansal stabilizasyon.
- **2. Aşama FFHQ 512/1024 Restorasyon & Ek Modüller**: `CodeFormer`, `RestoreFormer++`, `GPEN-BFR-512/1024`, `KEEP (Video-Aware MPS)`, `GFPGAN v1.4`, `FRAN` yaş değiştirme ve `LivePortrait` ifade aktarımı.
- **Sıfır-Disk Video Akışı**: Geçici PNG yazmadan bellek içi boru hattı, `h264_videotoolbox` / `hevc_videotoolbox` donanım kodlama ve kayıpsız ses aktarımı.

## Derleme ve Kurulum

> **Not:** Modeller paylaşımlı havuzlardan (`/Users/.../ComfyUI-Shared/models` ve `FS001/facefusion/.assets/models`) okunur; statik arm64 `bin/ffmpeg` ve isteğe bağlı `vendor/KEEP` çalışma ortamında hazırlanır (`scripts/setup_phase0.sh`).

```bash
# LiveSwapStudio yerel SwiftPM bağımlılığı ../LiveSwapStudio konumunda olmalıdır
./build_app.sh
```

`.app` paketi `/Applications/FaceForge Studio.app` konumuna kurulur; `.dmg` ve `.zip` paketleri `build/` altında üretilir.
