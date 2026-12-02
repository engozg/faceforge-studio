"""%100 yerel, düşük gecikmeli gerçek zamanlı stil transferi (Restyle) motoru."""

from dataclasses import asdict, dataclass
from typing import Dict, List

import cv2
import numpy as np


@dataclass(frozen=True)
class RestylePresetInfo:
    id: str
    name: str
    description: str


RESTYLE_PRESETS: List[RestylePresetInfo] = [
    RestylePresetInfo("none", "Kapalı (Doğal)", "Stil filtresi olmadan orijinal görüntü"),
    RestylePresetInfo("cinematic", "Sinematik • Teal & Orange", "Yüksek kontrastlı sinema renk ayrımı ve hafif vinyet"),
    RestylePresetInfo("anime", "Anime / Çizgi Film", "Kenar koruyucu yumuşatma ve mürekkep çizgisi"),
    RestylePresetInfo("cyberpunk", "Neon Cyberpunk", "Camgöbeği gölgeler, macenta vurgular ve neon parlama"),
    RestylePresetInfo("noir", "Film Noir (Siyah-Beyaz)", "Dramatik monokrom kontrast ve ince film vinyeti"),
    RestylePresetInfo("oil_paint", "Yağlı Boya", "Sanatsal fırça dokusu ve yumuşak renk geçişleri"),
    RestylePresetInfo("studio_portrait", "Stüdyo Portre", "Yumuşak cilt dokusu, sıcak ışık dengesi ve netlik"),
    RestylePresetInfo("vintage_35mm", "35mm Retro Film", "Yükseltilmiş siyahlar, sıcak vurgular ve soğuk gölgeler"),
    RestylePresetInfo("sketch", "Karakalem Eskiz", "Yüksek ayrıntılı çizim ve tonlama efekti"),
]


class LocalRestyleEngine:
    """Bulut API olmadan yalnızca OpenCV / NumPy ile gerçek zamanlı kare stilize eder."""

    def __init__(self) -> None:
        self._vignette_cache: Dict[tuple, np.ndarray] = {}
        self._lut_warm_s = self._build_curve_lut([0, 64, 128, 192, 255], [0, 52, 132, 208, 255])
        self._lut_cool_s = self._build_curve_lut([0, 64, 128, 192, 255], [14, 72, 124, 184, 244])
        self._lut_vintage_fade = self._build_curve_lut([0, 64, 128, 192, 255], [18, 72, 134, 196, 244])

    @staticmethod
    def _build_curve_lut(xs: List[int], ys: List[int]) -> np.ndarray:
        xp = np.asarray(xs, dtype=np.float32)
        yp = np.asarray(ys, dtype=np.float32)
        grid = np.arange(256, dtype=np.float32)
        lut = np.clip(np.interp(grid, xp, yp), 0, 255).astype(np.uint8)
        return lut

    def _get_vignette(self, height: int, width: int, strength: float = 0.35) -> np.ndarray:
        key = (height, width, round(strength, 2))
        cached = self._vignette_cache.get(key)
        if cached is not None:
            return cached
        y = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
        x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
        dist2 = x * x + y * y
        mask = np.clip(1.0 - strength * dist2, 0.35, 1.0)[..., None].astype(np.float32)
        if len(self._vignette_cache) > 12:
            self._vignette_cache.clear()
        self._vignette_cache[key] = mask
        return mask

    @staticmethod
    def list_presets() -> List[dict]:
        return [asdict(item) for item in RESTYLE_PRESETS]

    def apply_style(self, frame_bgr: np.ndarray, preset_id: str, intensity: float = 0.75) -> np.ndarray:
        """Verilen BGR kareye seçili yerel stili [0.0..1.0] yoğunlukla uygular."""
        if frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr
        alpha = float(np.clip(intensity, 0.0, 1.0))
        if not preset_id or preset_id == "none" or alpha <= 0.01:
            return frame_bgr

        fn = {
            "cinematic": self._style_cinematic,
            "anime": self._style_anime,
            "cyberpunk": self._style_cyberpunk,
            "noir": self._style_noir,
            "oil_paint": self._style_oil_paint,
            "studio_portrait": self._style_studio_portrait,
            "vintage_35mm": self._style_vintage_35mm,
            "sketch": self._style_sketch,
        }.get(preset_id)

        if fn is None:
            return frame_bgr

        styled = fn(frame_bgr)
        if alpha >= 0.99:
            return styled
        return cv2.addWeighted(styled, alpha, frame_bgr, 1.0 - alpha, 0.0)

    def _style_cinematic(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        b, g, r = cv2.split(bgr)
        b = cv2.LUT(b, self._lut_cool_s)
        g = cv2.LUT(g, self._lut_warm_s)
        r = cv2.LUT(r, self._lut_warm_s)
        merged = cv2.merge((b, g, r)).astype(np.float32)
        luma = (0.114 * merged[..., 0] + 0.587 * merged[..., 1] + 0.299 * merged[..., 2]) / 255.0
        teal_mask = np.clip(1.0 - luma * 1.4, 0.0, 1.0)[..., None]
        warm_mask = np.clip((luma - 0.35) * 1.4, 0.0, 1.0)[..., None]
        merged[..., 0] += teal_mask[..., 0] * 18.0 - warm_mask[..., 0] * 10.0
        merged[..., 1] += teal_mask[..., 0] * 6.0
        merged[..., 2] += warm_mask[..., 0] * 18.0 - teal_mask[..., 0] * 8.0
        merged *= self._get_vignette(h, w, strength=0.34)
        return np.clip(merged, 0, 255).astype(np.uint8)

    def _style_anime(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        scale = 0.5 if max(h, w) > 640 else 1.0
        small = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
        smooth = cv2.bilateralFilter(small, d=7, sigmaColor=55, sigmaSpace=55)
        if scale < 1.0:
            smooth = cv2.resize(smooth, (w, h), interpolation=cv2.INTER_LINEAR)
        # Renk kuantizasyonu ve hafif doygunluk artışı
        quant = ((smooth // 24) * 24 + 12).astype(np.uint8)
        hsv = cv2.cvtColor(quant, cv2.COLOR_BGR2HSV)
        hsv[..., 1] = np.clip(hsv[..., 1].astype(np.int32) + 28, 0, 255).astype(np.uint8)
        vivid = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 6)
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        return cv2.bitwise_and(vivid, edges_bgr)

    def _style_cyberpunk(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        f = bgr.astype(np.float32) / 255.0
        luma = 0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2]
        # Gölgeler camgöbeği, vurgular neon macenta/mor
        out = np.empty_like(f)
        out[..., 0] = np.clip(f[..., 0] * 1.25 + (1.0 - luma) * 0.22 + luma * 0.18, 0.0, 1.0)
        out[..., 1] = np.clip(f[..., 1] * 0.92 + (1.0 - luma) * 0.14, 0.0, 1.0)
        out[..., 2] = np.clip(f[..., 2] * 1.15 + luma * 0.26, 0.0, 1.0)
        # Hızlı parlama (bloom)
        glow_src = cv2.resize(out, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        glow_src = cv2.GaussianBlur(glow_src, (9, 9), 0)
        glow = cv2.resize(glow_src, (w, h), interpolation=cv2.INTER_LINEAR)
        combined = np.clip(out * 0.88 + glow * 0.28, 0.0, 1.0)
        combined *= self._get_vignette(h, w, strength=0.38)
        return np.clip(combined * 255.0, 0, 255).astype(np.uint8)

    def _style_noir(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        contrasted = clahe.apply(gray).astype(np.float32)
        contrasted = ((contrasted - 128.0) * 1.18 + 126.0)
        vignette = self._get_vignette(h, w, strength=0.45)[..., 0]
        contrasted = np.clip(contrasted * vignette, 0, 255).astype(np.uint8)
        return cv2.cvtColor(contrasted, cv2.COLOR_GRAY2BGR)

    def _style_oil_paint(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        scale = 0.65 if max(h, w) > 720 else 1.0
        small = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
        styled = cv2.stylization(small, sigma_s=45, sigma_r=0.42)
        if scale < 1.0:
            styled = cv2.resize(styled, (w, h), interpolation=cv2.INTER_LINEAR)
        return styled

    def _style_studio_portrait(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        smooth = cv2.bilateralFilter(bgr, d=5, sigmaColor=36, sigmaSpace=36)
        blur = cv2.GaussianBlur(smooth, (0, 0), sigmaX=1.2)
        crisp = cv2.addWeighted(smooth, 1.18, blur, -0.18, 0)
        f = crisp.astype(np.float32)
        # Hafif sıcak stüdyo key-light dokunuşu
        f[..., 2] = np.clip(f[..., 2] * 1.04 + 3.0, 0, 255)
        f[..., 0] = np.clip(f[..., 0] * 0.97, 0, 255)
        f *= self._get_vignette(h, w, strength=0.20)
        return np.clip(f, 0, 255).astype(np.uint8)

    def _style_vintage_35mm(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        b, g, r = cv2.split(bgr)
        b = cv2.LUT(b, self._lut_vintage_fade)
        g = cv2.LUT(g, self._lut_vintage_fade)
        r = cv2.LUT(r, self._lut_vintage_fade)
        f = cv2.merge((b, g, r)).astype(np.float32)
        f[..., 0] = np.clip(f[..., 0] * 0.93 + 8.0, 0, 255)
        f[..., 1] = np.clip(f[..., 1] * 1.01 + 4.0, 0, 255)
        f[..., 2] = np.clip(f[..., 2] * 1.06 + 6.0, 0, 255)
        f *= self._get_vignette(h, w, strength=0.36)
        return np.clip(f, 0, 255).astype(np.uint8)

    def _style_sketch(self, bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        inv = 255 - gray
        blur = cv2.GaussianBlur(inv, (21, 21), 0)
        dodge = cv2.divide(gray, 255 - blur, scale=256.0)
        return cv2.cvtColor(np.clip(dodge, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
