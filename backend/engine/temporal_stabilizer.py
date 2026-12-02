"""One-Euro Filter tabanlı kareler arası zamansal kutu ve landmark stabilizatörü."""

import math
from typing import Dict, Optional, Tuple

import numpy as np


class _LowPassFilter:
    def __init__(self, initial: Optional[np.ndarray] = None) -> None:
        self._hat: Optional[np.ndarray] = None if initial is None else initial.copy()

    def filter(self, value: np.ndarray, alpha: float) -> np.ndarray:
        if self._hat is None:
            self._hat = value.copy()
        else:
            self._hat = alpha * value + (1.0 - alpha) * self._hat
        return self._hat.copy()


class OneEuroArrayFilter:
    """Vektör dizileri (ör. (4,) bbox veya (5, 2) kps) için adaptif One-Euro süzgeci."""

    def __init__(self, freq: float = 30.0, min_cutoff: float = 1.6, beta: float = 0.04, d_cutoff: float = 1.0) -> None:
        self.freq = max(1.0, float(freq))
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_filter = _LowPassFilter()
        self._dx_filter = _LowPassFilter()
        self._last_x: Optional[np.ndarray] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def __call__(self, value: np.ndarray, dt: Optional[float] = None) -> np.ndarray:
        step = dt if (dt is not None and dt > 0) else (1.0 / self.freq)
        arr = np.asarray(value, dtype=np.float32)

        if self._last_x is None:
            d_val = np.zeros_like(arr)
        else:
            d_val = (arr - self._last_x) / step
        self._last_x = arr.copy()

        alpha_d = self._alpha(self.d_cutoff, step)
        edx = self._dx_filter.filter(d_val, alpha_d)

        speed = float(np.mean(np.abs(edx)))
        cutoff = self.min_cutoff + self.beta * speed
        alpha_x = self._alpha(cutoff, step)
        return self._x_filter.filter(arr, alpha_x)


class TemporalFaceStabilizer:
    """Her takip edilen kişi (track_id) için bbox ve kps_5 koordinatlarını yumuşatır."""

    def __init__(self, fps: float = 30.0, min_cutoff: float = 1.6, beta: float = 0.04) -> None:
        self.fps = fps
        self.min_cutoff = min_cutoff
        self.beta = beta
        self._kps_filters: Dict[str, OneEuroArrayFilter] = {}
        self._bbox_filters: Dict[str, OneEuroArrayFilter] = {}

    def reset(self) -> None:
        self._kps_filters.clear()
        self._bbox_filters.clear()

    def smooth(
        self,
        track_id: str,
        bbox: np.ndarray,
        kps_5: np.ndarray,
        dt: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if track_id not in self._bbox_filters:
            self._bbox_filters[track_id] = OneEuroArrayFilter(self.fps, self.min_cutoff, self.beta)
            self._kps_filters[track_id] = OneEuroArrayFilter(self.fps, self.min_cutoff, self.beta)

        smooth_bbox = self._bbox_filters[track_id](bbox, dt=dt)
        smooth_kps = self._kps_filters[track_id](kps_5, dt=dt)
        return smooth_bbox, smooth_kps

