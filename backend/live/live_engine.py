"""Düşük gecikmeli gerçek zamanlı yüz değiştirme, stil transferi ve ikili akış motoru."""

from collections import deque
from dataclasses import asdict, dataclass, field
import logging
import struct
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.engine.identity_embedder import SourceIdentity, blend_source_identities
from backend.engine.temporal_stabilizer import TemporalFaceStabilizer
from backend.live.restyle_engine import LocalRestyleEngine
from backend.video.stream_pipeline import FaceSwapPipeline, SwapPipelineConfig

logger = logging.getLogger("FaceForge.LiveEngine")

REQ_MAGIC = b"LSF1"
REQ_HEADER_FMT = "<4sIII"
REQ_HEADER_SIZE = struct.calcsize(REQ_HEADER_FMT)  # 16 byte

RESP_MAGIC = b"LSR1"
RESP_HEADER_FMT = "<4sIIIfIf"
RESP_HEADER_SIZE = struct.calcsize(RESP_HEADER_FMT)  # 28 byte


LIVE_PERFORMANCE_PRESETS: List[dict] = [
    {
        "id": "fast",
        "name": "Ultra Hızlı (30+ FPS)",
        "description": "InSwapper 128 + YuNet + BiSeNet-18 • En düşük gecikme",
        "swapper_model": "inswapper_128",
        "detector_backend": "yunet",
        "pixel_boost": "1x",
        "use_landmarker_68": False,
        "use_xseg": False,
        "use_bisenet": True,
        "bisenet_model": "bisenet_18",
        "restorer_model": "none",
    },
    {
        "id": "balanced",
        "name": "Dengeli Canlı (Önerilen)",
        "description": "SimSwap 512 + YuNet + BiSeNet-18 + Cilt LAB",
        "swapper_model": "simswap_512",
        "detector_backend": "yunet",
        "pixel_boost": "1x",
        "use_landmarker_68": False,
        "use_xseg": False,
        "use_bisenet": True,
        "bisenet_model": "bisenet_18",
        "restorer_model": "none",
    },
    {
        "id": "quality",
        "name": "Yüksek Kalite",
        "description": "HyperSwap 1A + Buffalo-L + 68 Landmark + XSeg v1",
        "swapper_model": "hyperswap_1a_256",
        "detector_backend": "buffalo_l",
        "pixel_boost": "1x",
        "use_landmarker_68": True,
        "use_xseg": True,
        "xseg_mode": "xseg_1",
        "use_bisenet": True,
        "bisenet_model": "bisenet_34",
        "restorer_model": "none",
    },
]


@dataclass
class LiveSessionConfig:
    face_swap_enabled: bool = True
    preset: str = "balanced"
    swapper_model: str = "simswap_512"
    detector_backend: str = "yunet"
    pixel_boost: str = "1x"
    use_landmarker_68: bool = False
    det_thresh: float = 0.45
    identity_strength: float = 0.55
    use_xseg: bool = False
    xseg_mode: str = "xseg_1"
    use_bisenet: bool = True
    bisenet_model: str = "bisenet_18"
    preserve_glasses: bool = True
    preserve_eyes: bool = False
    preserve_mouth: bool = False
    mask_feather: float = 0.30
    mask_padding: int = 4
    use_lab_color: bool = True
    lab_color_strength: float = 0.35
    use_poisson_blend: bool = False
    sharpen_amount: float = 0.15
    use_temporal_smoothing: bool = True
    restorer_model: str = "none"
    restorer_blend: float = 0.65
    swap_all_faces: bool = False
    restyle_preset: str = "none"
    restyle_intensity: float = 0.75
    mirror_output: bool = False
    source_image_paths: List[str] = field(default_factory=list)


def pack_live_request(payload: bytes, flags: int = 0, width: int = 0, height: int = 0) -> bytes:
    """LSF1 ikili istek paketini oluşturur (flags: 0=JPEG, 1=BGRA)."""
    return struct.pack(REQ_HEADER_FMT, REQ_MAGIC, flags, width, height) + payload


def unpack_live_request(packet: bytes) -> Tuple[int, int, int, bytes]:
    """LSF1 ikili istek paketini çözer ve (flags, width, height, payload) döndürür."""
    if len(packet) < REQ_HEADER_SIZE:
        raise ValueError("Canlı kare paketi başlığı eksik.")
    magic, flags, width, height = struct.unpack(REQ_HEADER_FMT, packet[:REQ_HEADER_SIZE])
    if magic != REQ_MAGIC:
        raise ValueError("Geçersiz canlı kare paket imzası (LSF1 bekleniyordu).")
    return flags, width, height, packet[REQ_HEADER_SIZE:]


def pack_live_response(
    jpeg_bytes: bytes,
    width: int,
    height: int,
    elapsed_ms: float,
    swapped_faces: int,
    fps: float,
    flags: int = 0,
) -> bytes:
    """LSR1 ikili yanıt paketini oluşturur."""
    header = struct.pack(
        RESP_HEADER_FMT,
        RESP_MAGIC,
        flags,
        width,
        height,
        float(elapsed_ms),
        int(swapped_faces),
        float(fps),
    )
    return header + jpeg_bytes


def unpack_live_response(packet: bytes) -> Tuple[dict, bytes]:
    """LSR1 ikili yanıt paketini çözer."""
    if len(packet) < RESP_HEADER_SIZE:
        raise ValueError("Canlı yanıt paketi eksik.")
    magic, flags, width, height, elapsed_ms, swapped_faces, fps = struct.unpack(
        RESP_HEADER_FMT, packet[:RESP_HEADER_SIZE]
    )
    if magic != RESP_MAGIC:
        raise ValueError("Geçersiz canlı yanıt paket imzası (LSR1 bekleniyordu).")
    meta = {
        "flags": flags,
        "width": width,
        "height": height,
        "elapsed_ms": float(elapsed_ms),
        "swapped_faces": int(swapped_faces),
        "fps": float(fps),
    }
    return meta, packet[RESP_HEADER_SIZE:]


class LiveRealtimeEngine:
    """Gerçek zamanlı webcam karelerini CoreML + Restyle boru hattından geçirir ve OBS MJPEG tamponunu besler."""

    def __init__(self, pipeline: FaceSwapPipeline) -> None:
        self.pipeline = pipeline
        self.restyle = LocalRestyleEngine()
        self.stabilizer = TemporalFaceStabilizer(fps=30.0, min_cutoff=1.8, beta=0.05)

        self._lock = threading.RLock()
        self._frame_condition = threading.Condition(self._lock)
        self._config = LiveSessionConfig()
        self._source_identity: Optional[SourceIdentity] = None
        self._loaded_detector_backend: str = self._config.detector_backend
        self._identity_cache: Dict[str, SourceIdentity] = {}
        self._last_frame_time: Optional[float] = None
        self._frame_times: deque = deque(maxlen=24)

        self._frames_processed: int = 0
        self._last_elapsed_ms: float = 0.0
        self._last_swapped_faces: int = 0
        self._fps: float = 0.0
        self._last_width: int = 0
        self._last_height: int = 0

        self._latest_ai_jpeg: Optional[bytes] = None
        self._latest_raw_jpeg: Optional[bytes] = None
        self._latest_split_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0

    def get_config_dict(self) -> dict:
        with self._lock:
            return asdict(self._config)

    def get_stats_dict(self) -> dict:
        with self._lock:
            return {
                "frames_processed": self._frames_processed,
                "elapsed_ms": round(self._last_elapsed_ms, 2),
                "fps": round(self._fps, 2),
                "swapped_faces": self._last_swapped_faces,
                "width": self._last_width,
                "height": self._last_height,
                "has_source_identity": self._source_identity is not None,
                "face_swap_enabled": self._config.face_swap_enabled,
                "swapper_model": self._config.swapper_model,
                "restyle_preset": self._config.restyle_preset,
                "frame_seq": self._frame_seq,
            }

    def update_config(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("Ayar verisi JSON nesnesi olmalıdır.")

        with self._lock:
            cfg = self._config
            for key in (
                "face_swap_enabled",
                "preset",
                "swapper_model",
                "detector_backend",
                "pixel_boost",
                "use_landmarker_68",
                "det_thresh",
                "identity_strength",
                "use_xseg",
                "xseg_mode",
                "use_bisenet",
                "bisenet_model",
                "preserve_glasses",
                "preserve_eyes",
                "preserve_mouth",
                "mask_feather",
                "mask_padding",
                "use_lab_color",
                "lab_color_strength",
                "use_poisson_blend",
                "sharpen_amount",
                "use_temporal_smoothing",
                "restorer_model",
                "restorer_blend",
                "swap_all_faces",
                "restyle_preset",
                "restyle_intensity",
                "mirror_output",
            ):
                if key in payload and payload[key] is not None:
                    setattr(cfg, key, payload[key])

            if "source_image_paths" in payload or (
                cfg.source_image_paths
                and (self._source_identity is None or cfg.detector_backend != self._loaded_detector_backend)
            ):
                paths = (
                    [str(p) for p in (payload.get("source_image_paths") or []) if str(p).strip()]
                    if "source_image_paths" in payload
                    else list(cfg.source_image_paths)
                )
                needs_reload = (
                    paths != cfg.source_image_paths
                    or (bool(paths) and self._source_identity is None)
                    or (bool(paths) and cfg.detector_backend != self._loaded_detector_backend)
                )
                if needs_reload:
                    if not paths:
                        cfg.source_image_paths = []
                        self._source_identity = None
                    else:
                        cache_key = f"{cfg.detector_backend}::" + "|".join(paths)
                        if cache_key not in self._identity_cache:
                            self._identity_cache[cache_key] = blend_source_identities(
                                paths,
                                detector=self.pipeline.detector,
                                detector_backend=cfg.detector_backend,
                            )
                        self._source_identity = self._identity_cache[cache_key]
                        self._loaded_detector_backend = cfg.detector_backend
                        cfg.source_image_paths = paths
                        self.stabilizer.reset()

            return asdict(cfg)

    def _to_pipeline_config(self, cfg: LiveSessionConfig) -> SwapPipelineConfig:
        return SwapPipelineConfig(
            swapper_model=cfg.swapper_model,
            pixel_boost=cfg.pixel_boost,
            detector_backend=cfg.detector_backend,
            use_landmarker_68=bool(cfg.use_landmarker_68),
            det_thresh=float(cfg.det_thresh),
            restorer_model=cfg.restorer_model,
            restorer_blend=float(cfg.restorer_blend),
            codeformer_weight=0.70,
            identity_strength=float(cfg.identity_strength),
            use_xseg=bool(cfg.use_xseg),
            xseg_mode=cfg.xseg_mode,
            use_bisenet=bool(cfg.use_bisenet),
            bisenet_model=cfg.bisenet_model,
            use_sam2=False,
            preserve_glasses=bool(cfg.preserve_glasses),
            preserve_eyes=bool(cfg.preserve_eyes),
            preserve_mouth=bool(cfg.preserve_mouth),
            area_mask_mode="full",
            mask_feather=float(cfg.mask_feather),
            mask_padding=int(cfg.mask_padding),
            use_lab_color=bool(cfg.use_lab_color),
            lab_color_strength=float(cfg.lab_color_strength),
            use_poisson_blend=bool(cfg.use_poisson_blend),
            sharpen_amount=float(cfg.sharpen_amount),
            use_temporal_smoothing=bool(cfg.use_temporal_smoothing),
            age_delta=0,
            expression_restore=0.0,
            similarity_threshold=0.40,
            swap_unmapped_largest=True,
            video_encoder="h264_videotoolbox",
        )

    def decode_incoming_frame(self, flags: int, width: int, height: int, payload: bytes) -> np.ndarray:
        if flags == 1:
            if width <= 0 or height <= 0:
                raise ValueError("Ham BGRA kare için geçerli genişlik ve yükseklik gereklidir.")
            expected = width * height * 4
            if len(payload) < expected:
                raise ValueError(f"Eksik BGRA kare verisi: beklenen {expected}, gelen {len(payload)}.")
            bgra = np.frombuffer(payload[:expected], dtype=np.uint8).reshape((height, width, 4))
            return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)

        arr = np.frombuffer(payload, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Gelen JPEG/PNG kare çözümlenemedi.")
        return frame

    def process_live_bgr(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, dict]:
        t0 = time.perf_counter()
        with self._lock:
            cfg = LiveSessionConfig(**asdict(self._config))
            src_identity = self._source_identity

        raw_frame = cv2.flip(frame_bgr, 1) if cfg.mirror_output else frame_bgr
        out_frame = raw_frame
        swapped_faces = 0

        dt = None
        if self._last_frame_time is not None:
            dt = max(1e-3, min(0.25, t0 - self._last_frame_time))
        self._last_frame_time = t0

        if cfg.face_swap_enabled and src_identity is not None:
            pipe_cfg = self._to_pipeline_config(cfg)
            out_frame, swapped_faces = self.pipeline.process_frame(
                raw_frame,
                config=pipe_cfg,
                mappings=[],
                default_source=src_identity,
                stabilizer=self.stabilizer if cfg.use_temporal_smoothing else None,
                dt=dt,
            )

        if cfg.restyle_preset and cfg.restyle_preset != "none":
            out_frame = self.restyle.apply_style(
                out_frame,
                preset_id=cfg.restyle_preset,
                intensity=float(cfg.restyle_intensity),
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        now = time.perf_counter()

        _, ai_buf = cv2.imencode(".jpg", out_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        ai_jpeg = ai_buf.tobytes()

        # OBS MJPEG veya Split izleme istendiğinde ham / split tamponlarını güncelle
        _, raw_buf = cv2.imencode(".jpg", raw_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        split_img = out_frame.copy()
        mid_x = split_img.shape[1] // 2
        if mid_x > 0:
            split_img[:, :mid_x] = raw_frame[:, :mid_x]
            cv2.line(split_img, (mid_x, 0), (mid_x, split_img.shape[0]), (56, 220, 255), 2)
        _, split_buf = cv2.imencode(".jpg", split_img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])

        with self._frame_condition:
            self._frame_times.append(now)
            if len(self._frame_times) >= 2:
                span = self._frame_times[-1] - self._frame_times[0]
                if span > 1e-4:
                    self._fps = (len(self._frame_times) - 1) / span
            self._frames_processed += 1
            self._last_elapsed_ms = elapsed_ms
            self._last_swapped_faces = swapped_faces
            self._last_height, self._last_width = out_frame.shape[:2]
            self._latest_ai_jpeg = ai_jpeg
            self._latest_raw_jpeg = raw_buf.tobytes()
            self._latest_split_jpeg = split_buf.tobytes()
            self._frame_seq += 1
            self._frame_condition.notify_all()

            meta = {
                "width": self._last_width,
                "height": self._last_height,
                "elapsed_ms": round(elapsed_ms, 2),
                "swapped_faces": swapped_faces,
                "fps": round(self._fps, 2),
                "ai_jpeg": ai_jpeg,
            }
        return out_frame, meta

    def get_latest_jpeg(self, mode: str = "ai") -> Tuple[Optional[bytes], int]:
        with self._lock:
            if mode == "raw":
                return self._latest_raw_jpeg, self._frame_seq
            if mode == "split":
                return self._latest_split_jpeg, self._frame_seq
            return self._latest_ai_jpeg, self._frame_seq

    def wait_next_jpeg(self, last_seq: int, mode: str = "ai", timeout: float = 0.5) -> Tuple[Optional[bytes], int]:
        with self._frame_condition:
            if self._frame_seq <= last_seq:
                self._frame_condition.wait(timeout=timeout)
            if mode == "raw":
                return self._latest_raw_jpeg, self._frame_seq
            if mode == "split":
                return self._latest_split_jpeg, self._frame_seq
            return self._latest_ai_jpeg, self._frame_seq
