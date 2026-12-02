"""Sıfır disk yazmalı (PNG'siz) video/kare işleme boru hattı + VideoToolbox donanım kodlama."""

from dataclasses import dataclass, field
import logging
from pathlib import Path
import subprocess
import time
from typing import Callable, Dict, List, Optional, Tuple

from backend.core.env_guard import install_dylib_import_guard, resolve_ffmpeg_executable
install_dylib_import_guard()

import cv2
import numpy as np

from backend.core.model_registry import SingletonModelManager
from backend.engine.color_harmonizer import (
    apply_affine_poisson_blend,
    apply_unsharp_mask,
    harmonize_lab_color,
)
from backend.engine.detector import DetectedFace, FaceDetectorEngine
from backend.engine.face_clustering import _load_image_bgr
from backend.engine.face_helper import paste_back, transform_points
from backend.engine.identity_embedder import SourceIdentity, blend_source_identities, cosine_similarity
from backend.engine.occlusion_masker import OcclusionMaskEngine
from backend.engine.restorer import FaceRestorerEngine
from backend.engine.swapper import FaceSwapperEngine
from backend.engine.temporal_stabilizer import TemporalFaceStabilizer
from backend.modules.creative_modules import CreativeFaceModules

logger = logging.getLogger("FaceForge.StreamPipeline")


@dataclass
class PersonMappingConfig:
    centroid: np.ndarray
    source_identity: SourceIdentity
    label: str = "Kişi"


@dataclass
class SwapPipelineConfig:
    swapper_model: str = "hyperswap_1a_256"
    pixel_boost: str = "512x512"
    detector_backend: str = "buffalo_l"
    use_landmarker_68: bool = True
    det_thresh: float = 0.45
    restorer_model: str = "codeformer"  # none | codeformer | gpen_bfr_1024 | restoreformer_pp | gpen_bfr_512 | gfpgan_1.4 | keep_video
    restorer_blend: float = 0.80
    codeformer_weight: float = 0.70
    identity_strength: float = 0.50
    use_xseg: bool = True
    xseg_mode: str = "ensemble"  # none | xseg_1 | xseg_2 | xseg_3 | ensemble
    use_bisenet: bool = True
    bisenet_model: str = "bisenet_34"  # bisenet_34 | bisenet_18
    use_sam2: bool = False
    preserve_glasses: bool = True
    preserve_eyes: bool = False
    preserve_mouth: bool = False
    area_mask_mode: str = "full"  # full | upper_face | lower_face | mouth_only
    mask_feather: float = 0.30
    mask_padding: int = 4
    use_lab_color: bool = True
    lab_color_strength: float = 0.35
    use_poisson_blend: bool = False
    sharpen_amount: float = 0.15
    use_temporal_smoothing: bool = True
    age_delta: int = 0
    expression_restore: float = 0.0
    similarity_threshold: float = 0.40
    swap_unmapped_largest: bool = True
    video_encoder: str = "h264_videotoolbox"


class FaceSwapPipeline:
    """Tüm Faz 1–3 bileşenlerini bellek içinde (sıfır geçici PNG) birleştiren sıcak boru hattı."""

    def __init__(self, model_manager: Optional[SingletonModelManager] = None) -> None:
        self.manager = model_manager or SingletonModelManager.shared()
        self.detector = FaceDetectorEngine(self.manager)
        self.swapper = FaceSwapperEngine(self.manager)
        self.masker = OcclusionMaskEngine(self.manager)
        self.restorer = FaceRestorerEngine(self.manager)
        self.creative = CreativeFaceModules(self.manager)

    def _select_source_for_face(
        self,
        face: DetectedFace,
        mappings: List[PersonMappingConfig],
        default_source: Optional[SourceIdentity],
        similarity_threshold: float,
        swap_unmapped: bool,
    ) -> Optional[Tuple[str, SourceIdentity]]:
        if mappings:
            best_idx = -1
            best_sim = -1.0
            for idx, m in enumerate(mappings):
                sim = cosine_similarity(face.normed_embedding, m.centroid)
                if sim > best_sim:
                    best_sim = sim
                    best_idx = idx
            if best_idx >= 0 and best_sim >= similarity_threshold:
                return f"person_{best_idx}", mappings[best_idx].source_identity
            if not swap_unmapped:
                return None

        if default_source is not None:
            return "default_0", default_source
        return None

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        config: SwapPipelineConfig,
        mappings: List[PersonMappingConfig],
        default_source: Optional[SourceIdentity],
        stabilizer: Optional[TemporalFaceStabilizer] = None,
        dt: Optional[float] = None,
    ) -> Tuple[np.ndarray, int]:
        """Tek kareyi sıfır disk G/Ç ile bellek içinde işler ve (çıktı_kare, değiştirilen_yüz_sayısı) döndürür."""
        faces = self.detector.detect_faces(
            frame_bgr,
            backend=config.detector_backend,
            sort_by_area=True,
            use_landmarker_68=config.use_landmarker_68,
            det_thresh=config.det_thresh,
        )
        if not faces:
            return frame_bgr, 0

        working_frame = frame_bgr.copy()
        swapped_count = 0
        pad = max(0, min(40, int(config.mask_padding)))

        for face_idx, face in enumerate(faces):
            match = self._select_source_for_face(
                face=face,
                mappings=mappings,
                default_source=default_source,
                similarity_threshold=config.similarity_threshold,
                swap_unmapped=config.swap_unmapped_largest and face_idx == 0,
            )
            if match is None:
                continue

            track_id, src_identity = match
            kps_5 = face.kps_5
            if stabilizer is not None and config.use_temporal_smoothing:
                _, kps_5 = stabilizer.smooth(f"{track_id}", face.bbox, face.kps_5, dt=dt)

            swapped_crop, orig_crop, affine, _ = self.swapper.swap_crop(
                working_frame,
                target_face=face,
                source_identity=src_identity,
                model_id=config.swapper_model,
                identity_strength=config.identity_strength,
                kps_override=kps_5,
                pixel_boost=config.pixel_boost,
            )

            crop_lm68 = None
            if config.area_mask_mode != "full" and face.landmark_68 is not None:
                crop_lm68 = transform_points(face.landmark_68, affine)

            combined_mask, skin_mask = self.masker.build_combined_mask(
                orig_crop_bgr=orig_crop,
                use_xseg=config.use_xseg,
                xseg_mode=config.xseg_mode,
                use_bisenet=config.use_bisenet,
                bisenet_model=config.bisenet_model,
                use_sam2=config.use_sam2,
                preserve_glasses=config.preserve_glasses,
                preserve_eyes=config.preserve_eyes,
                preserve_mouth=config.preserve_mouth,
                area_mask_mode=config.area_mask_mode,
                crop_landmark_68=crop_lm68,
                feather=config.mask_feather,
                mask_padding=(pad, pad, pad, pad),
            )

            if config.use_lab_color:
                swapped_crop = harmonize_lab_color(
                    swapped_crop,
                    orig_crop,
                    combined_mask,
                    strength=config.lab_color_strength,
                    skin_mask=skin_mask,
                )

            if config.sharpen_amount > 0.01:
                swapped_crop = apply_unsharp_mask(swapped_crop, amount=config.sharpen_amount)

            working_frame = paste_back(working_frame, swapped_crop, combined_mask, affine)

            if config.use_poisson_blend:
                working_frame = apply_affine_poisson_blend(
                    working_frame,
                    frame_bgr,
                    affine,
                    swapped_crop.shape[:2],
                )

            # 2. Aşama FFHQ 512/1024 Tam Çözünürlüklü Restorasyon (256px küçültmesi yapmadan)
            if config.restorer_model not in ("none", "", None):
                working_frame = self.restorer.enhance_face_in_frame(
                    working_frame_bgr=working_frame,
                    target_kps_5=kps_5,
                    restorer_id=config.restorer_model,
                    blend=config.restorer_blend,
                    codeformer_weight=config.codeformer_weight,
                    masker=self.masker,
                    xseg_mode=config.xseg_mode if config.use_xseg else "none",
                    mask_feather=config.mask_feather,
                    track_id=track_id,
                )

            if config.expression_restore > 0.02:
                working_frame = self.creative.restore_expression_liveportrait(
                    swapped_frame_bgr=working_frame,
                    original_frame_bgr=frame_bgr,
                    target_face=face,
                    factor=config.expression_restore,
                )

            if abs(config.age_delta) >= 2:
                working_frame = self.creative.apply_age_modifier(
                    frame_bgr=working_frame,
                    target_face=face,
                    age_delta=config.age_delta,
                )

            swapped_count += 1

        return working_frame, swapped_count

    def preview_video_frame(
        self,
        video_path: str,
        frame_index: int,
        config: SwapPipelineConfig,
        mappings: List[PersonMappingConfig],
        default_source: Optional[SourceIdentity],
    ) -> dict:
        """Önce / Sonra bölünmüş önizleme için seçilen video karesini anlık işler."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Video açılamadı: {video_path}")
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
            clamped_idx = max(0, min(frame_index, max(0, total - 1)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, clamped_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"Video karesi okunamadı (indeks={clamped_idx}).")
        finally:
            cap.release()

        t0 = time.perf_counter()
        result_frame, swapped_count = self.process_frame(
            frame_bgr=frame,
            config=config,
            mappings=mappings,
            default_source=default_source,
            stabilizer=None,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "before_bgr": frame,
            "after_bgr": result_frame,
            "swapped_faces": swapped_count,
            "elapsed_ms": round(elapsed_ms, 2),
            "frame_index": clamped_idx,
        }

    def swap_photo(
        self,
        image_path: str,
        output_path: str,
        config: SwapPipelineConfig,
        mappings: List[PersonMappingConfig],
        default_source: Optional[SourceIdentity],
    ) -> dict:
        """Tam çözünürlüklü tek fotoğraf üzerinde yüz değiştirme yapar ve isteğe bağlı diske kaydeder."""
        frame = _load_image_bgr(image_path)
        h, w = frame.shape[:2]

        # Önceki video işlerinden kalan geçici restorasyon tamponlarını temizle
        self.restorer.clear_buffers()
        t0 = time.perf_counter()
        result_frame, swapped_count = self.process_frame(
            frame_bgr=frame,
            config=config,
            mappings=mappings,
            default_source=default_source,
            stabilizer=None,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        saved_path = ""
        if output_path:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            ext = out_p.suffix.lower()
            params: List[int] = []
            if ext in {".jpg", ".jpeg"}:
                params = [int(cv2.IMWRITE_JPEG_QUALITY), 98]
            elif ext == ".webp":
                params = [int(cv2.IMWRITE_WEBP_QUALITY), 98]
            elif ext not in {".png", ".bmp", ".tif", ".tiff"}:
                out_p = out_p.with_suffix(".png")

            ok = cv2.imwrite(str(out_p), result_frame, params) if params else cv2.imwrite(str(out_p), result_frame)
            if not ok:
                raise RuntimeError(f"Çıktı fotoğrafı kaydedilemedi: {out_p}")
            saved_path = str(out_p)
            logger.info("Fotoğraf yüz değiştirme kaydedildi: %s (%dx%d, %.1f ms)", saved_path, w, h, elapsed_ms)

        return {
            "before_bgr": frame,
            "after_bgr": result_frame,
            "swapped_faces": swapped_count,
            "elapsed_ms": round(elapsed_ms, 2),
            "width": int(w),
            "height": int(h),
            "output_path": saved_path,
        }

    def process_video_stream(
        self,
        video_path: str,
        output_path: str,
        config: SwapPipelineConfig,
        mappings: List[PersonMappingConfig],
        default_source: Optional[SourceIdentity],
        progress_cb: Optional[Callable[[int, int, float], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> dict:
        """Diskte sıfır geçici PNG üreterek doğrudan FFmpeg VideoToolbox boru hattına yazar."""
        ffmpeg_exe = resolve_ffmpeg_executable()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Video dosyası açılamadı: {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0 or fps > 240:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Çift sayıda boyut zorunluluğu (H.264 YUV420p uyumluluğu)
        enc_w = width if width % 2 == 0 else width - 1
        enc_h = height if height % 2 == 0 else height - 1

        encoder = config.video_encoder
        cmd = [
            str(ffmpeg_exe),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{enc_w}x{enc_h}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "-",
            "-i",
            video_path,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            encoder,
            "-pix_fmt",
            "yuv420p",
            "-b:v",
            "12M",
            "-c:a",
            "copy",
            "-shortest",
            "-movflags",
            "+faststart",
            output_path,
        ]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        stabilizer = TemporalFaceStabilizer(fps=fps) if config.use_temporal_smoothing else None
        self.restorer.clear_buffers()

        processed_frames = 0
        t_start = time.perf_counter()
        last_ts_ms: Optional[float] = None

        try:
            while True:
                if cancel_check and cancel_check():
                    logger.info("Video işlemi kullanıcı tarafından iptal edildi.")
                    break

                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                # VFR zaman damgası adımını oku
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                dt = (pos_msec - last_ts_ms) / 1000.0 if (last_ts_ms is not None and pos_msec > last_ts_ms) else (1.0 / fps)
                last_ts_ms = pos_msec

                out_frame, _ = self.process_frame(
                    frame_bgr=frame,
                    config=config,
                    mappings=mappings,
                    default_source=default_source,
                    stabilizer=stabilizer,
                    dt=dt,
                )
                if out_frame.shape[1] != enc_w or out_frame.shape[0] != enc_h:
                    out_frame = out_frame[:enc_h, :enc_w]

                assert proc.stdin is not None
                proc.stdin.write(np.ascontiguousarray(out_frame).tobytes())
                processed_frames += 1

                if progress_cb:
                    elapsed = max(1e-4, time.perf_counter() - t_start)
                    current_fps = processed_frames / elapsed
                    progress_cb(processed_frames, total_frames, current_fps)

            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            stderr_bytes = proc.stderr.read() if proc.stderr else b""
            rc = proc.wait()
            if rc != 0:
                err_msg = stderr_bytes.decode("utf-8", errors="ignore").strip()
                raise RuntimeError(f"FFmpeg VideoToolbox kodlama hatası (kod {rc}): {err_msg}")
        finally:
            cap.release()
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            if proc.stderr and not proc.stderr.closed:
                proc.stderr.close()
            if proc.poll() is None:
                proc.terminate()
                proc.wait()

        total_elapsed = max(1e-4, time.perf_counter() - t_start)
        avg_fps = processed_frames / total_elapsed
        logger.info(
            "Sıfır-disk akış tamamlandı: %d kare, %.2f sn, ortalama %.2f FPS (%s)",
            processed_frames,
            total_elapsed,
            avg_fps,
            encoder,
        )
        return {
            "output_path": output_path,
            "processed_frames": processed_frames,
            "elapsed_sec": round(total_elapsed, 3),
            "measured_fps": round(avg_fps, 2),
            "encoder": encoder,
        }

