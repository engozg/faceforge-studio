"""Çoklu yüz değiştirme motoru: HyperSwap (1A/1B/1C), AlphaFace, SimSwap 512, Ghost 1, UniFace, InSwapper + Pixel Boost."""

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np

from backend.core.model_registry import ModelSpec, SingletonModelManager
from backend.engine.detector import DetectedFace
from backend.engine.face_helper import (
    explode_pixel_boost,
    implode_pixel_boost,
    load_inswapper_emap,
    warp_face_by_landmark_5,
)
from backend.engine.identity_embedder import SourceIdentity

logger = logging.getLogger("FaceForge.Swapper")


def _parse_pixel_boost_size(pixel_boost: str, model_size: Tuple[int, int]) -> Tuple[Tuple[int, int], int]:
    """İstenen Pixel Boost çözünürlüğünü model boyutunun tam katına yuvarlar."""
    mw, mh = model_size
    if not pixel_boost or pixel_boost in ("1x", "model", "off"):
        return (mw, mh), 1
    try:
        parts = pixel_boost.lower().split("x")
        req_w = int(parts[0])
        factor = max(1, req_w // mw)
        return (mw * factor, mh * factor), factor
    except Exception:
        return (mw, mh), 1


class FaceSwapperEngine:
    """Seçilen swapper modeline göre hassas hizalama, gömme dönüşümü, Pixel Boost ve normalizasyon uygular."""

    def __init__(self, model_manager: Optional[SingletonModelManager] = None) -> None:
        self.manager = model_manager or SingletonModelManager.shared()

    def _prepare_source_embedding(
        self,
        model_id: str,
        spec: ModelSpec,
        source: SourceIdentity,
        target: DetectedFace,
        identity_strength: float = 0.50,
    ) -> np.ndarray:
        # 1) Kaynak gömme dönüşümü
        if model_id == "inswapper_128":
            model_path = spec.resolved_path()
            emap = load_inswapper_emap(str(model_path))
            raw = source.embedding.reshape(1, 512).astype(np.float32)
            src_vec = np.dot(raw, emap) / (np.linalg.norm(raw) + 1e-8)
            tgt_vec = target.normed_embedding.reshape(1, 512).astype(np.float32)
        elif model_id == "alphaface_256":
            # AlphaFace grafiği içinde /ema/Gemm + ema.bias bulunduğu için normalize edilmemiş ham gömme bekler
            src_vec = source.embedding.reshape(1, 512).astype(np.float32)
            tgt_vec = target.normed_embedding.reshape(1, 512).astype(np.float32)
        elif model_id == "ghost_1_256":
            if spec.aux_path is not None and spec.aux_path.exists():
                conv_sess = self.manager.get_onnx_session(
                    "crossface_ghost",
                    path_override=spec.aux_path,
                    use_coreml=True,
                )
                in_name = conv_sess.get_inputs()[0].name
                conv_in = source.embedding.reshape(1, 512).astype(np.float32)
                src_vec = conv_sess.run(None, {in_name: conv_in})[0].reshape(1, 512).astype(np.float32)
            else:
                src_vec = source.embedding.reshape(1, 512).astype(np.float32)
            tgt_vec = target.embedding.reshape(1, 512).astype(np.float32)
        elif model_id == "simswap_512":
            if spec.aux_path is not None and spec.aux_path.exists():
                conv_sess = self.manager.get_onnx_session(
                    "crossface_simswap",
                    path_override=spec.aux_path,
                    use_coreml=True,
                )
                in_name = conv_sess.get_inputs()[0].name
                conv_in = source.embedding.reshape(1, 512).astype(np.float32)
                converted = conv_sess.run(None, {in_name: conv_in})[0].ravel()
                src_vec = (converted / (np.linalg.norm(converted) + 1e-8)).reshape(1, 512).astype(np.float32)
            else:
                src_vec = source.normed_embedding.reshape(1, 512).astype(np.float32)
            tgt_vec = target.normed_embedding.reshape(1, 512).astype(np.float32)
        else:
            # HyperSwap 1A / 1B / 1C
            src_vec = source.normed_embedding.reshape(1, 512).astype(np.float32)
            tgt_vec = target.normed_embedding.reshape(1, 512).astype(np.float32)

        # 2) Tüm embedding-tabanlı motorlarda ortak kimlik dengesi ([0.0..1.0] -> [+0.35..-0.35]; 0.50 = saf kaynak)
        balance_weight = float(np.interp(np.clip(identity_strength, 0.0, 1.0), [0.0, 1.0], [0.35, -0.35]))
        combined = src_vec * (1.0 - balance_weight) + tgt_vec * balance_weight
        return combined.astype(np.float32)

    def _prepare_source_image_tensor(self, source: SourceIdentity) -> np.ndarray:
        """UniFace 256 gibi görüntü girişli swapper'lar için [0, 1] RGB (1, 3, 256, 256) tensörü hazırlar."""
        if source.reference_crop_256 is None:
            raise ValueError("UniFace 256 modeli için geçerli 256×256 kaynak yüz görseli hazırlanmadı.")
        crop = source.reference_crop_256
        if crop.shape[:2] != (256, 256):
            crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
        rgb = crop[:, :, ::-1].astype(np.float32) / 255.0
        return rgb.transpose(2, 0, 1)[None, ...].astype(np.float32)

    def swap_crop(
        self,
        frame_bgr: np.ndarray,
        target_face: DetectedFace,
        source_identity: SourceIdentity,
        model_id: str = "hyperswap_1a_256",
        identity_strength: float = 0.50,
        kps_override: Optional[np.ndarray] = None,
        pixel_boost: str = "512x512",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Yüzü Pixel Boost çözünürlüğünde keser, swap eder ve (swapped_crop_bgr, orig_crop_bgr, affine_matrix, None) döndürür."""
        spec = self.manager.registry.get(model_id)
        if not spec.is_available():
            raise FileNotFoundError(f"Seçilen swap modeli bulunamadı: {model_id} ({spec.path})")

        kps_5 = kps_override if kps_override is not None else target_face.kps_5
        pb_size, pb_factor = _parse_pixel_boost_size(pixel_boost, spec.input_size)

        orig_crop_bgr, affine_matrix = warp_face_by_landmark_5(
            frame_bgr,
            kps_5,
            spec.template,
            pb_size,
        )

        if model_id == "uniface_256":
            source_payload = self._prepare_source_image_tensor(source_identity)
        else:
            source_payload = self._prepare_source_embedding(
                model_id=model_id,
                spec=spec,
                source=source_identity,
                target=target_face,
                identity_strength=identity_strength,
            )

        mean = np.array(spec.mean, dtype=np.float32)
        std = np.array(spec.std, dtype=np.float32)
        session = self.manager.get_onnx_session(model_id, use_coreml=True)

        if pb_factor > 1:
            sub_frames = implode_pixel_boost(orig_crop_bgr, pb_factor, spec.input_size)
        else:
            sub_frames = orig_crop_bgr[None, ...]

        swapped_sub_frames: List[np.ndarray] = []
        should_denorm = model_id.startswith("hyperswap") or model_id.startswith("ghost") or model_id == "uniface_256"

        for tile_bgr in sub_frames:
            rgb = tile_bgr[:, :, ::-1].astype(np.float32) / 255.0
            norm_img = ((rgb - mean) / std).transpose(2, 0, 1)[None, ...].astype(np.float32)

            inputs = {}
            for inp in session.get_inputs():
                if inp.name == "target":
                    inputs["target"] = norm_img
                elif inp.name == "source":
                    inputs["source"] = source_payload

            outputs = session.run(None, inputs)
            out_hwc = outputs[0][0].transpose(1, 2, 0)
            if should_denorm:
                out_hwc = out_hwc * std + mean
            out_hwc = np.clip(out_hwc, 0.0, 1.0)
            tile_out_bgr = np.clip(out_hwc[:, :, ::-1] * 255.0, 0, 255).astype(np.uint8)
            swapped_sub_frames.append(tile_out_bgr)

        if pb_factor > 1:
            swapped_crop_bgr = explode_pixel_boost(swapped_sub_frames, pb_factor, spec.input_size, pb_size)
        else:
            swapped_crop_bgr = swapped_sub_frames[0]

        # HyperSwap outputs[1] ham maskesi yüzün ~%72'sini sildiği için kullanılmaz (maske OcclusionMaskEngine ile üretilir)
        return swapped_crop_bgr, orig_crop_bgr, affine_matrix, None

