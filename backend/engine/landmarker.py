"""Yüksek hassasiyetli 68→5 yüz landmark motoru (2DFAN4 + Peppa-Wutz + FAN-68-5 + CLAHE)."""

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

from backend.core.model_registry import SingletonModelManager
from backend.engine.face_helper import convert_to_face_landmark_5, estimate_affine_matrix, transform_points

logger = logging.getLogger("FaceForge.Landmarker")


def _conditional_optimize_contrast(crop_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2Lab)
    if float(np.mean(lab[:, :, 0])) < 35.0:
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)


class FaceLandmarkerEngine:
    """2dfan4 ve peppa_wutz ONNX modelleriyle 68 noktalı yüz hatlarını ve hassas 5 noktalı hizalamayı çıkarır."""

    def __init__(self, model_manager: Optional[SingletonModelManager] = None) -> None:
        self.manager = model_manager or SingletonModelManager.shared()

    def estimate_landmark_68_from_5(self, kps_5: np.ndarray) -> np.ndarray:
        spec = self.manager.registry.get("fan_68_5")
        if not spec.is_available():
            raise FileNotFoundError("fan_68_5.onnx bulunamadı")
        affine = estimate_affine_matrix(kps_5, "ffhq_512", (1, 1))
        norm_5 = transform_points(kps_5, affine)
        sess = self.manager.get_onnx_session("fan_68_5", use_coreml=False)
        in_name = sess.get_inputs()[0].name
        pred_68 = sess.run(None, {in_name: norm_5[None, ...].astype(np.float32)})[0][0]
        inv_aff = cv2.invertAffineTransform(affine)
        return transform_points(pred_68, inv_aff)

    def _run_2dfan4(self, crop_blob: np.ndarray) -> Tuple[np.ndarray, float]:
        sess = self.manager.get_onnx_session("2dfan4", use_coreml=True)
        in_name = sess.get_inputs()[0].name
        lm68, heatmaps = sess.run(None, {in_name: crop_blob})
        pts = lm68[:, :, :2][0].astype(np.float32) / 64.0 * 256.0
        peak = float(np.mean(np.amax(heatmaps, axis=(2, 3))))
        score = float(np.interp(peak, [0.0, 0.9], [0.0, 1.0]))
        return pts, score

    def _run_peppa_wutz(self, crop_blob: np.ndarray) -> Tuple[np.ndarray, float]:
        sess = self.manager.get_onnx_session("peppa_wutz", use_coreml=True)
        in_name = sess.get_inputs()[0].name
        pred = sess.run(None, {in_name: crop_blob})[0].reshape(-1, 3).astype(np.float32)
        pts = pred[:, :2] / 64.0 * 256.0
        score = float(np.interp(float(np.mean(pred[:, 2])), [0.0, 0.95], [0.0, 1.0]))
        return pts, score

    def detect_landmark_68(
        self,
        frame_bgr: np.ndarray,
        bbox: np.ndarray,
        fallback_kps_5: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        """Hedef yüz için (landmark_68, hassas_kps_5, güven_skoru) döndürür."""
        span = float(max(1.0, np.max(np.subtract(bbox[2:4], bbox[:2]))))
        scale = 195.0 / span
        cx = float(bbox[0] + bbox[2])
        cy = float(bbox[1] + bbox[3])
        tx = (256.0 - cx * scale) * 0.5
        ty = (256.0 - cy * scale) * 0.5
        affine = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)

        crop = cv2.warpAffine(frame_bgr, affine, (256, 256), borderMode=cv2.BORDER_REPLICATE)
        crop = _conditional_optimize_contrast(crop)
        blob = (crop.transpose(2, 0, 1).astype(np.float32) / 255.0)[None, ...]

        lm68_2d: Optional[np.ndarray] = None
        score_2d = 0.0
        if self.manager.registry.get("2dfan4").is_available():
            try:
                lm68_2d, score_2d = self._run_2dfan4(blob)
            except Exception as err:
                logger.debug("2dfan4 atlandı: %s", err)

        lm68_peppa: Optional[np.ndarray] = None
        score_peppa = 0.0
        if (score_2d < 0.72) and self.manager.registry.get("peppa_wutz").is_available():
            try:
                lm68_peppa, score_peppa = self._run_peppa_wutz(blob)
            except Exception as err:
                logger.debug("peppa_wutz atlandı: %s", err)

        chosen_local: Optional[np.ndarray] = None
        chosen_score = 0.0
        if lm68_2d is not None and (lm68_peppa is None or score_2d > score_peppa - 0.2):
            chosen_local, chosen_score = lm68_2d, score_2d
        elif lm68_peppa is not None:
            chosen_local, chosen_score = lm68_peppa, score_peppa

        if chosen_local is not None and chosen_score >= 0.45:
            inv_affine = cv2.invertAffineTransform(affine)
            lm68_global = transform_points(chosen_local, inv_affine)
            kps_5_refined = convert_to_face_landmark_5(lm68_global)
            eye_dist = float(np.linalg.norm(kps_5_refined[1] - kps_5_refined[0]))
            if eye_dist > 4.0:
                return lm68_global, kps_5_refined, chosen_score

        if fallback_kps_5 is not None and self.manager.registry.get("fan_68_5").is_available():
            try:
                lm68_fb = self.estimate_landmark_68_from_5(fallback_kps_5)
                return lm68_fb, fallback_kps_5, 0.40
            except Exception as err:
                logger.debug("fan_68_5 fallback atlandı: %s", err)

        return None, fallback_kps_5, chosen_score

