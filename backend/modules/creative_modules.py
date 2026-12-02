"""Yaratıcı yüz modülleri: FRAN (Yaş), LivePortrait (İfade Koruma), LatentSync/MuseTalk (Dudak Senkronu)."""

import logging
import math
from typing import Dict, Optional

import cv2
import numpy as np

from backend.core.model_downloader import ensure_model_downloaded
from backend.core.model_registry import FACEFUSION_MODELS, SingletonModelManager
from backend.engine.detector import DetectedFace
from backend.engine.face_helper import paste_back, warp_face_by_landmark_5

logger = logging.getLogger("FaceForge.Creative")


EXPRESSION_MIN = np.array(
    [
        [
            [-2.88067125e-02, -8.12731311e-02, -1.70541159e-03],
            [-4.88598682e-02, -3.32196616e-02, -1.67431499e-04],
            [-6.75425082e-02, -4.28681746e-02, -1.98950816e-04],
            [-7.23103955e-02, -3.28503326e-02, -7.31324719e-04],
            [-3.87073644e-02, -6.01546466e-02, -5.50269964e-04],
            [-6.38048723e-02, -2.23840728e-01, -7.13261834e-04],
            [-3.02710701e-02, -3.93195450e-02, -8.24086510e-06],
            [-2.95799859e-02, -5.39318882e-02, -1.74219604e-04],
            [-2.92359516e-02, -1.53050944e-02, -6.30460854e-05],
            [-5.56493877e-03, -2.34344602e-02, -1.26858242e-04],
            [-4.37593013e-02, -2.77768299e-02, -2.70503685e-02],
            [-1.76926646e-02, -1.91676542e-02, -1.15090821e-04],
            [-8.34268332e-03, -3.99775570e-03, -3.27481248e-05],
            [-3.40162888e-02, -2.81868968e-02, -1.96679524e-04],
            [-2.91855410e-02, -3.97511162e-02, -2.81230678e-05],
            [-1.50395725e-02, -2.49494594e-02, -9.42573533e-05],
            [-1.67938769e-02, -2.00953931e-02, -4.00750607e-04],
            [-1.86435618e-02, -2.48535164e-02, -2.74416432e-02],
            [-4.61211195e-03, -1.21660791e-02, -2.93173041e-04],
            [-4.10017073e-02, -7.43824020e-02, -4.42762971e-02],
            [-1.90370996e-02, -3.74363363e-02, -1.34740388e-02],
        ]
    ],
    dtype=np.float32,
)
EXPRESSION_MAX = np.array(
    [
        [
            [4.46682945e-02, 7.08772913e-02, 4.08344204e-04],
            [2.14308221e-02, 6.15894832e-02, 4.85319615e-05],
            [3.02363783e-02, 4.45043296e-02, 1.28298725e-05],
            [3.05869691e-02, 3.79812494e-02, 6.57040102e-04],
            [4.45670523e-02, 3.97259220e-02, 7.10966764e-04],
            [9.43699256e-02, 9.85926315e-02, 2.02551950e-04],
            [1.61131397e-02, 2.92906128e-02, 3.44733417e-06],
            [5.23825921e-02, 1.07065082e-01, 6.61510974e-04],
            [2.85718683e-03, 8.32320191e-03, 2.39314613e-04],
            [2.57947259e-02, 1.60935968e-02, 2.41853559e-05],
            [4.90833223e-02, 3.43903080e-02, 3.22353356e-02],
            [1.44766076e-02, 3.39248963e-02, 1.42291479e-04],
            [8.75749043e-04, 6.82212645e-03, 2.76097053e-05],
            [1.86958015e-02, 3.84016186e-02, 7.33085908e-05],
            [2.01714113e-02, 4.90544215e-02, 2.34028921e-05],
            [2.46518422e-02, 3.29151377e-02, 3.48571630e-05],
            [2.22457591e-02, 1.21796541e-02, 1.56396593e-04],
            [1.72109623e-02, 3.01626958e-02, 1.36556877e-02],
            [1.83460284e-02, 1.61141958e-02, 2.87440169e-04],
            [3.57594155e-02, 1.80554688e-01, 2.75554154e-02],
            [2.17450950e-02, 8.66811201e-02, 3.34241726e-02],
        ]
    ],
    dtype=np.float32,
)


def _euler_to_rotation(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    p = math.radians(float(pitch_deg))
    y = math.radians(float(yaw_deg))
    r = math.radians(float(roll_deg))
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]], dtype=np.float32)
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]], dtype=np.float32)
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]], dtype=np.float32)
    return (rz @ ry @ rx).astype(np.float32)


class CreativeFaceModules:
    """FRAN yaşlandırma/gençleştirme, LivePortrait ifade aktarımı ve LatentSync/MuseTalk lip-sync."""

    def __init__(self, model_manager: Optional[SingletonModelManager] = None) -> None:
        self.manager = model_manager or SingletonModelManager.shared()

    def apply_age_modifier(
        self,
        frame_bgr: np.ndarray,
        target_face: DetectedFace,
        age_delta: int,
        base_age: float = 32.0,
    ) -> np.ndarray:
        """FRAN ONNX (1024x1024, ffhq_512) ile yüzün yaşını -25 ↔ +40 yıl değiştirir."""
        if abs(age_delta) < 2:
            return frame_bgr
        spec = self.manager.registry.get("fran")
        if not spec.is_available():
            logger.warning("FRAN modeli diskte bulunamadı; yaş değiştirme atlandı.")
            return frame_bgr

        crop, affine = warp_face_by_landmark_5(frame_bgr, target_face.kps_5, "ffhq_512", (1024, 1024))
        rgb = crop[:, :, ::-1].astype(np.float32) / 255.0
        blob = rgb.transpose(2, 0, 1)[None, ...].astype(np.float32)
        direction = np.clip(
            np.array([base_age, base_age + float(age_delta)], dtype=np.float32) / 100.0,
            0.0,
            1.0,
        )

        sess = self.manager.get_onnx_session("fran", use_coreml=True)
        out = sess.run(None, {"target": blob, "direction": direction})[0][0]
        out_hwc = np.clip(out.transpose(1, 2, 0), 0.0, 1.0)
        aged_crop_bgr = np.clip(out_hwc[:, :, ::-1] * 255.0, 0, 255).astype(np.uint8)

        # Yumuşak kutu maskesi
        mask = np.ones((1024, 1024), dtype=np.float32)
        mask[:90, :] = 0.0
        mask[-90:, :] = 0.0
        mask[:, :90] = 0.0
        mask[:, -90:] = 0.0
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=45.0)
        return paste_back(frame_bgr, aged_crop_bgr, mask, affine)

    def restore_expression_liveportrait(
        self,
        swapped_frame_bgr: np.ndarray,
        original_frame_bgr: np.ndarray,
        target_face: DetectedFace,
        factor: float = 0.80,
    ) -> np.ndarray:
        """Orijinal karedeki mikro ifadeyi (göz kırpma, gülümseme) LivePortrait ile swap edilen yüze aktarır."""
        if factor <= 0.02:
            return swapped_frame_bgr

        feat_path = FACEFUSION_MODELS / "live_portrait_feature_extractor.onnx"
        mot_path = FACEFUSION_MODELS / "live_portrait_motion_extractor.onnx"
        gen_path = FACEFUSION_MODELS / "live_portrait_generator.onnx"
        if not (feat_path.exists() and mot_path.exists() and gen_path.exists()):
            return swapped_frame_bgr

        orig_512, _ = warp_face_by_landmark_5(original_frame_bgr, target_face.kps_5, "arcface_128", (512, 512))
        swap_512, affine = warp_face_by_landmark_5(swapped_frame_bgr, target_face.kps_5, "arcface_128", (512, 512))

        def _prep_256(img512: np.ndarray) -> np.ndarray:
            small = cv2.resize(img512, (256, 256), interpolation=cv2.INTER_AREA)
            rgb = small[:, :, ::-1].astype(np.float32) / 255.0
            return rgb.transpose(2, 0, 1)[None, ...].astype(np.float32)

        orig_256 = _prep_256(orig_512)
        swap_256 = _prep_256(swap_512)

        feat_sess = self.manager.get_onnx_session("lp_feat", path_override=feat_path, use_coreml=True)
        mot_sess = self.manager.get_onnx_session("lp_mot", path_override=mot_path, use_coreml=True)
        gen_sess = self.manager.get_onnx_session("lp_gen", path_override=gen_path, use_coreml=True)

        feat_vol = feat_sess.run(None, {"input": swap_256})[0]
        target_exp = mot_sess.run(None, {"input": orig_256})[5]
        pitch, yaw, roll, scale, translation, swap_exp, motion_points = mot_sess.run(None, {"input": swap_256})

        rot = _euler_to_rotation(np.ravel(pitch)[0], np.ravel(yaw)[0], np.ravel(roll)[0])
        alpha = float(np.clip(factor, 0.0, 1.2))
        restricted_target = target_exp.copy()
        restricted_target[:, [0, 4, 5, 8, 9]] = swap_exp[:, [0, 4, 5, 8, 9]]
        blended_exp = restricted_target * alpha + swap_exp * (1.0 - alpha)
        blended_exp = np.clip(blended_exp, EXPRESSION_MIN, EXPRESSION_MAX)
        target_motion = scale * (motion_points @ rot.T + blended_exp) + translation
        swap_motion = scale * (motion_points @ rot.T + swap_exp) + translation

        out_512 = gen_sess.run(
            None,
            {"feature_volume": feat_vol, "source": target_motion, "target": swap_motion},
        )[0][0]
        out_hwc = np.clip(out_512.transpose(1, 2, 0), 0.0, 1.0)
        restored_512_bgr = np.clip(out_hwc[:, :, ::-1] * 255.0, 0, 255).astype(np.uint8)

        mask = np.ones((512, 512), dtype=np.float32)
        mask[:45, :] = 0.0
        mask[-45:, :] = 0.0
        mask[:, :45] = 0.0
        mask[:, -45:] = 0.0
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=24.0)
        return paste_back(swapped_frame_bgr, restored_512_bgr, mask, affine)

    def lipsync_status(self) -> Dict[str, dict]:
        """LatentSync 1.5 ve MuseTalk v1.5 yerel durumlarını raporlar."""
        out: Dict[str, dict] = {}
        for mid in ("musetalk", "latentsync"):
            spec = self.manager.registry.get(mid)
            out[mid] = {
                "available": spec.is_available(),
                "path": str(spec.path),
                "display_name": spec.display_name,
            }
        return out

    def download_lipsync_weights(self, model_id: str) -> str:
        if model_id not in ("musetalk", "latentsync"):
            raise ValueError(f"Geçersiz dudak senkronu modeli: {model_id}")
        path = ensure_model_downloaded(self.manager.registry, model_id)
        return str(path)

