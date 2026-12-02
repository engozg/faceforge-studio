"""Çok katmanlı yüz maskeleme: Kutu Yumuşatma + XSeg 1/2/3 + BiSeNet + SAM2.1 Zor Sahne Desteği."""

import logging
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np

from backend.core.model_registry import SingletonModelManager

logger = logging.getLogger("FaceForge.Masker")

# BiSeNet CelebAMask-HQ sınıf indeksleri:
# 1: skin, 2: l_brow, 3: r_brow, 4: l_eye, 5: r_eye, 6: glasses,
# 7: l_ear, 8: r_ear, 10: nose, 11: mouth, 12: u_lip, 13: l_lip
DEFAULT_INCLUDE_REGIONS = {1, 2, 3, 4, 5, 10, 11, 12, 13}

AREA_LANDMARK_SET = {
    "upper_face": [0, 1, 2, 31, 32, 33, 34, 35, 14, 15, 16, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17],
    "lower_face": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 35, 34, 33, 32, 31],
    "mouth_only": [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67],
}


class OcclusionMaskEngine:
    """El, mikrofon, gözlük ve saç gibi engelleri koruyan çoklu maske üreticisi."""

    def __init__(self, model_manager: Optional[SingletonModelManager] = None) -> None:
        self.manager = model_manager or SingletonModelManager.shared()

    def build_box_mask(
        self,
        size_hw: Tuple[int, int],
        blur_ratio: float = 0.30,
        padding: Tuple[int, int, int, int] = (4, 4, 4, 4),
    ) -> np.ndarray:
        h, w = size_hw
        blur_amount = max(1, int(w * 0.5 * blur_ratio))
        blur_area = max(blur_amount // 2, 1)

        mask = np.ones((h, w), dtype=np.float32)
        top = max(blur_area, int(h * padding[0] / 100.0))
        right = max(blur_area, int(w * padding[1] / 100.0))
        bottom = max(blur_area, int(h * padding[2] / 100.0))
        left = max(blur_area, int(w * padding[3] / 100.0))

        mask[:top, :] = 0.0
        mask[-bottom:, :] = 0.0
        mask[:, :left] = 0.0
        mask[:, -right:] = 0.0

        if blur_amount > 1:
            mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(1.0, blur_amount * 0.25))
        return np.clip(mask, 0.0, 1.0)

    def build_xseg_mask(
        self,
        orig_crop_bgr: np.ndarray,
        xseg_model_ids: Iterable[str] = ("xseg_1",),
    ) -> np.ndarray:
        h, w = orig_crop_bgr.shape[:2]
        masks: List[np.ndarray] = []

        for mid in xseg_model_ids:
            spec = self.manager.registry.get(mid)
            if not spec.is_available():
                continue
            resized = cv2.resize(orig_crop_bgr, (256, 256), interpolation=cv2.INTER_AREA)
            blob = (resized.astype(np.float32) / 255.0)[None, ...]  # (1, 256, 256, 3) NHWC BGR
            sess = self.manager.get_onnx_session(mid, use_coreml=True)
            in_name = sess.get_inputs()[0].name
            out = sess.run(None, {in_name: blob})[0][0]
            if out.ndim == 3:
                out = out[:, :, 0]
            out_resized = cv2.resize(np.clip(out.astype(np.float32), 0.0, 1.0), (w, h))
            masks.append(out_resized)

        if not masks:
            return np.ones((h, w), dtype=np.float32)

        merged = np.minimum.reduce(masks)
        merged = cv2.GaussianBlur(np.clip(merged, 0.0, 1.0), (0, 0), sigmaX=5.0)
        return np.clip((merged - 0.5) * 2.0, 0.0, 1.0)

    def build_bisenet_mask(
        self,
        orig_crop_bgr: np.ndarray,
        bisenet_model: str = "bisenet_34",
        preserve_glasses: bool = True,
        preserve_eyes: bool = False,
        preserve_mouth: bool = False,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        h, w = orig_crop_bgr.shape[:2]
        target_model = bisenet_model if bisenet_model in ("bisenet_34", "bisenet_18") else "bisenet_34"
        spec = self.manager.registry.get(target_model)
        if not spec.is_available():
            return np.ones((h, w), dtype=np.float32), None

        resized = cv2.resize(orig_crop_bgr, (512, 512), interpolation=cv2.INTER_AREA)
        rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        blob = ((rgb - mean) / std).transpose(2, 0, 1)[None, ...].astype(np.float32)

        sess = self.manager.get_onnx_session(target_model, use_coreml=True)
        in_name = sess.get_inputs()[0].name
        logits = sess.run(None, {in_name: blob})[0][0]  # (C, 512, 512)
        parsing = logits.argmax(axis=0)

        keep_classes = set(DEFAULT_INCLUDE_REGIONS)
        if not preserve_glasses:
            keep_classes.add(6)
        if preserve_eyes:
            keep_classes.discard(4)
            keep_classes.discard(5)
        if preserve_mouth:
            keep_classes.discard(11)
            keep_classes.discard(12)
            keep_classes.discard(13)

        region = np.isin(parsing, list(keep_classes)).astype(np.float32)
        if preserve_glasses:
            glasses = (parsing == 6).astype(np.float32)
            region = np.clip(region - glasses, 0.0, 1.0)
        if preserve_eyes:
            eyes = np.isin(parsing, [4, 5]).astype(np.float32)
            region = np.clip(region - eyes, 0.0, 1.0)
        if preserve_mouth:
            mouth = np.isin(parsing, [11, 12, 13]).astype(np.float32)
            region = np.clip(region - mouth, 0.0, 1.0)

        region_resized = cv2.resize(region, (w, h), interpolation=cv2.INTER_LINEAR)
        region_smooth = cv2.GaussianBlur(region_resized, (0, 0), sigmaX=5.0)
        final_region = np.clip((region_smooth - 0.5) * 2.0, 0.0, 1.0)

        skin_512 = (parsing == 1).astype(np.float32)
        skin_mask = cv2.resize(skin_512, (w, h), interpolation=cv2.INTER_LINEAR)
        return final_region, np.clip(skin_mask, 0.0, 1.0)

    def build_area_mask(
        self,
        size_hw: Tuple[int, int],
        crop_landmark_68: Optional[np.ndarray],
        area_mode: str = "full",
    ) -> np.ndarray:
        h, w = size_hw
        if area_mode not in AREA_LANDMARK_SET or crop_landmark_68 is None or crop_landmark_68.shape[0] < 68:
            return np.ones((h, w), dtype=np.float32)

        indices = AREA_LANDMARK_SET[area_mode]
        pts = np.asarray(crop_landmark_68[indices], dtype=np.int32)
        hull = cv2.convexHull(pts)
        area_mask = np.zeros((h, w), dtype=np.float32)
        cv2.fillConvexPoly(area_mask, hull, 1.0)
        area_smooth = cv2.GaussianBlur(np.clip(area_mask, 0.0, 1.0), (0, 0), sigmaX=5.0)
        return np.clip((area_smooth - 0.5) * 2.0, 0.0, 1.0)

    def build_sam2_mask(self, orig_crop_bgr: np.ndarray) -> np.ndarray:
        """Zor sahnelerde Ultralytics SAM 2.1 ile merkez yüz nesnesini segmente eder."""
        h, w = orig_crop_bgr.shape[:2]
        spec = self.manager.registry.get("sam2_small")
        model_path = spec.resolved_path()
        if model_path is None:
            return np.ones((h, w), dtype=np.float32)

        try:
            def _load_sam():
                from ultralytics import SAM

                return SAM(str(model_path))

            sam_model = self.manager.get_custom(f"sam2:{model_path}", _load_sam)
            center_point = [w * 0.5, h * 0.5]
            results = sam_model.predict(
                orig_crop_bgr,
                points=[center_point],
                labels=[1],
                verbose=False,
            )
            if results and results[0].masks is not None and len(results[0].masks.data) > 0:
                mask_tensor = results[0].masks.data[0].detach().cpu().numpy().astype(np.float32)
                resized = cv2.resize(mask_tensor, (w, h), interpolation=cv2.INTER_LINEAR)
                return np.clip(cv2.GaussianBlur(resized, (0, 0), sigmaX=4.0), 0.0, 1.0)
        except Exception as err:
            logger.warning("SAM2 segmentasyonu atlandı: %s", err)

        return np.ones((h, w), dtype=np.float32)

    @staticmethod
    def resolve_xseg_ids(xseg_mode: str, use_xseg: bool = True) -> Tuple[str, ...]:
        if not use_xseg or xseg_mode == "none":
            return ()
        if xseg_mode == "ensemble":
            return ("xseg_1", "xseg_2", "xseg_3")
        if xseg_mode in ("xseg_1", "xseg_2", "xseg_3"):
            return (xseg_mode,)
        return ("xseg_1",)

    def build_combined_mask(
        self,
        orig_crop_bgr: np.ndarray,
        use_xseg: bool = True,
        xseg_mode: str = "ensemble",
        use_bisenet: bool = True,
        bisenet_model: str = "bisenet_34",
        use_sam2: bool = False,
        preserve_glasses: bool = True,
        preserve_eyes: bool = False,
        preserve_mouth: bool = False,
        area_mask_mode: str = "full",
        crop_landmark_68: Optional[np.ndarray] = None,
        model_mask: Optional[np.ndarray] = None,
        feather: float = 0.30,
        mask_padding: Tuple[int, int, int, int] = (4, 4, 4, 4),
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        h, w = orig_crop_bgr.shape[:2]
        masks: List[np.ndarray] = [
            self.build_box_mask((h, w), blur_ratio=feather, padding=mask_padding)
        ]

        xseg_ids = self.resolve_xseg_ids(xseg_mode=xseg_mode, use_xseg=use_xseg)
        if xseg_ids:
            masks.append(self.build_xseg_mask(orig_crop_bgr, xseg_model_ids=xseg_ids))

        skin_mask: Optional[np.ndarray] = None
        if use_bisenet:
            bisenet_region, skin_mask = self.build_bisenet_mask(
                orig_crop_bgr,
                bisenet_model=bisenet_model,
                preserve_glasses=preserve_glasses,
                preserve_eyes=preserve_eyes,
                preserve_mouth=preserve_mouth,
            )
            masks.append(bisenet_region)

        if area_mask_mode != "full" and crop_landmark_68 is not None:
            masks.append(self.build_area_mask((h, w), crop_landmark_68, area_mode=area_mask_mode))

        if use_sam2:
            masks.append(self.build_sam2_mask(orig_crop_bgr))

        combined = np.minimum.reduce(masks)
        return np.clip(combined, 0.0, 1.0).astype(np.float32), skin_mask

