"""Yüz hizalama, maskeli geri yapıştırma ve EMAP çıkarım yardımcıları."""

from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

WARP_TEMPLATE_SET: Dict[str, np.ndarray] = {
    "arcface_112_v1": np.array(
        [
            [0.35473214, 0.45658929],
            [0.64526786, 0.45658929],
            [0.50000000, 0.61154464],
            [0.37913393, 0.77687500],
            [0.62086607, 0.77687500],
        ],
        dtype=np.float32,
    ),
    "arcface_112_v2": np.array(
        [
            [0.34191607, 0.46157411],
            [0.65653393, 0.45983393],
            [0.50022500, 0.64050536],
            [0.37097589, 0.82469196],
            [0.63151696, 0.82325089],
        ],
        dtype=np.float32,
    ),
    "arcface_128": np.array(
        [
            [0.36167656, 0.40387734],
            [0.63696719, 0.40235469],
            [0.50019687, 0.56044219],
            [0.38710391, 0.72160547],
            [0.61507734, 0.72034453],
        ],
        dtype=np.float32,
    ),
    "ffhq_512": np.array(
        [
            [0.37691676, 0.46864664],
            [0.62285697, 0.46912813],
            [0.50123859, 0.61331904],
            [0.39308822, 0.72541100],
            [0.61150205, 0.72490465],
        ],
        dtype=np.float32,
    ),
    "mtcnn_512": np.array(
        [
            [0.36562865, 0.46733799],
            [0.63305391, 0.46585885],
            [0.50019127, 0.61942959],
            [0.39032951, 0.77598822],
            [0.61178945, 0.77476328],
        ],
        dtype=np.float32,
    ),
}


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    transformed = cv2.transform(pts, matrix)
    return transformed.reshape(-1, 2).astype(np.float32)


def convert_to_face_landmark_5(face_landmark_68: np.ndarray) -> np.ndarray:
    """68-nokta landmarklardan yüksek hassasiyetli 5 hizalama noktası türetir."""
    lm68 = np.asarray(face_landmark_68, dtype=np.float32)
    return np.array(
        [
            np.mean(lm68[36:42], axis=0),
            np.mean(lm68[42:48], axis=0),
            lm68[30],
            lm68[48],
            lm68[54],
        ],
        dtype=np.float32,
    )


def implode_pixel_boost(crop_bgr: np.ndarray, pixel_boost_total: int, model_size: Tuple[int, int]) -> np.ndarray:
    """Yüksek çözünürlüklü yüz kesitini model boyutunda (N^2) alt-izgara karelerine böler."""
    h, w = model_size[1], model_size[0]
    reshaped = crop_bgr.reshape(h, pixel_boost_total, w, pixel_boost_total, 3)
    return reshaped.transpose(1, 3, 0, 2, 4).reshape(pixel_boost_total ** 2, h, w, 3)


def explode_pixel_boost(
    temp_frames: list,
    pixel_boost_total: int,
    model_size: Tuple[int, int],
    pixel_boost_size: Tuple[int, int],
) -> np.ndarray:
    """Alt-izgara çıktılarını tam çözünürlüklü yüz kesitine geri örer."""
    w, h = model_size[0], model_size[1]
    out_w, out_h = pixel_boost_size[0], pixel_boost_size[1]
    stacked = np.stack(temp_frames).reshape(pixel_boost_total, pixel_boost_total, h, w, 3)
    return stacked.transpose(2, 0, 3, 1, 4).reshape(out_h, out_w, 3)


def estimate_affine_matrix(
    kps_5: np.ndarray,
    warp_template: str,
    crop_size: Tuple[int, int],
) -> np.ndarray:
    template = WARP_TEMPLATE_SET[warp_template]
    dst = template * np.array([crop_size[0], crop_size[1]], dtype=np.float32)
    src = np.asarray(kps_5, dtype=np.float32).reshape(5, 2)
    matrix, _ = cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=100,
    )
    if matrix is None:
        matrix, _ = cv2.estimateAffinePartial2D(src, dst)
    return matrix


def warp_face_by_landmark_5(
    frame_bgr: np.ndarray,
    kps_5: np.ndarray,
    warp_template: str,
    crop_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    affine_matrix = estimate_affine_matrix(kps_5, warp_template, crop_size)
    crop = cv2.warpAffine(
        frame_bgr,
        affine_matrix,
        crop_size,
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_AREA,
    )
    return crop, affine_matrix


def paste_back(
    target_frame: np.ndarray,
    crop_frame: np.ndarray,
    crop_mask: np.ndarray,
    affine_matrix: np.ndarray,
) -> np.ndarray:
    """İşlenen yüz kesitini yumuşak maskeyle yalnız ilgili ROI bölgesine hızlı ve net biçimde geri harmanlar."""
    target_h, target_w = target_frame.shape[:2]
    crop_h, crop_w = crop_frame.shape[:2]
    inv_matrix = cv2.invertAffineTransform(affine_matrix)

    crop_corners = np.array([[0, 0], [crop_w, 0], [crop_w, crop_h], [0, crop_h]], dtype=np.float32)
    region_pts = transform_points(crop_corners, inv_matrix)
    pt_min = np.floor(region_pts.min(axis=0)).astype(int)
    pt_max = np.ceil(region_pts.max(axis=0)).astype(int)
    x1 = int(np.clip(pt_min[0], 0, target_w))
    y1 = int(np.clip(pt_min[1], 0, target_h))
    x2 = int(np.clip(pt_max[0], 0, target_w))
    y2 = int(np.clip(pt_max[1], 0, target_h))
    paste_w, paste_h = x2 - x1, y2 - y1
    if paste_w <= 0 or paste_h <= 0:
        return target_frame.copy()

    paste_matrix = inv_matrix.copy()
    paste_matrix[0, 2] -= x1
    paste_matrix[1, 2] -= y1

    inverse_mask = cv2.warpAffine(
        crop_mask.astype(np.float32),
        paste_matrix,
        (paste_w, paste_h),
        flags=cv2.INTER_LINEAR,
    ).clip(0.0, 1.0)

    inverse_face = cv2.warpAffine(
        crop_frame,
        paste_matrix,
        (paste_w, paste_h),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_LINEAR,
    )

    out_frame = target_frame.copy()
    alpha = inverse_mask[..., None]
    roi = out_frame[y1:y2, x1:x2].astype(np.float32)
    blended = roi * (1.0 - alpha) + inverse_face.astype(np.float32) * alpha
    out_frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out_frame


@lru_cache(maxsize=8)
def load_inswapper_emap(model_path: str) -> np.ndarray:
    """InSwapper ONNX grafiğinden EMAP [512, 512] dönüşüm matrisini okur."""
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(model_path).graph
    for init in reversed(graph.initializer):
        arr = numpy_helper.to_array(init)
        if arr.ndim == 2 and arr.shape == (512, 512):
            return arr.astype(np.float32)
    raise ValueError(f"ONNX içinde (512, 512) EMAP matrisi bulunamadı: {model_path}")

