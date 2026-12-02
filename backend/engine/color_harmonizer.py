"""Cilt-odaklı CIE-LAB Reinhard renk uyumu, ters-afin Poisson harmanlama ve mikro-kontrast motoru."""

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

_ELLIPSE_MASK_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def _get_aligned_ellipse_mask(size_hw: Tuple[int, int]) -> np.ndarray:
    if size_hw in _ELLIPSE_MASK_CACHE:
        return _ELLIPSE_MASK_CACHE[size_hw]
    h, w = size_hw
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.44), int(h * 0.44)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (31, 31), 12)
    if len(_ELLIPSE_MASK_CACHE) > 8:
        _ELLIPSE_MASK_CACHE.clear()
    _ELLIPSE_MASK_CACHE[size_hw] = mask
    return mask


def apply_affine_poisson_blend(
    swapped_frame_bgr: np.ndarray,
    original_frame_bgr: np.ndarray,
    affine_matrix: Optional[np.ndarray],
    crop_hw: Tuple[int, int],
) -> np.ndarray:
    """Değiştirilen yüzü kendi ters afin matrisi üzerinden sabit eliptik maske ile Poisson harmanlar (kenar titremesiz)."""
    if affine_matrix is None or swapped_frame_bgr is None or original_frame_bgr is None:
        return swapped_frame_bgr
    try:
        h, w = swapped_frame_bgr.shape[:2]
        fh, fw = int(crop_hw[0]), int(crop_hw[1])
        if h <= 8 or w <= 8 or fh <= 8 or fw <= 8:
            return swapped_frame_bgr

        inv = cv2.invertAffineTransform(affine_matrix.astype(np.float32))
        corners = np.array([[0, 0, 1], [fw, 0, 1], [fw, fh, 1], [0, fh, 1]], dtype=np.float32)
        t = corners @ inv.T
        px1 = max(0, int(np.floor(t[:, 0].min())))
        py1 = max(0, int(np.floor(t[:, 1].min())))
        px2 = min(w, int(np.ceil(t[:, 0].max())))
        py2 = min(h, int(np.ceil(t[:, 1].max())))
        rw, rh = px2 - px1, py2 - py1
        if rw <= 8 or rh <= 8:
            return swapped_frame_bgr

        roi_aff = inv.copy()
        roi_aff[0, 2] -= px1
        roi_aff[1, 2] -= py1

        ell = _get_aligned_ellipse_mask((fh, fw))
        mroi = cv2.warpAffine(
            ell,
            roi_aff,
            (rw, rh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        bin_roi = np.where(mroi > 0.5, np.uint8(255), np.uint8(0))
        k = max(3, (min(rw, rh) // 20) | 1)
        bin_roi = cv2.erode(bin_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        bx, by, bw, bh = cv2.boundingRect(bin_roi)
        if bw <= 4 or bh <= 4:
            return swapped_frame_bgr

        mx1, my1 = px1 + bx, py1 + by
        mx2, my2 = mx1 + bw - 1, my1 + bh - 1
        if mx1 <= 0 or my1 <= 0 or mx2 >= w - 1 or my2 >= h - 1:
            return swapped_frame_bgr

        mask = np.zeros((h, w), dtype=np.uint8)
        mask[py1:py2, px1:px2] = bin_roi
        center = (mx1 + bw // 2, my1 + bh // 2)
        blended = cv2.seamlessClone(swapped_frame_bgr, original_frame_bgr, mask, center, cv2.NORMAL_CLONE)
        out = swapped_frame_bgr.copy()
        np.copyto(
            out[my1 : my2 + 1, mx1 : mx2 + 1],
            blended[my1 : my2 + 1, mx1 : mx2 + 1],
            where=mask[my1 : my2 + 1, mx1 : mx2 + 1, None].astype(bool),
        )
        return out
    except Exception:
        return swapped_frame_bgr


def harmonize_lab_color(
    source_crop_bgr: np.ndarray,
    target_crop_bgr: np.ndarray,
    mask: np.ndarray,
    strength: float = 0.35,
    skin_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Değiştirilen yüzün cilt sıcaklığını ve pozlamasını yalnız cilt pikselleri üzerinden hedef yüze uydurur."""
    if strength <= 0.01:
        return source_crop_bgr

    h, w = target_crop_bgr.shape[:2]
    if source_crop_bgr.shape[:2] != (h, w):
        source_crop_bgr = cv2.resize(source_crop_bgr, (w, h), interpolation=cv2.INTER_LINEAR)

    mask_2d = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    valid = mask_2d > 0.35

    if skin_mask is not None:
        skin_2d = cv2.resize(skin_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        skin_valid = np.logical_and(valid, skin_2d > 0.5)
        if int(np.count_nonzero(skin_valid)) >= 64:
            valid = skin_valid

    if int(np.count_nonzero(valid)) < 32:
        return source_crop_bgr

    src_lab = cv2.cvtColor(source_crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt_lab = cv2.cvtColor(target_crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    out_lab = src_lab.copy()
    for ch in range(3):
        src_vals = src_lab[:, :, ch][valid]
        tgt_vals = tgt_lab[:, :, ch][valid]
        src_mean = float(np.mean(src_vals))
        src_std = max(1e-3, float(np.std(src_vals)))
        tgt_mean = float(np.mean(tgt_vals))
        tgt_std = max(1e-3, float(np.std(tgt_vals)))

        # Güvenli kontrast ölçeği ([0.75, 1.25]) ile parlama/boğulma önlenir
        scale = float(np.clip(tgt_std / src_std, 0.75, 1.25))
        transferred = (src_lab[:, :, ch] - src_mean) * scale + tgt_mean
        out_lab[:, :, ch] = np.clip(
            src_lab[:, :, ch] * (1.0 - strength) + transferred * strength,
            0.0,
            255.0,
        )

    return cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def apply_unsharp_mask(crop_bgr: np.ndarray, amount: float = 0.15, radius_sigma: float = 1.2) -> np.ndarray:
    """Swap sonrası oluşabilen yumuşamayı doğal mikro-kontrast ile giderir."""
    if amount <= 0.01:
        return crop_bgr
    w = float(np.clip(amount, 0.0, 1.0)) * 0.85
    blurred = cv2.GaussianBlur(crop_bgr, (0, 0), sigmaX=radius_sigma)
    return cv2.addWeighted(crop_bgr, 1.0 + w, blurred, -w, 0)

