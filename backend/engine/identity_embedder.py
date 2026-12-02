"""Çoklu kaynak fotoğraf kimlik birleştirme (Identity Blending) ve ArcFace benzerlik hesabı."""

from dataclasses import dataclass
import logging
from typing import List, Optional, Sequence

import cv2
import numpy as np

from backend.engine.detector import DetectedFace, FaceDetectorEngine
from backend.engine.face_helper import warp_face_by_landmark_5

logger = logging.getLogger("FaceForge.IdentityEmbedder")


@dataclass
class SourceIdentity:
    name: str
    embedding: np.ndarray  # (512,) ortalama ham gömme
    normed_embedding: np.ndarray  # (512,) L2-normalize kimlik
    sample_count: int
    reference_crop_256: Optional[np.ndarray] = None  # UniFace gibi görüntü-tabanlı motorlar için ffhq_512 256×256 BGR crop


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = vec_a.ravel().astype(np.float32)
    b = vec_b.ravel().astype(np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def blend_source_identities(
    image_paths: Sequence[str],
    detector: FaceDetectorEngine,
    identity_name: str = "Kaynak Yüz",
    detector_backend: str = "buffalo_l",
) -> SourceIdentity:
    """Birden fazla açı/ışıktaki kaynak fotoğraftan tek ortalama kimlik vektörü üretir."""
    raw_embeddings: List[np.ndarray] = []
    normed_embeddings: List[np.ndarray] = []
    best_crop_256: Optional[np.ndarray] = None
    best_area = -1.0

    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            logger.warning("Kaynak fotoğraf okunamadı: %s", path)
            continue
        faces: List[DetectedFace] = []
        try:
            faces = detector.detect_faces(
                img,
                backend=detector_backend,
                sort_by_area=True,
                compute_embedding=True,
            )
        except Exception as err:
            logger.warning("Kaynak yüz tespitinde %s hatası (%s); Buffalo-L yedeği deneniyor.", detector_backend, err)
        if not faces and detector_backend != "buffalo_l":
            faces = detector.detect_faces(
                img,
                backend="buffalo_l",
                sort_by_area=True,
                compute_embedding=True,
            )
        if not faces:
            logger.warning("Fotoğrafta yüz tespit edilemedi: %s", path)
            continue
        best = faces[0]
        raw_embeddings.append(best.embedding.astype(np.float32))
        normed_embeddings.append(best.normed_embedding.astype(np.float32))
        area = float(max(1.0, best.bbox[2] - best.bbox[0]) * max(1.0, best.bbox[3] - best.bbox[1]))
        if area > best_area:
            best_area = area
            best_crop_256, _ = warp_face_by_landmark_5(img, best.kps_5, "ffhq_512", (256, 256))

    if not raw_embeddings:
        raise ValueError("Hiçbir kaynak fotoğrafta geçerli yüz tespit edilemedi.")

    mean_raw = np.mean(np.stack(raw_embeddings, axis=0), axis=0)
    mean_normed = np.mean(np.stack(normed_embeddings, axis=0), axis=0)
    mean_normed = mean_normed / (np.linalg.norm(mean_normed) + 1e-8)

    logger.info(
        "'%s' için %d fotoğraftan ortalama kimlik vektörü çıkarıldı.",
        identity_name,
        len(raw_embeddings),
    )
    return SourceIdentity(
        name=identity_name,
        embedding=mean_raw,
        normed_embedding=mean_normed,
        sample_count=len(raw_embeddings),
        reference_crop_256=best_crop_256,
    )

