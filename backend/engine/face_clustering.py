"""Videodaki ve fotoğraflardaki benzersiz kişileri tespit edip A→X, B→Y eşleme profilleri üreten modül."""

import base64
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Dict, List, Optional

import cv2
import numpy as np

from backend.engine.detector import DetectedFace, FaceDetectorEngine
from backend.engine.identity_embedder import cosine_similarity

logger = logging.getLogger("FaceForge.Clustering")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}


def _load_image_bgr(image_path: str) -> np.ndarray:
    """Standart ve macOS HEIC/HEIF fotoğraflarını BGR numpy dizisi olarak yükler."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Fotoğraf dosyası bulunamadı: {image_path}")

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is not None:
        return img

    # macOS .heic / .heif dosyaları için yerel sips dönüştürme yedeği
    if path.suffix.lower() in {".heic", ".heif"} or os.path.exists("/usr/bin/sips"):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_png = os.path.join(tmpdir, "decoded.png")
            proc = subprocess.run(
                ["/usr/bin/sips", "-s", "format", "png", str(path), "--out", tmp_png],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and os.path.exists(tmp_png):
                converted = cv2.imread(tmp_png, cv2.IMREAD_COLOR)
                if converted is not None:
                    return converted

    raise RuntimeError(f"Fotoğraf okunamadı veya desteklenmeyen biçim: {image_path}")


@dataclass
class PersonCluster:
    cluster_id: str
    label: str
    centroid_embedding: np.ndarray
    thumbnail_jpeg_b64: str
    appearance_count: int
    sample_timestamps_sec: List[float] = field(default_factory=list)


class VideoFaceClusterer:
    """Disk'e geçici PNG yazmadan örnek kareler üzerinde kişi profilleri çıkarır."""

    def __init__(self, detector: FaceDetectorEngine) -> None:
        self.detector = detector

    def analyze_video_identities(
        self,
        video_path: str,
        sample_frames: int = 24,
        similarity_threshold: float = 0.42,
        detector_backend: str = "buffalo_l",
    ) -> dict:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Video dosyası açılamadı: {video_path}")

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            duration = total_frames / fps if (total_frames > 0 and fps > 0) else 0.0

            if total_frames <= 0:
                indices = list(range(sample_frames))
            else:
                step = max(1, total_frames // max(1, sample_frames))
                indices = list(range(0, total_frames, step))[:sample_frames]

            clusters: List[PersonCluster] = []
            embeddings_bank: Dict[str, List[np.ndarray]] = {}
            best_area_map: Dict[str, float] = {}

            for idx in indices:
                if total_frames > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue

                timestamp = idx / fps if fps > 0 else 0.0
                faces = self.detector.detect_faces(frame, backend=detector_backend)

                for face in faces:
                    area = float(max(1.0, face.bbox[2] - face.bbox[0]) * max(1.0, face.bbox[3] - face.bbox[1]))
                    matched_cluster: Optional[PersonCluster] = None
                    best_sim = -1.0

                    for cl in clusters:
                        sim = cosine_similarity(face.normed_embedding, cl.centroid_embedding)
                        if sim >= similarity_threshold and sim > best_sim:
                            best_sim = sim
                            matched_cluster = cl

                    if matched_cluster is None:
                        cid = f"person_{len(clusters) + 1}"
                        thumb_b64 = _encode_face_thumbnail(frame, face.bbox)
                        new_cluster = PersonCluster(
                            cluster_id=cid,
                            label=f"Kişi {len(clusters) + 1}",
                            centroid_embedding=face.normed_embedding.copy(),
                            thumbnail_jpeg_b64=thumb_b64,
                            appearance_count=1,
                            sample_timestamps_sec=[round(timestamp, 2)],
                        )
                        clusters.append(new_cluster)
                        embeddings_bank[cid] = [face.normed_embedding.copy()]
                        best_area_map[cid] = area
                    else:
                        cid = matched_cluster.cluster_id
                        embeddings_bank[cid].append(face.normed_embedding.copy())
                        mean_vec = np.mean(np.stack(embeddings_bank[cid], axis=0), axis=0)
                        matched_cluster.centroid_embedding = mean_vec / (np.linalg.norm(mean_vec) + 1e-8)
                        matched_cluster.appearance_count += 1
                        matched_cluster.sample_timestamps_sec.append(round(timestamp, 2))
                        if area > best_area_map[cid]:
                            best_area_map[cid] = area
                            matched_cluster.thumbnail_jpeg_b64 = _encode_face_thumbnail(frame, face.bbox)

            return {
                "video_path": video_path,
                "width": width,
                "height": height,
                "fps": round(fps, 3),
                "total_frames": total_frames,
                "duration_sec": round(duration, 2),
                "clusters": [
                    {
                        "cluster_id": cl.cluster_id,
                        "label": cl.label,
                        "appearance_count": cl.appearance_count,
                        "thumbnail_b64": cl.thumbnail_jpeg_b64,
                        "centroid": cl.centroid_embedding.tolist(),
                        "timestamps_sec": cl.sample_timestamps_sec[:10],
                    }
                    for cl in clusters
                ],
            }
        finally:
            cap.release()

    def analyze_image_identities(
        self,
        image_path: str,
        detector_backend: str = "buffalo_l",
    ) -> dict:
        """Tek bir fotoğraftaki tüm yüzleri tespit edip kişi kartları döndürür."""
        frame = _load_image_bgr(image_path)
        height, width = frame.shape[:2]
        faces = self.detector.detect_faces(frame, backend=detector_backend, sort_by_area=True)

        clusters = []
        for idx, face in enumerate(faces, start=1):
            clusters.append(
                {
                    "cluster_id": f"person_{idx}",
                    "label": f"Kişi {idx}",
                    "appearance_count": 1,
                    "thumbnail_b64": _encode_face_thumbnail(frame, face.bbox),
                    "centroid": face.normed_embedding.tolist(),
                    "timestamps_sec": [0.0],
                }
            )

        return {
            "video_path": image_path,
            "width": int(width),
            "height": int(height),
            "fps": 1.0,
            "total_frames": 1,
            "duration_sec": 0.0,
            "clusters": clusters,
        }


def _encode_face_thumbnail(frame_bgr: np.ndarray, bbox: np.ndarray, size: int = 128) -> str:
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    pad_x, pad_y = int(bw * 0.25), int(bh * 0.25)
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_y)
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        crop = frame_bgr
    thumb = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return ""
    return base64.b64encode(encoded.tobytes()).decode("ascii")

