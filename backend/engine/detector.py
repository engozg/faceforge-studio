"""Yüz tespiti (Buffalo-L / SCRFD / YuNet) ve 512-D ArcFace kimlik vektörü çıkarımı."""

from dataclasses import dataclass
import logging
from typing import List, Optional, Tuple
import warnings

import cv2
import numpy as np

from backend.core.model_registry import COMFY_MODELS, SingletonModelManager
from backend.engine.face_helper import warp_face_by_landmark_5
from backend.engine.landmarker import FaceLandmarkerEngine

logger = logging.getLogger("FaceForge.Detector")


@dataclass
class DetectedFace:
    bbox: np.ndarray  # [x1, y1, x2, y2]
    kps_5: np.ndarray  # (5, 2)
    det_score: float
    embedding: np.ndarray  # (512,)
    normed_embedding: np.ndarray  # (512,) L2-normalize
    landmark_68: Optional[np.ndarray] = None  # (68, 2)
    landmark_106: Optional[np.ndarray] = None  # (106, 2)


class FaceDetectorEngine:
    """Seçilebilir dedektör (buffalo_l veya yunet) ile sıcak yüz tespiti, 68→5 landmark iyileştirme ve gömme çıkarımı."""

    def __init__(self, model_manager: Optional[SingletonModelManager] = None) -> None:
        self.manager = model_manager or SingletonModelManager.shared()
        self.landmarker = FaceLandmarkerEngine(self.manager)
        self._buffalo_app = None
        self._yunet_detector = None

    def _get_buffalo(self):
        if self._buffalo_app is not None:
            return self._buffalo_app

        def _create():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from insightface.app import FaceAnalysis
                import onnxruntime as ort
                from backend.core.onnx_coreml_optimizer import IS_APPLE_SILICON, optimize_onnx_for_coreml

            providers = self.manager.preferred_onnx_providers(use_coreml=True, compute_units="ALL")
            app = FaceAnalysis(
                name="buffalo_l",
                root=str(COMFY_MODELS / "insightface"),
                providers=providers,
                allowed_modules=["detection", "recognition", "landmark_2d_106"],
            )
            app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.25)

            # Tespit modelini CPUAndGPU üzerine alıp Shape->Gather katlama uygula (ANE swapper ile paralel çalışır)
            det_model_file = getattr(getattr(app, "det_model", None), "model_file", None)
            if IS_APPLE_SILICON and det_model_file:
                try:
                    opt_det = optimize_onnx_for_coreml(str(det_model_file), input_shape=(1, 3, 640, 640))
                    det_providers = self.manager.preferred_onnx_providers(
                        use_coreml=True, coreml_format="MLProgram", compute_units="CPUAndGPU"
                    )
                    opts = ort.SessionOptions()
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    app.det_model.session = ort.InferenceSession(opt_det, sess_options=opts, providers=det_providers)
                    logger.info("Buffalo-L det_model CoreML CPUAndGPU grafik optimizasyonuyla yenilendi.")
                except Exception as opt_err:
                    logger.warning("Buffalo-L det_model CoreML optimizasyonu atlandı: %s", opt_err)

            logger.info("InsightFace Buffalo-L belleğe sıcak yüklendi (1x).")
            return app

        self._buffalo_app = self.manager.get_custom("detector:buffalo_l", _create)
        return self._buffalo_app

    def _detect_yunet_onnx(
        self,
        frame_bgr: np.ndarray,
        det_thresh: float,
    ) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        """OpenCV 5.0 FaceDetectorYN uyumsuzluğuna karşı yunet_2023_mar.onnx'i doğrudan CoreML ONNXRuntime ile çalıştırır."""
        h, w = frame_bgr.shape[:2]
        if h <= 0 or w <= 0:
            return []

        input_size = 640
        scale = min(float(input_size) / float(w), float(input_size) / float(h))
        nw = max(1, int(w * scale))
        nh = max(1, int(h * scale))

        pad_img = np.zeros((input_size, input_size, 3), dtype=np.float32)
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        pad_img[:nh, :nw] = resized
        blob = np.ascontiguousarray(pad_img.transpose(2, 0, 1)[None, ...], dtype=np.float32)

        sess = self.manager.get_onnx_session(
            "yunet",
            use_coreml=True,
            compute_units="CPUAndGPU",
            input_shape=(1, 3, input_size, input_size),
        )
        in_name = sess.get_inputs()[0].name
        outs = sess.run(None, {in_name: blob})

        raw_boxes: List[List[float]] = []
        raw_scores: List[float] = []
        raw_kps: List[np.ndarray] = []

        strides = (8, 16, 32)
        for idx, stride in enumerate(strides):
            cls_pred = outs[idx][0].ravel()
            obj_pred = outs[idx + 3][0].ravel()
            reg_pred = outs[idx + 6][0]
            kps_pred = outs[idx + 9][0]

            scores = np.sqrt(np.clip(cls_pred, 0.0, 1.0) * np.clip(obj_pred, 0.0, 1.0))
            keep_indices = np.where(scores >= det_thresh)[0]
            if keep_indices.size == 0:
                continue

            cols = input_size // stride
            for pos in keep_indices:
                r, c = divmod(int(pos), cols)
                cx = (c + float(reg_pred[pos, 0])) * stride / scale
                cy = (r + float(reg_pred[pos, 1])) * stride / scale
                bw = float(np.exp(np.clip(reg_pred[pos, 2], -10.0, 10.0)) * stride / scale)
                bh = float(np.exp(np.clip(reg_pred[pos, 3], -10.0, 10.0)) * stride / scale)
                x1 = max(0.0, cx - bw * 0.5)
                y1 = max(0.0, cy - bh * 0.5)

                kps = kps_pred[pos].reshape(5, 2)
                kps_x = (c + kps[:, 0]) * stride / scale
                kps_y = (r + kps[:, 1]) * stride / scale
                kps_5 = np.stack([kps_x, kps_y], axis=1).astype(np.float32)

                raw_boxes.append([x1, y1, bw, bh])
                raw_scores.append(float(scores[pos]))
                raw_kps.append(kps_5)

        if not raw_boxes:
            return []

        nms_idx = cv2.dnn.NMSBoxes(raw_boxes, raw_scores, float(det_thresh), 0.35)
        if len(nms_idx) == 0:
            return []

        results: List[Tuple[np.ndarray, np.ndarray, float]] = []
        for idx in np.asarray(nms_idx).ravel():
            x1, y1, bw, bh = raw_boxes[int(idx)]
            bbox = np.array([x1, y1, x1 + bw, y1 + bh], dtype=np.float32)
            results.append((bbox, raw_kps[int(idx)], raw_scores[int(idx)]))
        return results

    def _compute_arcface_embedding(self, frame_bgr: np.ndarray, kps_5: np.ndarray) -> np.ndarray:
        crop, _ = warp_face_by_landmark_5(frame_bgr, kps_5, "arcface_112_v2", (112, 112))
        rgb = crop[:, :, ::-1].astype(np.float32)
        blob = (rgb / 127.5 - 1.0).transpose(2, 0, 1)[None, ...].astype(np.float32)

        sess = self.manager.get_onnx_session("arcface_w600k", use_coreml=True)
        in_name = sess.get_inputs()[0].name
        emb = sess.run(None, {in_name: blob})[0][0].astype(np.float32)
        return emb

    def detect_faces(
        self,
        frame_bgr: np.ndarray,
        backend: str = "buffalo_l",
        sort_by_area: bool = True,
        use_landmarker_68: bool = True,
        det_thresh: float = 0.45,
        compute_embedding: bool = True,
    ) -> List[DetectedFace]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        faces_out: List[DetectedFace] = []
        if backend == "yunet":
            detections = self._detect_yunet_onnx(frame_bgr, det_thresh=float(det_thresh))
            for bbox, kps_5, score in detections:
                lm68 = None
                if use_landmarker_68:
                    lm68, refined_kps, _ = self.landmarker.detect_landmark_68(frame_bgr, bbox, fallback_kps_5=kps_5)
                    if refined_kps is not None:
                        kps_5 = refined_kps
                if compute_embedding:
                    emb = self._compute_arcface_embedding(frame_bgr, kps_5)
                    norm_val = np.linalg.norm(emb) + 1e-8
                    normed = emb / norm_val
                else:
                    emb = np.zeros(512, dtype=np.float32)
                    normed = emb
                faces_out.append(
                    DetectedFace(
                        bbox=bbox,
                        kps_5=kps_5,
                        det_score=score,
                        embedding=emb,
                        normed_embedding=normed,
                        landmark_68=lm68,
                    )
                )
        else:
            app = self._get_buffalo()
            if not compute_embedding and hasattr(app, "det_model"):
                bboxes, kpss = app.det_model.detect(frame_bgr, max_num=0, metric="default")
                for i in range(len(bboxes)):
                    score = float(bboxes[i][4])
                    if score < det_thresh:
                        continue
                    bbox = np.asarray(bboxes[i][:4], dtype=np.float32)
                    kps_5 = np.asarray(kpss[i], dtype=np.float32)
                    l68 = None
                    if use_landmarker_68:
                        det_lm68, refined_kps, _ = self.landmarker.detect_landmark_68(frame_bgr, bbox, fallback_kps_5=kps_5)
                        if det_lm68 is not None:
                            l68 = det_lm68
                        if refined_kps is not None:
                            kps_5 = refined_kps
                    zeros = np.zeros(512, dtype=np.float32)
                    faces_out.append(
                        DetectedFace(
                            bbox=bbox,
                            kps_5=kps_5,
                            det_score=score,
                            embedding=zeros,
                            normed_embedding=zeros,
                            landmark_68=l68,
                        )
                    )
            else:
                raw_faces = app.get(frame_bgr)
                for f in raw_faces:
                    if float(f.det_score) < det_thresh:
                        continue
                    bbox = np.asarray(f.bbox, dtype=np.float32)
                    kps_5 = np.asarray(f.kps, dtype=np.float32)
                    emb = np.asarray(f.embedding, dtype=np.float32)
                    normed = np.asarray(f.normed_embedding, dtype=np.float32)
                    l68 = getattr(f, "landmark_3d_68", None)
                    if l68 is not None:
                        l68 = np.asarray(l68[:, :2], dtype=np.float32)
                    l106 = getattr(f, "landmark_2d_106", None)
                    if l106 is not None:
                        l106 = np.asarray(l106, dtype=np.float32)
                    if use_landmarker_68:
                        det_lm68, refined_kps, _ = self.landmarker.detect_landmark_68(frame_bgr, bbox, fallback_kps_5=kps_5)
                        if det_lm68 is not None:
                            l68 = det_lm68
                        if refined_kps is not None:
                            kps_5 = refined_kps
                    faces_out.append(
                        DetectedFace(
                            bbox=bbox,
                            kps_5=kps_5,
                            det_score=float(f.det_score),
                            embedding=emb,
                            normed_embedding=normed,
                            landmark_68=l68,
                            landmark_106=l106,
                        )
                    )

        if sort_by_area:
            faces_out.sort(
                key=lambda item: float(max(0.0, item.bbox[2] - item.bbox[0]) * max(0.0, item.bbox[3] - item.bbox[1])),
                reverse=True,
            )
        return faces_out

