"""İkinci aşama (FFHQ 512/1024) tam çözünürlüklü yüz restorasyonu: CodeFormer, GPEN-1024/512, RestoreFormer++, KEEP, GFPGAN."""

from collections import deque
import logging
import sys
from typing import Deque, Dict, List, Optional

import cv2
import numpy as np

from backend.core.env_guard import PROJECT_ROOT
from backend.core.model_registry import SingletonModelManager
from backend.engine.face_helper import paste_back, warp_face_by_landmark_5

logger = logging.getLogger("FaceForge.Restorer")

RESTORER_SIZES = {
    "gpen_bfr_1024": 1024,
    "gpen_bfr_512": 512,
    "codeformer": 512,
    "restoreformer_pp": 512,
    "gfpgan_1.4": 512,
    "keep_video": 512,
}


class FaceRestorerEngine:
    """Tüm kareyi asla taramaz; yalnızca hizalanmış 512×512 swapped crop'u netleştirir."""

    def __init__(self, model_manager: Optional[SingletonModelManager] = None) -> None:
        self.manager = model_manager or SingletonModelManager.shared()
        self._temporal_crop_buffers: Dict[str, Deque[np.ndarray]] = {}

    def clear_buffers(self) -> None:
        self._temporal_crop_buffers.clear()

    def _load_keep_model(self):
        import torch
        import diffusers.models.attention as diff_attn
        from diffusers.models.attention_processor import Attention

        class _LegacyCrossAttention(Attention):
            _use_memory_efficient_attention_xformers = False
            _slice_size = None

            def reshape_heads_to_batch_dim(self, tensor):
                return self.head_to_batch_dim(tensor)

            def _attention(self, query, key, value, attention_mask=None):
                scores = self.get_attention_scores(query, key, attention_mask)
                hidden_states = torch.bmm(scores, value)
                return self.batch_to_head_dim(hidden_states)

        diff_attn.CrossAttention = _LegacyCrossAttention

        keep_root = PROJECT_ROOT / "vendor" / "KEEP"
        if not keep_root.exists():
            raise FileNotFoundError(f"KEEP kaynak dizini bulunamadı: {keep_root}")
        if str(keep_root) not in sys.path:
            sys.path.insert(0, str(keep_root))

        from basicsr.utils.registry import ARCH_REGISTRY
        import basicsr.archs.keep_arch  # noqa: F401

        spec = self.manager.registry.get("keep_video")
        ckpt_path = spec.resolved_path()
        if ckpt_path is None:
            raise FileNotFoundError(f"KEEP ağırlık dosyası bulunamadı: {spec.path}")

        net = ARCH_REGISTRY.get("KEEP")(
            img_size=512,
            emb_dim=256,
            dim_embd=512,
            n_head=8,
            n_layers=9,
            codebook_size=1024,
            cft_list=["16", "32", "64"],
            kalman_attn_head_dim=48,
            num_uncertainty_layers=3,
            cfa_list=["16", "32"],
            cfa_nhead=4,
            cfa_dim=256,
            cond=1,
        )
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        net.load_state_dict(ckpt["params_ema"], strict=True)
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        net = net.to(device).eval()
        logger.info("KEEP Video-Aware Face Restorer belleğe yüklendi (device=%s).", device)
        return net, device

    def _restore_onnx_crop(
        self,
        crop_sized_bgr: np.ndarray,
        model_id: str,
        codeformer_weight: float = 0.70,
    ) -> np.ndarray:
        rgb = crop_sized_bgr[:, :, ::-1].astype(np.float32) / 255.0
        blob = ((rgb - 0.5) / 0.5).transpose(2, 0, 1)[None, ...].astype(np.float32)
        sess = self.manager.get_onnx_session(model_id, use_coreml=True)

        inputs = {}
        w_val = float(np.clip(codeformer_weight, 0.0, 1.0))
        for inp in sess.get_inputs():
            if inp.name == "input":
                inputs["input"] = blob
            elif inp.name == "weight":
                inputs["weight"] = np.array([w_val], dtype=np.float64) if len(inp.shape) > 0 else np.array(w_val, dtype=np.float64)

        out = sess.run(None, inputs)[0][0]  # (3, H, W)
        out = np.clip(out, -1.0, 1.0)
        out_hwc = (out.transpose(1, 2, 0) + 1.0) * 0.5
        return np.clip(out_hwc[:, :, ::-1] * 255.0, 0, 255).astype(np.uint8)

    def _restore_keep_crop(self, crop_512_bgr: np.ndarray, track_id: str = "default", window_size: int = 4) -> np.ndarray:
        import torch

        net, device = self.manager.get_custom("restorer:keep_video", self._load_keep_model)

        buf = self._temporal_crop_buffers.setdefault(track_id, deque(maxlen=max(2, window_size)))
        buf.append(crop_512_bgr.copy())
        frames: List[np.ndarray] = list(buf)
        if len(frames) == 1:
            frames = [frames[0], frames[0]]

        tensors = []
        for frame in frames:
            rgb = frame[:, :, ::-1].astype(np.float32) / 255.0
            norm = ((rgb - 0.5) / 0.5).transpose(2, 0, 1)
            tensors.append(torch.from_numpy(norm))

        clip = torch.stack(tensors, dim=0).unsqueeze(0).to(device)  # (1, T, 3, 512, 512)
        with torch.no_grad():
            restored_clip = net(clip, need_upscale=False)  # (1, T, 3, 512, 512)

        last_frame = restored_clip[0, -1].detach().float().cpu().numpy()  # (3, 512, 512)
        last_hwc = np.clip(last_frame.transpose(1, 2, 0) * 0.5 + 0.5, 0.0, 1.0)
        return np.clip(last_hwc[:, :, ::-1] * 255.0, 0, 255).astype(np.uint8)

    def _run_restorer_at_size(
        self,
        crop_sized_bgr: np.ndarray,
        restorer_id: str,
        codeformer_weight: float = 0.70,
        track_id: str = "default",
    ) -> np.ndarray:
        try:
            if restorer_id == "keep_video":
                return self._restore_keep_crop(crop_sized_bgr, track_id=track_id)
            valid_ids = ("gpen_bfr_1024", "gpen_bfr_512", "codeformer", "restoreformer_pp", "gfpgan_1.4")
            target_id = restorer_id if restorer_id in valid_ids else "gpen_bfr_512"
            return self._restore_onnx_crop(crop_sized_bgr, target_id, codeformer_weight=codeformer_weight)
        except Exception as err:
            logger.warning("'%s' restorasyonu hatası (%s); GPEN-512 fallback deneniyor.", restorer_id, err)
            if restorer_id != "gpen_bfr_512" and self.manager.registry.get("gpen_bfr_512").is_available():
                crop_512 = cv2.resize(crop_sized_bgr, (512, 512), interpolation=cv2.INTER_AREA)
                res_512 = self._restore_onnx_crop(crop_512, "gpen_bfr_512")
                target_h, target_w = crop_sized_bgr.shape[:2]
                return res_512 if (target_w == 512 and target_h == 512) else cv2.resize(res_512, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
            return crop_sized_bgr

    def enhance_face_in_frame(
        self,
        working_frame_bgr: np.ndarray,
        target_kps_5: np.ndarray,
        restorer_id: str = "codeformer",
        blend: float = 0.80,
        codeformer_weight: float = 0.70,
        masker=None,
        xseg_mode: str = "ensemble",
        mask_feather: float = 0.30,
        track_id: str = "default",
    ) -> np.ndarray:
        """Swap yapılmış ana kareyi ffhq_512 şablonuyla 512×512 / 1024×1024 keserek tam çözünürlükte netleştirir."""
        if restorer_id in ("none", "", None) or blend <= 0.01:
            return working_frame_bgr

        target_dim = RESTORER_SIZES.get(restorer_id, 512)
        crop_bgr, affine = warp_face_by_landmark_5(
            working_frame_bgr,
            target_kps_5,
            "ffhq_512",
            (target_dim, target_dim),
        )

        restored_crop = self._run_restorer_at_size(
            crop_bgr,
            restorer_id=restorer_id,
            codeformer_weight=codeformer_weight,
            track_id=track_id,
        )

        if masker is not None:
            masks = [masker.build_box_mask((target_dim, target_dim), blur_ratio=mask_feather, padding=(0, 0, 0, 0))]
            xseg_ids = masker.resolve_xseg_ids(xseg_mode=xseg_mode, use_xseg=(xseg_mode != "none"))
            if xseg_ids:
                masks.append(masker.build_xseg_mask(crop_bgr, xseg_model_ids=xseg_ids))
            enh_mask = np.clip(np.minimum.reduce(masks), 0.0, 1.0).astype(np.float32)
        else:
            h, w = target_dim, target_dim
            m = np.ones((h, w), dtype=np.float32)
            pad = max(8, int(w * 0.04))
            m[:pad, :] = 0.0
            m[-pad:, :] = 0.0
            m[:, :pad] = 0.0
            m[:, -pad:] = 0.0
            enh_mask = cv2.GaussianBlur(m, (0, 0), sigmaX=max(4.0, w * mask_feather * 0.12))

        pasted = paste_back(working_frame_bgr, restored_crop, enh_mask, affine)
        alpha = float(np.clip(blend, 0.0, 1.0))
        out = working_frame_bgr.astype(np.float32) * (1.0 - alpha) + pasted.astype(np.float32) * alpha
        return np.clip(out, 0, 255).astype(np.uint8)

    def restore_swapped_crop(
        self,
        crop_bgr: np.ndarray,
        restorer_id: str = "gpen_bfr_512",
        blend: float = 0.70,
        track_id: str = "default",
    ) -> np.ndarray:
        """Hizalanmış swap yüz kesitini netleştirip orijinal boyutuna döndürür (geriye dönük uyumluluk)."""
        if restorer_id in ("none", "", None) or blend <= 0.01:
            return crop_bgr

        orig_h, orig_w = crop_bgr.shape[:2]
        target_dim = RESTORER_SIZES.get(restorer_id, 512)
        crop_sized = crop_bgr if (orig_w == target_dim and orig_h == target_dim) else cv2.resize(
            crop_bgr, (target_dim, target_dim), interpolation=cv2.INTER_CUBIC
        )
        restored_sized = self._run_restorer_at_size(crop_sized, restorer_id=restorer_id, track_id=track_id)
        if orig_w != target_dim or orig_h != target_dim:
            restored_sized = cv2.resize(restored_sized, (orig_w, orig_h), interpolation=cv2.INTER_AREA)

        alpha = float(np.clip(blend, 0.0, 1.0))
        blended = crop_bgr.astype(np.float32) * (1.0 - alpha) + restored_sized.astype(np.float32) * alpha
        return np.clip(blended, 0, 255).astype(np.uint8)
