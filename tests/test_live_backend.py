"""LiveSwap Studio / FaceForge Canlı Kamera arka uç, Restyle, Referans Kütüphanesi ve WebSocket akış testleri."""

import asyncio
from pathlib import Path
import sys
import tempfile
import unittest

from aiohttp.test_utils import AioHTTPTestCase
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.env_guard import install_dylib_import_guard
install_dylib_import_guard()

from backend.core.model_registry import SingletonModelManager
from backend.core.onnx_coreml_optimizer import optimize_onnx_for_coreml
from backend.engine.color_harmonizer import apply_affine_poisson_blend
from backend.live.live_engine import (
    LiveRealtimeEngine,
    pack_live_request,
    pack_live_response,
    unpack_live_request,
    unpack_live_response,
)
from backend.live.reference_library import ReferenceFaceLibrary
from backend.live.restyle_engine import LocalRestyleEngine, RESTYLE_PRESETS
from backend.server import create_app
from backend.video.stream_pipeline import FaceSwapPipeline


def _make_sample_bgr(width: int = 320, height: int = 180) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :, 0] = 40
    img[:, :, 1] = 110
    img[:, :, 2] = 180
    cv2.circle(img, (width // 2, height // 2), 45, (210, 195, 175), -1)
    cv2.rectangle(img, (20, 20), (90, 90), (20, 220, 120), 3)
    return img


class LiveModuleUnitTests(unittest.TestCase):
    def test_all_local_restyle_presets_preserve_shape_and_dtype(self) -> None:
        engine = LocalRestyleEngine()
        sample = _make_sample_bgr(320, 180)

        for preset in RESTYLE_PRESETS:
            out = engine.apply_style(sample, preset.id, intensity=0.80)
            self.assertEqual(out.shape, sample.shape, f"Boyut uyuşmazlığı: {preset.id}")
            self.assertEqual(out.dtype, np.uint8, f"Dtype uyuşmazlığı: {preset.id}")
            if preset.id == "none":
                self.assertTrue(np.array_equal(out, sample))
            else:
                diff = float(np.mean(np.abs(out.astype(np.float32) - sample.astype(np.float32))))
                self.assertGreater(diff, 0.5, f"Stil görseli değiştirmedi: {preset.id}")

    def test_reference_library_add_list_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            lib = ReferenceFaceLibrary(base_dir=Path(tmpdir))
            sample_img = Path(tmpdir) / "ref_test.png"
            cv2.imwrite(str(sample_img), _make_sample_bgr(240, 240))

            added = lib.add_item("Test Kimliği", [str(sample_img)])
            self.assertEqual(added["name"], "Test Kimliği")
            self.assertTrue(len(added["thumbnail_b64"]) > 20)

            listed = lib.list_items()
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["id"], added["id"])

            deleted = lib.delete_item(added["id"])
            self.assertTrue(deleted)
            self.assertEqual(len(lib.list_items()), 0)

    def test_binary_frame_protocol_roundtrip(self) -> None:
        payload = b"ornek-jpeg-verisi"
        req_pkt = pack_live_request(payload, flags=0, width=640, height=360)
        flags, w, h, raw = unpack_live_request(req_pkt)
        self.assertEqual((flags, w, h, raw), (0, 640, 360, payload))

        resp_pkt = pack_live_response(payload, width=640, height=360, elapsed_ms=14.25, swapped_faces=1, fps=29.5)
        meta, raw_resp = unpack_live_response(resp_pkt)
        self.assertEqual(raw_resp, payload)
        self.assertEqual(meta["width"], 640)
        self.assertEqual(meta["height"], 360)
        self.assertEqual(meta["swapped_faces"], 1)
        self.assertAlmostEqual(meta["elapsed_ms"], 14.25, places=2)
        self.assertAlmostEqual(meta["fps"], 29.5, places=1)

    def test_yunet_onnx_realtime_face_swap_and_recovery(self) -> None:
        ref_path = "/Users/enginozguz/Downloads/images.jpeg"
        if not Path(ref_path).is_file():
            ref_path = "/Users/enginozguz/ComfyUI-Shared/input/fashion_campaign_refs/face_identity.png"
        tgt_path = "/Users/enginozguz/ComfyUI-Shared/input/fashion_campaign_refs/still_candidate.png"
        if not (Path(ref_path).is_file() and Path(tgt_path).is_file()):
            self.skipTest("Gerçek yüz test görselleri bulunamadı.")

        pipe = FaceSwapPipeline(SingletonModelManager.shared())
        live = LiveRealtimeEngine(pipe)

        # Hatalı kaynak dosya sonrası yapılandırma kilitlenmemeli
        with self.assertRaises(ValueError):
            live.update_config({"source_image_paths": ["/olmayan/dosya.jpg"], "detector_backend": "yunet"})

        cfg = live.update_config(
            {
                "detector_backend": "yunet",
                "swapper_model": "simswap_512",
                "face_swap_enabled": True,
                "source_image_paths": [ref_path],
            }
        )
        self.assertEqual(cfg["source_image_paths"], [ref_path])
        self.assertIsNotNone(live._source_identity)

        tgt_bgr = cv2.imread(tgt_path)
        out_bgr, meta = live.process_live_bgr(tgt_bgr)
        self.assertEqual(out_bgr.shape, tgt_bgr.shape)
        self.assertGreaterEqual(meta["swapped_faces"], 1)
        diff = float(np.mean(np.abs(out_bgr.astype(np.float32) - tgt_bgr.astype(np.float32))))
        self.assertGreater(diff, 0.2)

    def test_coreml_onnx_optimizer_preserves_original_and_emap(self) -> None:
        import onnx
        from onnx import numpy_helper

        mgr = SingletonModelManager.shared()
        with tempfile.TemporaryDirectory() as tmpdir:
            inswapper_path = mgr.registry.get("inswapper_128").resolved_path()
            self.assertIsNotNone(inswapper_path)
            orig_mtime = inswapper_path.stat().st_mtime_ns
            opt_inswapper = optimize_onnx_for_coreml(
                str(inswapper_path),
                input_shape=(1, 3, 128, 128),
                cache_dir=Path(tmpdir),
            )
            self.assertEqual(inswapper_path.stat().st_mtime_ns, orig_mtime)
            self.assertTrue(Path(opt_inswapper).is_file())
            if opt_inswapper != str(inswapper_path):
                loaded = onnx.load(opt_inswapper)
                self.assertEqual(numpy_helper.to_array(loaded.graph.initializer[-1]).shape, (512, 512))

            det_10g = Path("/Users/enginozguz/ComfyUI-Shared/models/insightface/models/buffalo_l/det_10g.onnx")
            if det_10g.is_file():
                opt_det = optimize_onnx_for_coreml(
                    str(det_10g),
                    input_shape=(1, 3, 640, 640),
                    cache_dir=Path(tmpdir),
                )
                self.assertTrue(Path(opt_det).is_file())

    def test_affine_poisson_blend_preserves_shape_and_bounds(self) -> None:
        orig = _make_sample_bgr(320, 240)
        swapped = orig.copy()
        cv2.circle(swapped, (160, 120), 40, (240, 180, 150), -1)
        affine = np.array([[1.0, 0.0, -32.0], [0.0, 1.0, 8.0]], dtype=np.float32)
        blended = apply_affine_poisson_blend(swapped, orig, affine, (128, 128))
        self.assertEqual(blended.shape, orig.shape)
        self.assertEqual(blended.dtype, np.uint8)

        # Sınır dışı taşma durumlarında sessizce çökmeden iade etmeli
        oob_affine = np.array([[1.0, 0.0, 400.0], [0.0, 1.0, 400.0]], dtype=np.float32)
        oob_out = apply_affine_poisson_blend(swapped, orig, oob_affine, (128, 128))
        self.assertEqual(oob_out.shape, orig.shape)


class LiveServerEndpointsTest(AioHTTPTestCase):
    async def get_application(self):
        return create_app()

    async def test_live_endpoints_and_websocket_stream(self) -> None:
        # 1) /live/presets
        resp = await self.client.request("GET", "/live/presets")
        self.assertEqual(resp.status, 200)
        presets_json = await resp.json()
        self.assertGreaterEqual(len(presets_json["performance_presets"]), 3)
        self.assertGreaterEqual(len(presets_json["restyle_presets"]), 8)

        # 2) /live/config güncelle (Face-Swap kapalı + Sinematik Restyle açık)
        cfg_resp = await self.client.request(
            "POST",
            "/live/config",
            json={
                "face_swap_enabled": False,
                "restyle_preset": "cinematic",
                "restyle_intensity": 0.90,
                "mirror_output": True,
            },
        )
        self.assertEqual(cfg_resp.status, 200)
        cfg_data = await cfg_resp.json()
        self.assertEqual(cfg_data["config"]["restyle_preset"], "cinematic")
        self.assertTrue(cfg_data["config"]["mirror_output"])

        # 3) /live/frame REST kare testi
        sample = _make_sample_bgr(320, 180)
        _, jpg = cv2.imencode(".jpg", sample, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        frame_resp = await self.client.request(
            "POST",
            "/live/frame",
            data=jpg.tobytes(),
            headers={"Content-Type": "image/jpeg"},
        )
        self.assertEqual(frame_resp.status, 200)
        out_bytes = await frame_resp.read()
        self.assertGreater(len(out_bytes), 500)
        self.assertIn("X-Elapsed-Ms", frame_resp.headers)

        # 4) /live/ws ikili WebSocket kare testi
        async with self.client.ws_connect("/live/ws") as ws:
            req_pkt = pack_live_request(jpg.tobytes(), flags=0, width=320, height=180)
            await ws.send_bytes(req_pkt)
            msg = await ws.receive_bytes()
            meta, out_jpg = unpack_live_response(msg)
            self.assertEqual(meta["width"], 320)
            self.assertEqual(meta["height"], 180)
            decoded = cv2.imdecode(np.frombuffer(out_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(decoded)
            self.assertEqual(decoded.shape, (180, 320, 3))

        # 5) /live/stats
        stats_resp = await self.client.request("GET", "/live/stats")
        self.assertEqual(stats_resp.status, 200)
        stats = await stats_resp.json()
        self.assertGreaterEqual(stats["frames_processed"], 2)


if __name__ == "__main__":
    unittest.main()
