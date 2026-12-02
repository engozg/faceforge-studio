"""FaceForge Studio Faz 0-3 kapsamlı doğrulama ve M5 Max canlı performans testleri."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.env_guard import install_dylib_import_guard, resolve_ffmpeg_executable, verify_cv2_isolation, verify_videotoolbox_support
install_dylib_import_guard()

import cv2
import numpy as np

from backend.core.model_registry import ModelRegistry, SingletonModelManager
from backend.engine.detector import FaceDetectorEngine
from backend.engine.face_clustering import VideoFaceClusterer
from backend.engine.identity_embedder import blend_source_identities, cosine_similarity
from backend.engine.temporal_stabilizer import TemporalFaceStabilizer
from backend.video.stream_pipeline import FaceSwapPipeline, PersonMappingConfig, SwapPipelineConfig


SRC_FACE_PATH = "/Users/enginozguz/ComfyUI-Shared/input/fashion_campaign_refs/face_identity.png"
TGT_FACE_PATH = "/Users/enginozguz/ComfyUI-Shared/input/fashion_campaign_refs/still_candidate.png"


class BackendPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manager = SingletonModelManager.shared()
        cls.registry = cls.manager.registry
        cls.pipeline = FaceSwapPipeline(cls.manager)

    def test_01_env_guard_blocks_pyav_and_ffmpeg_videotoolbox_ready(self) -> None:
        iso = verify_cv2_isolation()
        self.assertTrue(iso["safe"])
        self.assertTrue(iso["pyav_blocked"])

        vt = verify_videotoolbox_support()
        self.assertTrue(vt["h264_videotoolbox"])
        self.assertTrue(vt["hevc_videotoolbox"])

    def test_02_model_registry_exact_paths_available(self) -> None:
        required = [
            "inswapper_128",
            "hyperswap_1a_256",
            "hyperswap_1b_256",
            "hyperswap_1c_256",
            "simswap_512",
            "alphaface_256",
            "ghost_1_256",
            "uniface_256",
            "buffalo_l",
            "yunet",
            "2dfan4",
            "peppa_wutz",
            "fan_68_5",
            "arcface_w600k",
            "xseg_1",
            "xseg_2",
            "xseg_3",
            "bisenet_34",
            "bisenet_18",
            "sam2_small",
            "keep_video",
            "gpen_bfr_512",
            "gpen_bfr_1024",
            "codeformer",
            "restoreformer_pp",
            "gfpgan_1.4",
            "fran",
            "live_portrait_generator",
        ]
        for mid in required:
            self.assertTrue(self.registry.get(mid).is_available(), f"Model eksik: {mid}")

    def test_03_one_euro_stabilizer_reduces_jitter(self) -> None:
        stab = TemporalFaceStabilizer(fps=30.0)
        base_kps = np.array([[100, 100], [150, 100], [125, 130], [105, 160], [145, 160]], dtype=np.float32)
        noisy_outs = []
        rng = np.random.default_rng(42)
        for i in range(10):
            noise = rng.normal(0.0, 2.5, size=(5, 2)).astype(np.float32)
            _, sm = stab.smooth("p1", np.array([80, 70, 180, 190], dtype=np.float32), base_kps + noise)
            noisy_outs.append(np.std(sm - base_kps))
        self.assertLess(noisy_outs[-1], 2.5)

    def test_04_all_swappers_and_restorers_on_real_faces(self) -> None:
        if not (os.path.exists(SRC_FACE_PATH) and os.path.exists(TGT_FACE_PATH)):
            self.skipTest("Referans test yüzleri bulunamadı")

        tgt_img = cv2.imread(TGT_FACE_PATH)
        src_id = blend_source_identities([SRC_FACE_PATH], self.pipeline.detector)

        swappers = ["inswapper_128", "hyperswap_1a_256", "simswap_512", "alphaface_256", "ghost_1_256", "uniface_256"]
        for swap_id in swappers:
            cfg = SwapPipelineConfig(
                swapper_model=swap_id,
                pixel_boost="512x512",
                restorer_model="codeformer" if swap_id == "inswapper_128" else "none",
                xseg_mode="xseg_1",
                use_bisenet=True,
                use_lab_color=True,
                use_temporal_smoothing=False,
            )
            t0 = time.perf_counter()
            out_img, count = self.pipeline.process_frame(tgt_img, cfg, [], src_id)
            ms = (time.perf_counter() - t0) * 1000.0
            self.assertGreaterEqual(count, 1, f"{swap_id} yüz değiştiremedi")
            self.assertEqual(out_img.shape, tgt_img.shape)
            print(f"[Benchmark Swapper+PixelBoost] {swap_id}: {ms:.1f} ms")

        for rest_id in ["codeformer", "restoreformer_pp", "gpen_bfr_1024"]:
            cfg_rest = SwapPipelineConfig(
                swapper_model="hyperswap_1a_256",
                pixel_boost="512x512",
                restorer_model=rest_id,
                xseg_mode="ensemble",
                use_temporal_smoothing=False,
            )
            t0 = time.perf_counter()
            out_rest, count_rest = self.pipeline.process_frame(tgt_img, cfg_rest, [], src_id)
            ms_rest = (time.perf_counter() - t0) * 1000.0
            self.assertGreaterEqual(count_rest, 1)
            self.assertEqual(out_rest.shape, tgt_img.shape)
            print(f"[Benchmark FFHQ-2nd-Stage Restorer] {rest_id}: {ms_rest:.1f} ms")

        # KEEP MPS Video Restorer + FRAN Age + LivePortrait + Area Mask kontrolü
        cfg_full = SwapPipelineConfig(
            swapper_model="alphaface_256",
            pixel_boost="512x512",
            restorer_model="keep_video",
            restorer_blend=0.70,
            age_delta=15,
            expression_restore=0.5,
            xseg_mode="ensemble",
            area_mask_mode="full",
            use_bisenet=True,
        )
        t0 = time.perf_counter()
        out_full, count_full = self.pipeline.process_frame(tgt_img, cfg_full, [], src_id)
        ms_full = (time.perf_counter() - t0) * 1000.0
        self.assertGreaterEqual(count_full, 1)
        self.assertEqual(out_full.shape, tgt_img.shape)
        print(f"[Benchmark AlphaFace512 + KEEP(MPS) + XSegEnsemble+BiSeNet + LivePortrait + FRAN]: {ms_full:.1f} ms")

    def test_05_zero_disk_videotoolbox_stream_pipeline(self) -> None:
        if not (os.path.exists(SRC_FACE_PATH) and os.path.exists(TGT_FACE_PATH)):
            self.skipTest("Referans test yüzleri bulunamadı")

        tgt_img = cv2.imread(TGT_FACE_PATH)
        src_id = blend_source_identities([SRC_FACE_PATH], self.pipeline.detector)
        ffmpeg_exe = resolve_ffmpeg_executable()

        with tempfile.TemporaryDirectory() as tmpdir:
            in_mp4 = os.path.join(tmpdir, "sample_in.mp4")
            out_mp4 = os.path.join(tmpdir, "sample_out.mp4")

            # Kısa 15 kare sentetik hedef video üret (orijinal yüz görselinden + ses iziyle)
            h, w = tgt_img.shape[:2]
            even_w = w if w % 2 == 0 else w - 1
            even_h = h if h % 2 == 0 else h - 1
            frame_resized = tgt_img[:even_h, :even_w]
            raw_bytes = np.ascontiguousarray(frame_resized).tobytes()

            gen_cmd = [
                str(ffmpeg_exe), "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{even_w}x{even_h}", "-r", "15", "-i", "-",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                "-c:v", "h264_videotoolbox", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", in_mp4,
            ]
            p = subprocess.Popen(gen_cmd, stdin=subprocess.PIPE)
            assert p.stdin is not None
            for _ in range(15):
                p.stdin.write(raw_bytes)
            p.stdin.close()
            self.assertEqual(p.wait(), 0)

            cfg = SwapPipelineConfig(
                swapper_model="hyperswap_1a_256",
                restorer_model="gpen_bfr_512",
                use_xseg=True,
                use_bisenet=True,
                use_lab_color=True,
                use_temporal_smoothing=True,
            )
            stats = self.pipeline.process_video_stream(in_mp4, out_mp4, cfg, [], src_id)
            self.assertTrue(os.path.exists(out_mp4))
            self.assertEqual(stats["processed_frames"], 15)
            self.assertGreater(os.path.getsize(out_mp4), 10000)
            print(f"[Benchmark Zero-Disk Stream 15 kare] {stats}")

    def test_06_photo_face_swap_analyze_and_export(self) -> None:
        if not (os.path.exists(SRC_FACE_PATH) and os.path.exists(TGT_FACE_PATH)):
            self.skipTest("Referans test yüzleri bulunamadı")

        tgt_img = cv2.imread(TGT_FACE_PATH)
        src_id = blend_source_identities([SRC_FACE_PATH], self.pipeline.detector)
        clusterer = VideoFaceClusterer(self.pipeline.detector)
        analysis = clusterer.analyze_image_identities(TGT_FACE_PATH, detector_backend="buffalo_l")

        self.assertEqual(analysis["total_frames"], 1)
        self.assertEqual(analysis["fps"], 1.0)
        self.assertGreaterEqual(len(analysis["clusters"]), 1)
        first_person = analysis["clusters"][0]
        self.assertTrue(len(first_person["thumbnail_b64"]) > 0)

        mapping = PersonMappingConfig(
            centroid=np.asarray(first_person["centroid"], dtype=np.float32),
            source_identity=src_id,
            label=first_person["label"],
        )
        cfg = SwapPipelineConfig(
            swapper_model="hyperswap_1a_256",
            pixel_boost="512x512",
            restorer_model="codeformer",
            codeformer_weight=0.70,
            restorer_blend=0.80,
            use_landmarker_68=True,
            xseg_mode="ensemble",
            use_bisenet=True,
            use_lab_color=True,
            sharpen_amount=0.15,
            use_temporal_smoothing=False,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_png = os.path.join(tmpdir, "photo_swap_out.png")
            res = self.pipeline.swap_photo(
                image_path=TGT_FACE_PATH,
                output_path=out_png,
                config=cfg,
                mappings=[mapping],
                default_source=None,
            )
            self.assertGreaterEqual(res["swapped_faces"], 1)
            self.assertTrue(os.path.exists(out_png))
            saved_img = cv2.imread(out_png)
            self.assertIsNotNone(saved_img)
            self.assertEqual(saved_img.shape[:2], tgt_img.shape[:2])
            out_faces = self.pipeline.detector.detect_faces(saved_img)
            self.assertGreaterEqual(len(out_faces), 1)
            sim = cosine_similarity(out_faces[0].normed_embedding, src_id.normed_embedding)
            self.assertGreaterEqual(sim, 0.50, f"Yüz değiştirme kimlik benzerliği düşük: {sim:.3f}")
            print(f"[Benchmark Photo Swap PNG] {res['swapped_faces']} yüz, {res['elapsed_ms']} ms, sim={sim:.3f}")


if __name__ == "__main__":
    unittest.main()

