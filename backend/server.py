"""Swift/AppKit masaüstü arayüzü ile konuşan kalıcı Singleton Warm Engine HTTP sunucusu (aiohttp)."""

import asyncio
import base64
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional
import uuid

from backend.core.env_guard import install_dylib_import_guard, verify_cv2_isolation, verify_videotoolbox_support
install_dylib_import_guard()

from aiohttp import WSMsgType, web
import cv2
import numpy as np

from backend.core.model_registry import SingletonModelManager
from backend.engine.face_clustering import IMAGE_EXTENSIONS, VideoFaceClusterer
from backend.engine.identity_embedder import SourceIdentity, blend_source_identities
from backend.live.live_engine import (
    LIVE_PERFORMANCE_PRESETS,
    LiveRealtimeEngine,
    pack_live_response,
    unpack_live_request,
)
from backend.live.reference_library import ReferenceFaceLibrary
from backend.live.restyle_engine import LocalRestyleEngine
from backend.video.stream_pipeline import FaceSwapPipeline, PersonMappingConfig, SwapPipelineConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("FaceForge.Server")


@dataclass
class JobState:
    job_id: str
    video_path: str
    output_path: str
    status: str = "queued"  # queued | running | completed | failed | cancelled
    processed_frames: int = 0
    total_frames: int = 0
    fps: float = 0.0
    error: Optional[str] = None
    elapsed_sec: float = 0.0
    cancelled: bool = False


class StudioServerState:
    def __init__(self) -> None:
        self.manager = SingletonModelManager.shared()
        self.pipeline = FaceSwapPipeline(self.manager)
        self.clusterer = VideoFaceClusterer(self.pipeline.detector)
        self.live_engine = LiveRealtimeEngine(self.pipeline)
        self.reference_library = ReferenceFaceLibrary()
        self.jobs: Dict[str, JobState] = {}
        self.jobs_lock = threading.Lock()
        self._identity_cache: Dict[str, SourceIdentity] = {}
        saved_refs = self.reference_library.list_items()
        if saved_refs:
            try:
                self.live_engine.update_config({"source_image_paths": saved_refs[0]["image_paths"]})
            except Exception as err:
                logger.warning("Başlangıç referans yüzü yüklenemedi: %s", err)

    def resolve_source_identity(self, image_paths: List[str], detector_backend: str) -> SourceIdentity:
        cache_key = f"{detector_backend}::" + "|".join(image_paths)
        if cache_key not in self._identity_cache:
            self._identity_cache[cache_key] = blend_source_identities(
                image_paths,
                detector=self.pipeline.detector,
                detector_backend=detector_backend,
            )
        return self._identity_cache[cache_key]

    def build_config_and_mappings(self, payload: dict):
        cfg = SwapPipelineConfig(
            swapper_model=payload.get("swapper_model", "hyperswap_1a_256"),
            pixel_boost=payload.get("pixel_boost", "512x512"),
            detector_backend=payload.get("detector_backend", "buffalo_l"),
            use_landmarker_68=bool(payload.get("use_landmarker_68", True)),
            det_thresh=float(payload.get("det_thresh", 0.45)),
            restorer_model=payload.get("restorer_model", "codeformer"),
            restorer_blend=float(payload.get("restorer_blend", 0.80)),
            codeformer_weight=float(payload.get("codeformer_weight", 0.70)),
            identity_strength=float(payload.get("identity_strength", 0.50)),
            use_xseg=bool(payload.get("use_xseg", True)),
            xseg_mode=payload.get("xseg_mode", "ensemble"),
            use_bisenet=bool(payload.get("use_bisenet", True)),
            bisenet_model=payload.get("bisenet_model", "bisenet_34"),
            use_sam2=bool(payload.get("use_sam2", False)),
            preserve_glasses=bool(payload.get("preserve_glasses", True)),
            preserve_eyes=bool(payload.get("preserve_eyes", False)),
            preserve_mouth=bool(payload.get("preserve_mouth", False)),
            area_mask_mode=payload.get("area_mask_mode", "full"),
            mask_feather=float(payload.get("mask_feather", 0.30)),
            mask_padding=int(payload.get("mask_padding", 4)),
            use_lab_color=bool(payload.get("use_lab_color", True)),
            lab_color_strength=float(payload.get("lab_color_strength", 0.35)),
            use_poisson_blend=bool(payload.get("use_poisson_blend", False)),
            sharpen_amount=float(payload.get("sharpen_amount", 0.15)),
            use_temporal_smoothing=bool(payload.get("use_temporal_smoothing", True)),
            age_delta=int(payload.get("age_delta", 0)),
            expression_restore=float(payload.get("expression_restore", 0.0)),
            similarity_threshold=float(payload.get("similarity_threshold", 0.40)),
            swap_unmapped_largest=bool(payload.get("swap_unmapped_largest", True)),
            video_encoder=payload.get("video_encoder", "h264_videotoolbox"),
        )

        default_paths = payload.get("source_image_paths") or []
        default_source = self.resolve_source_identity(default_paths, cfg.detector_backend) if default_paths else None

        mappings: List[PersonMappingConfig] = []
        for entry in payload.get("person_mappings", []):
            src_paths = entry.get("source_image_paths") or default_paths
            centroid = entry.get("centroid")
            if src_paths and centroid:
                src_id = self.resolve_source_identity(src_paths, cfg.detector_backend)
                mappings.append(
                    PersonMappingConfig(
                        centroid=np.asarray(centroid, dtype=np.float32),
                        source_identity=src_id,
                        label=entry.get("label", "Kişi"),
                    )
                )

        return cfg, mappings, default_source


async def handle_health(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    return web.json_response(
        {
            "status": "ok",
            "loaded_models": state.manager.loaded_keys(),
            "cv2_isolation": verify_cv2_isolation(),
            "videotoolbox": verify_videotoolbox_support(),
            "lipsync": state.pipeline.creative.lipsync_status(),
        }
    )


async def handle_models(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    return web.json_response({"models": state.manager.registry.summary()})


async def handle_download_model(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    payload = await request.json()
    model_id = payload.get("model_id", "")
    loop = asyncio.get_running_loop()
    try:
        path = await loop.run_in_executor(None, state.pipeline.creative.download_lipsync_weights, model_id)
        return web.json_response({"ok": True, "model_id": model_id, "path": path})
    except Exception as err:
        return web.json_response({"ok": False, "error": str(err)}, status=400)


def _is_image_path(path_str: str) -> bool:
    return bool(path_str) and Path(path_str).suffix.lower() in IMAGE_EXTENSIONS


def _encode_png_pair_b64(before_bgr: np.ndarray, after_bgr: np.ndarray):
    _, before_png = cv2.imencode(".png", before_bgr)
    _, after_png = cv2.imencode(".png", after_bgr)
    return (
        base64.b64encode(before_png.tobytes()).decode("ascii"),
        base64.b64encode(after_png.tobytes()).decode("ascii"),
    )


async def handle_analyze_video(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    payload = await request.json()
    video_path = payload.get("video_path", "")
    detector_backend = payload.get("detector_backend", "buffalo_l")
    sample_frames = int(payload.get("sample_frames", 20))
    loop = asyncio.get_running_loop()
    try:
        if _is_image_path(video_path):
            result = await loop.run_in_executor(
                None,
                lambda: state.clusterer.analyze_image_identities(
                    image_path=video_path,
                    detector_backend=detector_backend,
                ),
            )
        else:
            result = await loop.run_in_executor(
                None,
                lambda: state.clusterer.analyze_video_identities(
                    video_path=video_path,
                    sample_frames=sample_frames,
                    detector_backend=detector_backend,
                ),
            )
        return web.json_response(result)
    except Exception as err:
        logger.exception("Medya analizi hatası")
        return web.json_response({"error": str(err)}, status=400)


async def handle_analyze_image(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    payload = await request.json()
    image_path = payload.get("image_path") or payload.get("video_path", "")
    detector_backend = payload.get("detector_backend", "buffalo_l")
    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(
            None,
            lambda: state.clusterer.analyze_image_identities(
                image_path=image_path,
                detector_backend=detector_backend,
            ),
        )
        return web.json_response(result)
    except Exception as err:
        logger.exception("Fotoğraf analizi hatası")
        return web.json_response({"error": str(err)}, status=400)


async def handle_preview_frame(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    payload = await request.json()
    video_path = payload.get("video_path", "")
    frame_index = int(payload.get("frame_index", 0))
    loop = asyncio.get_running_loop()

    def _run_preview():
        cfg, mappings, default_source = state.build_config_and_mappings(payload)
        if _is_image_path(video_path):
            res = state.pipeline.swap_photo(
                image_path=video_path,
                output_path=payload.get("output_path", ""),
                config=cfg,
                mappings=mappings,
                default_source=default_source,
            )
            idx_val = 0
        else:
            res = state.pipeline.preview_video_frame(
                video_path=video_path,
                frame_index=frame_index,
                config=cfg,
                mappings=mappings,
                default_source=default_source,
            )
            idx_val = res["frame_index"]
        before_b64, after_b64 = _encode_png_pair_b64(res["before_bgr"], res["after_bgr"])
        return {
            "before_png_b64": before_b64,
            "after_png_b64": after_b64,
            "swapped_faces": res["swapped_faces"],
            "elapsed_ms": res["elapsed_ms"],
            "frame_index": idx_val,
        }

    try:
        out = await loop.run_in_executor(None, _run_preview)
        return web.json_response(out)
    except Exception as err:
        logger.exception("Kare önizleme hatası")
        return web.json_response({"error": str(err)}, status=400)


async def handle_swap_photo(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    payload = await request.json()
    image_path = payload.get("image_path") or payload.get("video_path", "")
    output_path = payload.get("output_path", "")
    loop = asyncio.get_running_loop()

    def _run_photo_swap():
        cfg, mappings, default_source = state.build_config_and_mappings(payload)
        res = state.pipeline.swap_photo(
            image_path=image_path,
            output_path=output_path,
            config=cfg,
            mappings=mappings,
            default_source=default_source,
        )
        before_b64, after_b64 = _encode_png_pair_b64(res["before_bgr"], res["after_bgr"])
        return {
            "before_png_b64": before_b64,
            "after_png_b64": after_b64,
            "swapped_faces": res["swapped_faces"],
            "elapsed_ms": res["elapsed_ms"],
            "frame_index": 0,
            "output_path": res["output_path"],
        }

    try:
        out = await loop.run_in_executor(None, _run_photo_swap)
        return web.json_response(out)
    except Exception as err:
        logger.exception("Fotoğraf yüz değiştirme hatası")
        return web.json_response({"error": str(err)}, status=400)


async def handle_start_job(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    payload = await request.json()
    video_path = payload.get("video_path", "")
    output_path = payload.get("output_path", "")
    if not video_path or not output_path:
        return web.json_response({"error": "video_path ve output_path zorunludur."}, status=400)

    job_id = str(uuid.uuid4())[:8]
    job = JobState(job_id=job_id, video_path=video_path, output_path=output_path, status="running")
    with state.jobs_lock:
        state.jobs[job_id] = job

    def _worker():
        try:
            cfg, mappings, default_source = state.build_config_and_mappings(payload)

            def on_progress(done: int, total: int, cur_fps: float):
                with state.jobs_lock:
                    job.processed_frames = done
                    job.total_frames = total
                    job.fps = round(cur_fps, 2)

            summary = state.pipeline.process_video_stream(
                video_path=video_path,
                output_path=output_path,
                config=cfg,
                mappings=mappings,
                default_source=default_source,
                progress_cb=on_progress,
                cancel_check=lambda: job.cancelled,
            )
            with state.jobs_lock:
                job.status = "cancelled" if job.cancelled else "completed"
                job.fps = summary["measured_fps"]
                job.elapsed_sec = summary["elapsed_sec"]
        except Exception as err:
            logger.exception("Video işi hatası (%s)", job_id)
            with state.jobs_lock:
                job.status = "failed"
                job.error = str(err)

    threading.Thread(target=_worker, daemon=True).start()
    return web.json_response({"job_id": job_id, "status": job.status})


async def handle_job_status(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    job_id = request.match_info["job_id"]
    with state.jobs_lock:
        job = state.jobs.get(job_id)
        if not job:
            return web.json_response({"error": "İş bulunamadı"}, status=404)
        return web.json_response(
            {
                "job_id": job.job_id,
                "status": job.status,
                "processed_frames": job.processed_frames,
                "total_frames": job.total_frames,
                "fps": job.fps,
                "elapsed_sec": job.elapsed_sec,
                "output_path": job.output_path,
                "error": job.error,
            }
        )


async def handle_cancel_job(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    job_id = request.match_info["job_id"]
    with state.jobs_lock:
        job = state.jobs.get(job_id)
        if not job:
            return web.json_response({"error": "İş bulunamadı"}, status=404)
        job.cancelled = True
        return web.json_response({"job_id": job_id, "cancelled": True})


async def handle_live_get_config(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    return web.json_response({"config": state.live_engine.get_config_dict()})


async def handle_live_post_config(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    payload = await request.json()
    loop = asyncio.get_running_loop()
    try:
        updated = await loop.run_in_executor(None, state.live_engine.update_config, payload)
        return web.json_response({"ok": True, "config": updated})
    except Exception as err:
        logger.exception("Canlı yapılandırma güncellenemedi")
        return web.json_response({"ok": False, "error": str(err)}, status=400)


async def handle_live_presets(_request: web.Request) -> web.Response:
    return web.json_response(
        {
            "performance_presets": LIVE_PERFORMANCE_PRESETS,
            "restyle_presets": LocalRestyleEngine.list_presets(),
        }
    )


async def handle_live_stats(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    port = request.url.port or int(os.environ.get("FACEFORGE_PORT", "8795"))
    stats = state.live_engine.get_stats_dict()
    stats["stream_urls"] = {
        "ai": f"http://127.0.0.1:{port}/live/stream.mjpg?mode=ai",
        "raw": f"http://127.0.0.1:{port}/live/stream.mjpg?mode=raw",
        "split": f"http://127.0.0.1:{port}/live/stream.mjpg?mode=split",
    }
    return web.json_response(stats)


async def handle_live_references_list(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    return web.json_response({"items": state.reference_library.list_items()})


async def handle_live_references_add(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    payload = await request.json()
    name = str(payload.get("name", ""))
    image_paths = [str(p) for p in (payload.get("image_paths") or [])]
    loop = asyncio.get_running_loop()
    try:
        item = await loop.run_in_executor(None, state.reference_library.add_item, name, image_paths)
        return web.json_response({"ok": True, "item": item})
    except Exception as err:
        return web.json_response({"ok": False, "error": str(err)}, status=400)


async def handle_live_references_delete(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    ref_id = request.match_info["ref_id"]
    deleted = state.reference_library.delete_item(ref_id)
    if not deleted:
        return web.json_response({"ok": False, "error": "Referans kaydı bulunamadı."}, status=404)
    return web.json_response({"ok": True, "id": ref_id})


async def handle_live_frame(request: web.Request) -> web.Response:
    state: StudioServerState = request.app["studio"]
    body = await request.read()
    if not body:
        return web.json_response({"error": "Boş kare verisi gönderildi."}, status=400)
    loop = asyncio.get_running_loop()

    def _run():
        frame_bgr = state.live_engine.decode_incoming_frame(0, 0, 0, body)
        _, meta = state.live_engine.process_live_bgr(frame_bgr)
        return meta

    try:
        meta = await loop.run_in_executor(None, _run)
        return web.Response(
            body=meta["ai_jpeg"],
            content_type="image/jpeg",
            headers={
                "X-Elapsed-Ms": str(meta["elapsed_ms"]),
                "X-Swapped-Faces": str(meta["swapped_faces"]),
                "X-Live-Fps": str(meta["fps"]),
            },
        )
    except Exception as err:
        logger.exception("Canlı kare işleme hatası")
        return web.json_response({"error": str(err)}, status=400)


async def handle_live_ws(request: web.Request) -> web.WebSocketResponse:
    state: StudioServerState = request.app["studio"]
    ws = web.WebSocketResponse(max_msg_size=32 * 1024 * 1024)
    await ws.prepare(request)
    loop = asyncio.get_running_loop()

    try:
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                data = msg.data
                try:
                    def _process(packet: bytes):
                        flags, width, height, payload = unpack_live_request(packet)
                        frame_bgr = state.live_engine.decode_incoming_frame(flags, width, height, payload)
                        _, meta = state.live_engine.process_live_bgr(frame_bgr)
                        return pack_live_response(
                            jpeg_bytes=meta["ai_jpeg"],
                            width=meta["width"],
                            height=meta["height"],
                            elapsed_ms=meta["elapsed_ms"],
                            swapped_faces=meta["swapped_faces"],
                            fps=meta["fps"],
                        )

                    reply = await loop.run_in_executor(None, _process, data)
                    await ws.send_bytes(reply)
                except Exception as err:
                    logger.warning("Canlı WebSocket kare hatası: %s", err)
                    await ws.send_json({"error": str(err)})
            elif msg.type == WSMsgType.ERROR:
                logger.warning("Canlı WebSocket bağlantı hatası: %s", ws.exception())
    except asyncio.CancelledError:
        pass
    return ws


async def handle_live_mjpeg_stream(request: web.Request) -> web.StreamResponse:
    state: StudioServerState = request.app["studio"]
    mode = request.query.get("mode", "ai")
    if mode not in ("ai", "raw", "split"):
        mode = "ai"

    resp = web.StreamResponse(
        status=200,
        reason="OK",
        headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
        },
    )
    await resp.prepare(request)
    loop = asyncio.get_running_loop()
    last_seq = -1

    try:
        while True:
            jpeg_bytes, seq = await loop.run_in_executor(
                None, state.live_engine.wait_next_jpeg, last_seq, mode, 0.5
            )
            if jpeg_bytes is None:
                await asyncio.sleep(0.05)
                continue
            if seq == last_seq:
                continue
            last_seq = seq
            chunk = (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpeg_bytes)}\r\n\r\n".encode("ascii")
                + jpeg_bytes
                + b"\r\n"
            )
            await resp.write(chunk)
    except (asyncio.CancelledError, ConnectionResetError):
        pass
    return resp


def create_app() -> web.Application:
    app = web.Application(client_max_size=1024 * 1024 * 64)
    app["studio"] = StudioServerState()
    app.router.add_get("/health", handle_health)
    app.router.add_get("/models", handle_models)
    app.router.add_post("/models/download", handle_download_model)
    app.router.add_post("/analyze-video", handle_analyze_video)
    app.router.add_post("/analyze-image", handle_analyze_image)
    app.router.add_post("/preview-frame", handle_preview_frame)
    app.router.add_post("/swap-photo", handle_swap_photo)
    app.router.add_post("/jobs/start", handle_start_job)
    app.router.add_get("/jobs/{job_id}", handle_job_status)
    app.router.add_post("/jobs/{job_id}/cancel", handle_cancel_job)
    app.router.add_get("/live/config", handle_live_get_config)
    app.router.add_post("/live/config", handle_live_post_config)
    app.router.add_get("/live/presets", handle_live_presets)
    app.router.add_get("/live/stats", handle_live_stats)
    app.router.add_get("/live/references", handle_live_references_list)
    app.router.add_post("/live/references", handle_live_references_add)
    app.router.add_delete("/live/references/{ref_id}", handle_live_references_delete)
    app.router.add_post("/live/frame", handle_live_frame)
    app.router.add_get("/live/ws", handle_live_ws)
    app.router.add_get("/live/stream.mjpg", handle_live_mjpeg_stream)
    return app


def main() -> None:
    port = int(os.environ.get("FACEFORGE_PORT", "8795"))
    logger.info("FaceForge Studio Warm AI Motoru başlatılıyor (http://127.0.0.1:%d)...", port)
    web.run_app(create_app(), host="127.0.0.1", port=port, print=None)


if __name__ == "__main__":
    main()

