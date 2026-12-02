"""Eksik/isteğe bağlı modelleri paylaşımlı havuza indiren doğrulayıcı."""

import logging
from pathlib import Path
from typing import Callable, Optional
import urllib.request

from backend.core.model_registry import ModelRegistry

logger = logging.getLogger("FaceForge.Downloader")


def download_file_with_progress(
    url: str,
    dest: Path,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")

    req = urllib.request.Request(url, headers={"User-Agent": "FaceForgeStudio/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", "0") or "0")
        downloaded = 0
        with open(part_path, "wb") as fh:
            while True:
                chunk = resp.read(1024 * 512)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if progress_cb:
                    progress_cb(downloaded, total)

    part_path.replace(dest)
    logger.info("Model indirildi: %s (%d bayt)", dest, dest.stat().st_size)
    return dest


def ensure_model_downloaded(
    registry: ModelRegistry,
    model_id: str,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Path:
    spec = registry.get(model_id)
    existing = spec.resolved_path()
    if existing is not None:
        if spec.aux_path is not None and not spec.aux_path.exists() and spec.aux_url:
            download_file_with_progress(spec.aux_url, spec.aux_path, progress_cb)
        return existing

    if not spec.download_url:
        raise FileNotFoundError(f"{model_id} diskte yok ve indirme URL'si tanımlanmamış: {spec.path}")

    download_file_with_progress(spec.download_url, spec.path, progress_cb)
    if spec.aux_path is not None and not spec.aux_path.exists() and spec.aux_url:
        download_file_with_progress(spec.aux_url, spec.aux_path, progress_cb)
    return spec.path

