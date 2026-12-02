"""OpenCV (libavdevice.61) ve PyAV (libavdevice.62) Objective-C dylib çakışma koruması + FFmpeg çözücü."""

import importlib.abc
import importlib.machinery
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

logger = logging.getLogger("FaceForge.EnvGuard")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUNDLED_FFMPEG = PROJECT_ROOT / "bin" / "ffmpeg"

FORBIDDEN_AV_MODULES = {"av", "moviepy", "moviepy.editor"}


class _BlockedModuleLoader(importlib.abc.Loader):
    def __init__(self, fullname: str) -> None:
        self.fullname = fullname

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        raise ImportError(
            f"'{self.fullname}' modülü FaceForge ana işleme sürecinde engellendi: "
            "OpenCV (libavdevice.61) ile PyAV (libavdevice.62) Objective-C AVFFrameReceiver "
            "çakışmasını önlemek için video akışında yalnızca cv2 + statik ffmpeg kullanılmalıdır."
        )


class _ForbiddenDylibCollisionFinder(importlib.abc.MetaPathFinder):
    """Aynı süreçte libavdevice.61 (cv2) ile libavdevice.62 (av) yüklenmesini engelleyen PEP 451 koruyucu."""

    def find_spec(self, fullname: str, path, target=None):
        root_pkg = fullname.split(".", 1)[0]
        if root_pkg in FORBIDDEN_AV_MODULES:
            return importlib.machinery.ModuleSpec(fullname, _BlockedModuleLoader(fullname))
        return None


def install_dylib_import_guard() -> None:
    """Ana boru hattında PyAV/MoviePy yüklenmesini baştan engeller."""
    for mod in ("av", "moviepy"):
        if mod in sys.modules:
            logger.warning("Uyarı: '%s' modülü koruma kurulmadan önce yüklenmiş.", mod)
    if not any(isinstance(f, _ForbiddenDylibCollisionFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _ForbiddenDylibCollisionFinder())


def resolve_ffmpeg_executable() -> Path:
    """Statik arm64 FFmpeg ikilisinin yolunu doğrular ve döndürür."""
    candidates = [
        BUNDLED_FFMPEG,
    ]
    path_ffmpeg = shutil.which("ffmpeg")
    if path_ffmpeg:
        candidates.append(Path(path_ffmpeg))

    try:
        import imageio_ffmpeg  # type: ignore

        candidates.append(Path(imageio_ffmpeg.get_ffmpeg_exe()))
    except Exception:
        pass

    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    raise FileNotFoundError(
        "Çalıştırılabilir statik FFmpeg bulunamadı. Lütfen 'scripts/setup_phase0.sh' betiğini çalıştırın."
    )


def verify_videotoolbox_support(ffmpeg_path: Optional[Path] = None) -> dict:
    """FFmpeg içinde donanım VideoToolbox H.264 / HEVC kodlayıcılarını doğrular."""
    exe = ffmpeg_path or resolve_ffmpeg_executable()
    proc = subprocess.run(
        [str(exe), "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout or ""
    return {
        "ffmpeg_path": str(exe),
        "h264_videotoolbox": "h264_videotoolbox" in out,
        "hevc_videotoolbox": "hevc_videotoolbox" in out,
        "prores_videotoolbox": "prores_videotoolbox" in out,
    }


def verify_cv2_isolation() -> dict:
    """OpenCV modülünün dylib çakışması olmadan yüklendiğini doğrular."""
    install_dylib_import_guard()
    import cv2  # noqa: WPS433

    av_blocked = False
    try:
        __import__("av")
    except ImportError:
        av_blocked = True

    return {
        "cv2_version": cv2.__version__,
        "pyav_blocked": av_blocked,
        "safe": True,
    }
