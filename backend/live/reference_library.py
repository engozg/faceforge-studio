"""Yerel kalıcı Referans Yüz Kütüphanesi yönetimi (bulut yüklemesi olmadan %100 cihaz içi)."""

import base64
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional
import uuid

import cv2

from backend.engine.face_clustering import _load_image_bgr

logger = logging.getLogger("FaceForge.ReferenceLibrary")


class ReferenceFaceLibrary:
    """Kullanıcının favori kaynak yüz profillerini yerel diskte saklar."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self.base_dir = base_dir or (
            Path.home() / "Library" / "Application Support" / "LiveSwapStudio" / "references"
        )
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.base_dir / "index.json"

    def _load_index(self) -> List[Dict]:
        if not self.index_path.is_file():
            return []
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception as err:
            logger.warning("Referans kütüphanesi okunamadı, sıfırlanıyor: %s", err)
        return []

    def _save_index(self, items: List[Dict]) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.index_path)

    def list_items(self) -> List[Dict]:
        items = self._load_index()
        valid: List[Dict] = []
        changed = False
        for item in items:
            paths = [p for p in item.get("image_paths", []) if Path(p).is_file()]
            if not paths:
                changed = True
                continue
            if len(paths) != len(item.get("image_paths", [])):
                item["image_paths"] = paths
                changed = True
            valid.append(item)
        if changed:
            self._save_index(valid)
        return valid

    def add_item(self, name: str, image_paths: List[str]) -> Dict:
        cleaned_paths = [str(Path(p).expanduser().resolve()) for p in image_paths if Path(p).expanduser().is_file()]
        if not cleaned_paths:
            raise ValueError("En az bir geçerli kaynak yüz fotoğrafı seçilmelidir.")

        display_name = (name or "").strip() or Path(cleaned_paths[0]).stem
        first_bgr = _load_image_bgr(cleaned_paths[0])
        h, w = first_bgr.shape[:2]
        side = min(h, w)
        y0 = max(0, (h - side) // 2)
        x0 = max(0, (w - side) // 2)
        crop = first_bgr[y0 : y0 + side, x0 : x0 + side]
        thumb = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise RuntimeError("Küçük resim oluşturulamadı.")

        entry = {
            "id": str(uuid.uuid4())[:8],
            "name": display_name,
            "image_paths": cleaned_paths,
            "thumbnail_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        items = self._load_index()
        items.insert(0, entry)
        self._save_index(items)
        return entry

    def delete_item(self, item_id: str) -> bool:
        items = self._load_index()
        filtered = [item for item in items if item.get("id") != item_id]
        if len(filtered) == len(items):
            return False
        self._save_index(filtered)
        return True
