"""Tüm yerel ve indirilebilir AI modelleri için merkezi ModelRegistry ve Singleton önbelleği."""

from dataclasses import dataclass, field
import logging
from pathlib import Path
import threading
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("FaceForge.ModelRegistry")

COMFY_MODELS = Path("/Users/enginozguz/ComfyUI-Shared/models")
FACEFUSION_MODELS = Path("/Users/enginozguz/FS001/facefusion/.assets/models")


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    display_name: str
    category: str  # swapper | detector | embedder | occluder | parser | restorer | creative | lipsync
    path: Path
    fallback_paths: Tuple[Path, ...] = ()
    input_size: Tuple[int, int] = (256, 256)
    template: str = "arcface_128"
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    runtime: str = "onnx"  # onnx | torch_mps | insightface
    coreml_format: str = "MLProgram"  # MLProgram | NeuralNetwork | CPU
    download_url: Optional[str] = None
    aux_path: Optional[Path] = None
    aux_url: Optional[str] = None
    notes: str = ""

    def resolved_path(self) -> Optional[Path]:
        if self.path.exists():
            return self.path
        for fb in self.fallback_paths:
            if fb.exists():
                return fb
        return None

    def is_available(self) -> bool:
        return self.resolved_path() is not None


class ModelRegistry:
    """Kopyalama yapmadan mevcut paylaşımlı disk havuzlarına bağlanan merkezi kayıt."""

    def __init__(self) -> None:
        self.specs: Dict[str, ModelSpec] = self._build_specs()

    def _build_specs(self) -> Dict[str, ModelSpec]:
        items: List[ModelSpec] = [
            # --- Swap Motorları ---
            ModelSpec(
                model_id="inswapper_128",
                display_name="InSwapper (128×128 • Hızlı)",
                category="swapper",
                path=COMFY_MODELS / "insightface/inswapper_128.onnx",
                input_size=(128, 128),
                template="arcface_128",
                mean=(0.0, 0.0, 0.0),
                std=(1.0, 1.0, 1.0),
            ),
            ModelSpec(
                model_id="hyperswap_1a_256",
                display_name="HyperSwap 1A (256×256 • Doğal Cilt)",
                category="swapper",
                path=COMFY_MODELS / "hyperswap/hyperswap_1a_256.onnx",
                input_size=(256, 256),
                template="arcface_128",
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
            ),
            ModelSpec(
                model_id="hyperswap_1b_256",
                display_name="HyperSwap 1B (256×256 • Kimlik Odaklı)",
                category="swapper",
                path=FACEFUSION_MODELS / "hyperswap_1b_256.onnx",
                input_size=(256, 256),
                template="arcface_128",
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
            ),
            ModelSpec(
                model_id="hyperswap_1c_256",
                display_name="HyperSwap 1C (256×256 • Dengeli Kalite)",
                category="swapper",
                path=COMFY_MODELS / "hyperswap/hyperswap_1c_256.onnx",
                input_size=(256, 256),
                template="arcface_128",
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
            ),
            ModelSpec(
                model_id="simswap_512",
                display_name="SimSwap Unofficial (512×512 • Ultra Net)",
                category="swapper",
                path=COMFY_MODELS / "hyperswap/simswap_unofficial_512.onnx",
                input_size=(512, 512),
                template="arcface_112_v1",
                mean=(0.0, 0.0, 0.0),
                std=(1.0, 1.0, 1.0),
                download_url="https://huggingface.co/facefusion/models-3.0.0/resolve/main/simswap_unofficial_512.onnx",
                aux_path=COMFY_MODELS / "hyperswap/crossface_simswap.onnx",
                aux_url="https://huggingface.co/facefusion/models-3.4.0/resolve/main/crossface_simswap.onnx",
            ),
            ModelSpec(
                model_id="alphaface_256",
                display_name="AlphaFace (256×256 • Zor Açı & Profil)",
                category="swapper",
                path=COMFY_MODELS / "hyperswap/alphaface_256.onnx",
                input_size=(256, 256),
                template="arcface_128",
                mean=(0.0, 0.0, 0.0),
                std=(1.0, 1.0, 1.0),
                download_url="https://huggingface.co/facefusion/models-3.9.0/resolve/main/alphaface_256.onnx",
            ),
            ModelSpec(
                model_id="ghost_1_256",
                display_name="Ghost 1 (256×256 • Doğal Işık)",
                category="swapper",
                path=COMFY_MODELS / "hyperswap/ghost_1_256.onnx",
                input_size=(256, 256),
                template="arcface_112_v1",
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
                download_url="https://huggingface.co/facefusion/models-3.0.0/resolve/main/ghost_1_256.onnx",
                aux_path=COMFY_MODELS / "hyperswap/crossface_ghost.onnx",
                aux_url="https://huggingface.co/facefusion/models-3.4.0/resolve/main/crossface_ghost.onnx",
            ),
            ModelSpec(
                model_id="uniface_256",
                display_name="UniFace (256×256 • FFHQ)",
                category="swapper",
                path=COMFY_MODELS / "hyperswap/uniface_256.onnx",
                input_size=(256, 256),
                template="ffhq_512",
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
                download_url="https://huggingface.co/facefusion/models-3.0.0/resolve/main/uniface_256.onnx",
            ),
            # --- Tespit, 68→5 Landmark & Kimlik ---
            ModelSpec(
                model_id="2dfan4",
                display_name="2DFAN4 (68-Nokta Hassas Landmark)",
                category="landmarker",
                path=FACEFUSION_MODELS / "2dfan4.onnx",
                input_size=(256, 256),
            ),
            ModelSpec(
                model_id="peppa_wutz",
                display_name="Peppa-Wutz (68-Nokta Hızlı/Alternatif Landmark)",
                category="landmarker",
                path=FACEFUSION_MODELS / "peppa_wutz.onnx",
                input_size=(256, 256),
            ),
            ModelSpec(
                model_id="fan_68_5",
                display_name="FAN 68→5 Hizalama Dönüştürücü",
                category="landmarker",
                path=FACEFUSION_MODELS / "fan_68_5.onnx",
            ),
            ModelSpec(
                model_id="buffalo_l",
                display_name="InsightFace Buffalo-L (SCRFD + 106 Landmark + ArcFace)",
                category="detector",
                path=COMFY_MODELS / "insightface/models/buffalo_l",
                input_size=(640, 640),
                runtime="insightface",
            ),
            ModelSpec(
                model_id="scrfd_2.5g",
                display_name="SCRFD 2.5G (Hızlı ONNX Dedektör)",
                category="detector",
                path=FACEFUSION_MODELS / "scrfd_2.5g.onnx",
                input_size=(640, 640),
            ),
            ModelSpec(
                model_id="yunet",
                display_name="YuNet 2023 (OpenCV Hafif Dedektör)",
                category="detector",
                path=FACEFUSION_MODELS / "yunet_2023_mar.onnx",
                input_size=(640, 640),
                runtime="opencv",
            ),
            ModelSpec(
                model_id="arcface_w600k",
                display_name="ArcFace W600K R50 (Kimlik Vektörü)",
                category="embedder",
                path=FACEFUSION_MODELS / "arcface_w600k_r50.onnx",
                fallback_paths=(COMFY_MODELS / "insightface/models/buffalo_l/w600k_r50.onnx",),
                input_size=(112, 112),
                template="arcface_112_v2",
            ),
            # --- Oklüzyon ve Semantik Maskeleme ---
            ModelSpec(
                model_id="xseg_1",
                display_name="XSeg v1 (El/Saç Oklüzyon Maskesi)",
                category="occluder",
                path=FACEFUSION_MODELS / "xseg_1.onnx",
                input_size=(256, 256),
            ),
            ModelSpec(
                model_id="xseg_2",
                display_name="XSeg v2 (Detaylı Oklüzyon)",
                category="occluder",
                path=FACEFUSION_MODELS / "xseg_2.onnx",
                input_size=(256, 256),
            ),
            ModelSpec(
                model_id="xseg_3",
                display_name="XSeg v3 (İnce Ayrıntı)",
                category="occluder",
                path=FACEFUSION_MODELS / "xseg_3.onnx",
                input_size=(256, 256),
            ),
            ModelSpec(
                model_id="bisenet_34",
                display_name="BiSeNet ResNet-34 (Gözlük/Saç/Dudak)",
                category="parser",
                path=FACEFUSION_MODELS / "bisenet_resnet_34.onnx",
                fallback_paths=(FACEFUSION_MODELS / "bisenet_resnet_18.onnx",),
                input_size=(512, 512),
                coreml_format="NeuralNetwork",
            ),
            ModelSpec(
                model_id="bisenet_18",
                display_name="BiSeNet ResNet-18 (Hızlı Semantik Parser)",
                category="parser",
                path=FACEFUSION_MODELS / "bisenet_resnet_18.onnx",
                fallback_paths=(FACEFUSION_MODELS / "bisenet_resnet_34.onnx",),
                input_size=(512, 512),
                coreml_format="NeuralNetwork",
            ),
            ModelSpec(
                model_id="sam2_small",
                display_name="SAM 2.1 Hiera Small (Zor Sahne Maskeleme)",
                category="occluder",
                path=COMFY_MODELS / "sams/sam2.1_hiera_small.pt",
                fallback_paths=(COMFY_MODELS / "sams/sam_vit_b_01ec64.pth",),
                input_size=(512, 512),
                runtime="torch_mps",
                download_url="https://huggingface.co/facebook/sam2.1-hiera-small/resolve/main/sam2.1_hiera_small.pt",
            ),
            # --- Yüz Restorasyonu ---
            ModelSpec(
                model_id="keep_video",
                display_name="KEEP (Video-Aware • Zamansal Netleştirme • MPS)",
                category="restorer",
                path=COMFY_MODELS / "facerestore_models/KEEP/KEEP-b76feb75.pth",
                input_size=(512, 512),
                template="ffhq_512",
                runtime="torch_mps",
                download_url="https://github.com/jnjaby/KEEP/releases/download/v1.0.0/KEEP-b76feb75.pth",
            ),
            ModelSpec(
                model_id="gpen_bfr_512",
                display_name="GPEN-BFR 512 (CoreML Hızlı Fallback)",
                category="restorer",
                path=COMFY_MODELS / "facerestore_models/GPEN-BFR-512.onnx",
                input_size=(512, 512),
                template="ffhq_512",
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
            ),
            ModelSpec(
                model_id="gpen_bfr_1024",
                display_name="GPEN-BFR 1024 (Ultra HD)",
                category="restorer",
                path=COMFY_MODELS / "facerestore_models/gpen_bfr_1024.onnx",
                fallback_paths=(FACEFUSION_MODELS / "gpen_bfr_1024.onnx",),
                input_size=(1024, 1024),
                template="ffhq_512",
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
                download_url="https://huggingface.co/facefusion/models-3.0.0/resolve/main/gpen_bfr_1024.onnx",
            ),
            ModelSpec(
                model_id="codeformer",
                display_name="CodeFormer (512px • Sadakat Kontrollü)",
                category="restorer",
                path=COMFY_MODELS / "facerestore_models/codeformer.onnx",
                fallback_paths=(FACEFUSION_MODELS / "codeformer.onnx",),
                input_size=(512, 512),
                template="ffhq_512",
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
                download_url="https://huggingface.co/facefusion/models-3.0.0/resolve/main/codeformer.onnx",
            ),
            ModelSpec(
                model_id="restoreformer_pp",
                display_name="RestoreFormer++ (512px • Doğal Doku)",
                category="restorer",
                path=COMFY_MODELS / "facerestore_models/restoreformer_plus_plus.onnx",
                fallback_paths=(FACEFUSION_MODELS / "restoreformer_plus_plus.onnx",),
                input_size=(512, 512),
                template="ffhq_512",
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
                download_url="https://huggingface.co/facefusion/models-3.0.0/resolve/main/restoreformer_plus_plus.onnx",
            ),
            ModelSpec(
                model_id="gfpgan_1.4",
                display_name="GFPGAN v1.4 (CoreML Hızlı Fallback)",
                category="restorer",
                path=FACEFUSION_MODELS / "gfpgan_1.4.onnx",
                input_size=(512, 512),
                template="ffhq_512",
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
            ),
            # --- Ek Modüller ---
            ModelSpec(
                model_id="fran",
                display_name="FRAN Yaş Düzenleyici (-25 ↔ +40)",
                category="creative",
                path=FACEFUSION_MODELS / "fran.onnx",
                input_size=(1024, 1024),
                template="ffhq_512",
                mean=(0.0, 0.0, 0.0),
                std=(1.0, 1.0, 1.0),
                coreml_format="NeuralNetwork",
            ),
            ModelSpec(
                model_id="live_portrait_generator",
                display_name="LivePortrait İfade Aktarımı",
                category="creative",
                path=FACEFUSION_MODELS / "live_portrait_generator.onnx",
                aux_path=FACEFUSION_MODELS / "live_portrait_motion_extractor.onnx",
                input_size=(512, 512),
            ),
            ModelSpec(
                model_id="musetalk",
                display_name="MuseTalk v1.5 (Hızlı Dudak Senkronu)",
                category="lipsync",
                path=COMFY_MODELS / "musetalk/musetalkV15/unet.pth",
                aux_path=COMFY_MODELS / "musetalk/musetalkV15/musetalk.json",
                runtime="torch_mps",
                download_url="https://huggingface.co/TMElyralab/MuseTalk/resolve/main/musetalkV15/unet.pth",
                aux_url="https://huggingface.co/TMElyralab/MuseTalk/resolve/main/musetalkV15/musetalk.json",
            ),
            ModelSpec(
                model_id="latentsync",
                display_name="LatentSync 1.5 (Kaliteli Dudak Senkronu)",
                category="lipsync",
                path=COMFY_MODELS / "latentsync/latentsync_unet.pt",
                aux_path=COMFY_MODELS / "latentsync/whisper/tiny.pt",
                runtime="torch_mps",
                download_url="https://huggingface.co/ByteDance/LatentSync-1.5/resolve/main/latentsync_unet.pt",
                aux_url="https://huggingface.co/ByteDance/LatentSync-1.5/resolve/main/whisper/tiny.pt",
            ),
        ]
        return {spec.model_id: spec for spec in items}

    def get(self, model_id: str) -> ModelSpec:
        if model_id not in self.specs:
            raise KeyError(f"Kayıtsız model kimliği: {model_id}")
        return self.specs[model_id]

    def summary(self) -> List[dict]:
        rows = []
        for spec in self.specs.values():
            resolved = spec.resolved_path()
            size_mb = round(resolved.stat().st_size / (1024 * 1024), 1) if resolved and resolved.is_file() else 0.0
            rows.append(
                {
                    "id": spec.model_id,
                    "name": spec.display_name,
                    "category": spec.category,
                    "available": resolved is not None,
                    "path": str(resolved or spec.path),
                    "runtime": spec.runtime,
                    "size_mb": size_mb,
                    "downloadable": spec.download_url is not None,
                }
            )
        return rows


class SingletonModelManager:
    """Modelleri bellekte yalnızca 1 kez tutan Warm Engine oturum havuzu."""

    _instance: Optional["SingletonModelManager"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self.registry = ModelRegistry()
        self._onnx_sessions: Dict[str, object] = {}
        self._torch_objects: Dict[str, object] = {}
        self._session_lock = threading.Lock()

    @classmethod
    def shared(cls) -> "SingletonModelManager":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def preferred_onnx_providers(
        self,
        use_coreml: bool = True,
        coreml_format: str = "MLProgram",
        compute_units: str = "ALL",
    ) -> List:
        import onnxruntime as ort

        if not use_coreml or coreml_format == "CPU":
            return ["CPUExecutionProvider"]

        avail = ort.get_available_providers()
        if "CoreMLExecutionProvider" in avail:
            opts = {
                "MLComputeUnits": compute_units,
                "AllowLowPrecisionAccumulationOnGPU": 1,
            }
            if coreml_format == "MLProgram":
                opts["ModelFormat"] = "MLProgram"
            else:
                opts["ModelFormat"] = "NeuralNetwork"
            return [("CoreMLExecutionProvider", opts), "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def get_onnx_session(
        self,
        model_id: str,
        path_override: Optional[Path] = None,
        use_coreml: bool = True,
        compute_units: str = "ALL",
        optimize_coreml: bool = True,
        input_shape: Optional[Tuple[int, ...]] = None,
    ):
        import onnxruntime as ort
        from backend.core.onnx_coreml_optimizer import IS_APPLE_SILICON, optimize_onnx_for_coreml

        key = f"{model_id}:{path_override or 'default'}:{use_coreml}:{compute_units}:{input_shape}"
        with self._session_lock:
            if key in self._onnx_sessions:
                return self._onnx_sessions[key]

            spec = self.registry.specs.get(model_id)
            target_path = path_override or (spec.resolved_path() if spec else None)
            if target_path is None or not target_path.exists():
                raise FileNotFoundError(f"Model dosyası bulunamadı ({model_id}): {target_path}")

            effective_shape = input_shape
            if effective_shape is None and spec is not None and spec.category in ("swapper", "detector"):
                mw, mh = spec.input_size
                if mw > 0 and mh > 0:
                    effective_shape = (1, 3, int(mh), int(mw))

            load_path = str(target_path)
            if IS_APPLE_SILICON and use_coreml and optimize_coreml:
                load_path = optimize_onnx_for_coreml(load_path, input_shape=effective_shape)

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            coreml_fmt = spec.coreml_format if spec else "MLProgram"
            providers = self.preferred_onnx_providers(
                use_coreml=use_coreml,
                coreml_format=coreml_fmt,
                compute_units=compute_units,
            )
            try:
                session = ort.InferenceSession(load_path, sess_options=opts, providers=providers)
            except Exception as coreml_err:
                if load_path != str(target_path):
                    try:
                        logger.warning(
                            "Optimize edilmiş CoreML grafiği '%s' yüklenemedi (%s); orijinal model deneniyor.",
                            model_id,
                            coreml_err,
                        )
                        session = ort.InferenceSession(str(target_path), sess_options=opts, providers=providers)
                    except Exception:
                        session = ort.InferenceSession(
                            str(target_path), sess_options=opts, providers=["CPUExecutionProvider"]
                        )
                else:
                    logger.warning(
                        "CoreMLExecutionProvider '%s' için başlatılamadı (%s); CPUExecutionProvider ile açılıyor.",
                        model_id,
                        coreml_err,
                    )
                    session = ort.InferenceSession(
                        str(target_path), sess_options=opts, providers=["CPUExecutionProvider"]
                    )

            self._onnx_sessions[key] = session
            logger.info(
                "Model belleğe sıcak yüklendi (1x, %s, %s): %s -> %s",
                coreml_fmt,
                compute_units,
                model_id,
                session.get_providers(),
            )
            return session

    def get_custom(self, cache_key: str, factory):
        with self._session_lock:
            if cache_key not in self._torch_objects:
                self._torch_objects[cache_key] = factory()
            return self._torch_objects[cache_key]

    def loaded_keys(self) -> List[str]:
        with self._session_lock:
            return list(self._onnx_sessions.keys()) + list(self._torch_objects.keys())

