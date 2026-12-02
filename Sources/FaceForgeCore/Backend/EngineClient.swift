import Foundation
import os

public struct VideoClusterItem: Codable, Sendable {
    public let cluster_id: String
    public let label: String
    public let appearance_count: Int
    public let thumbnail_b64: String
    public let centroid: [Double]
    public let timestamps_sec: [Double]
}

public struct VideoAnalysisResult: Codable, Sendable {
    public let video_path: String
    public let width: Int
    public let height: Int
    public let fps: Double
    public let total_frames: Int
    public let duration_sec: Double
    public let clusters: [VideoClusterItem]
}

public struct PreviewFrameResult: Codable, Sendable {
    public let before_png_b64: String
    public let after_png_b64: String
    public let swapped_faces: Int
    public let elapsed_ms: Double
    public let frame_index: Int
}

public struct PhotoSwapResult: Codable, Sendable {
    public let before_png_b64: String
    public let after_png_b64: String
    public let swapped_faces: Int
    public let elapsed_ms: Double
    public let frame_index: Int
    public let output_path: String?
}

public struct PersonMappingDTO: Codable, Sendable {
    public let centroid: [Double]
    public let source_image_paths: [String]
    public let label: String

    public init(centroid: [Double], source_image_paths: [String], label: String) {
        self.centroid = centroid
        self.source_image_paths = source_image_paths
        self.label = label
    }
}

public struct SwapPipelineRequest: Codable, Sendable {
    public var video_path: String
    public var output_path: String = ""
    public var frame_index: Int = 0
    public var source_image_paths: [String] = []
    public var person_mappings: [PersonMappingDTO] = []
    public var swapper_model: String = "hyperswap_1a_256"
    public var pixel_boost: String = "512x512"
    public var detector_backend: String = "buffalo_l"
    public var use_landmarker_68: Bool = true
    public var det_thresh: Double = 0.45
    public var restorer_model: String = "codeformer"
    public var restorer_blend: Double = 0.80
    public var codeformer_weight: Double = 0.70
    public var identity_strength: Double = 0.50
    public var use_xseg: Bool = true
    public var xseg_mode: String = "ensemble"
    public var use_bisenet: Bool = true
    public var bisenet_model: String = "bisenet_34"
    public var use_sam2: Bool = false
    public var preserve_glasses: Bool = true
    public var preserve_eyes: Bool = false
    public var preserve_mouth: Bool = false
    public var area_mask_mode: String = "full"
    public var mask_feather: Double = 0.30
    public var mask_padding: Int = 4
    public var use_lab_color: Bool = true
    public var lab_color_strength: Double = 0.35
    public var use_poisson_blend: Bool = false
    public var sharpen_amount: Double = 0.15
    public var use_temporal_smoothing: Bool = true
    public var age_delta: Int = 0
    public var expression_restore: Double = 0.0
    public var similarity_threshold: Double = 0.40
    public var swap_unmapped_largest: Bool = true
    public var video_encoder: String = "h264_videotoolbox"

    public init(video_path: String) {
        self.video_path = video_path
    }
}

public struct JobStartResult: Codable, Sendable {
    public let job_id: String
    public let status: String
}

public struct JobStatusResult: Codable, Sendable {
    public let job_id: String
    public let status: String
    public let processed_frames: Int
    public let total_frames: Int
    public let fps: Double
    public let elapsed_sec: Double
    public let output_path: String
    public let error: String?
}

public struct HealthStatusResult: Codable, Sendable {
    public let status: String
    public let loaded_models: [String]
}

public struct ModelInventoryEntry: Codable, Sendable {
    public let id: String
    public let name: String
    public let category: String
    public let available: Bool
    public let size_mb: Double
}

public struct ModelInventoryResponse: Codable, Sendable {
    public let models: [ModelInventoryEntry]
}

public enum EngineClientError: LocalizedError {
    case backendNotStarted
    case invalidServerResponse(String)
    case pythonNotFound(String)

    public var errorDescription: String? {
        switch self {
        case .backendNotStarted:
            return "Arka uç AI motoru yanıt vermedi. Python ortamını kontrol edin."
        case .invalidServerResponse(let detail):
            return "AI motorundan geçersiz yanıt alındı: \(detail)"
        case .pythonNotFound(let path):
            return "Python sanal ortamı bulunamadı: \(path)"
        }
    }
}

/// Yerel Python Singleton Warm AI Engine sürecini ve HTTP iletişimini yönetir.
public final class EngineClient {
    public static let shared = EngineClient()
    private static let logger = Logger(subsystem: "com.enginozguz.faceforge.studio", category: "EngineClient")

    public let port: Int = 8795
    public let pythonExecutable = "/Users/enginozguz/ComfyUI-Installs/ComfyUI/ComfyUI/.venv/bin/python"
    private var serverProcess: Process?
    private let session: URLSession

    public var baseURL: URL {
        URL(string: "http://127.0.0.1:\(port)")!
    }

    private init() {
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 300
        cfg.timeoutIntervalForResource = 1800
        self.session = URLSession(configuration: cfg)
    }

    /// Paket içindeki Resources/Engine veya geliştirme çalışma dizinindeki backend kökünü bulur.
    public func resolveEngineRootURL() -> URL {
        if let resURL = Bundle.main.resourceURL?.appendingPathComponent("Engine", isDirectory: true),
           FileManager.default.fileExists(atPath: resURL.appendingPathComponent("backend/server.py").path) {
            return resURL
        }
        return URL(fileURLWithPath: "/Users/enginozguz/EKLENTI_GELISTIR_ANALIZ_ET/FaceForgeStudio", isDirectory: true)
    }

    /// Halihazırda ayakta değilse kalıcı Singleton AI sunucusunu başlatır.
    public func ensureBackendRunning() async throws {
        if (try? await fetchHealth()) != nil {
            return
        }

        guard FileManager.default.isExecutableFile(atPath: pythonExecutable) else {
            throw EngineClientError.pythonNotFound(pythonExecutable)
        }

        let engineRoot = resolveEngineRootURL()
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: pythonExecutable)
        proc.arguments = ["-m", "backend.server"]
        proc.currentDirectoryURL = engineRoot

        var env = ProcessInfo.processInfo.environment
        env["FACEFORGE_PORT"] = "\(port)"
        env["PYTHONPATH"] = engineRoot.path
        env["PYTHONUNBUFFERED"] = "1"
        proc.environment = env

        let logURL = FileManager.default.temporaryDirectory.appendingPathComponent("faceforge_backend.log")
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        if let fh = try? FileHandle(forWritingTo: logURL) {
            proc.standardOutput = fh
            proc.standardError = fh
        }

        try proc.run()
        self.serverProcess = proc
        Self.logger.info("Python AI motoru başlatılıyor (kök: \(engineRoot.path, privacy: .public))...")

        for _ in 0..<40 {
            if (try? await fetchHealth()) != nil {
                Self.logger.info("Python AI motoru hazır (port \(self.port)).")
                return
            }
            try await Task.sleep(nanoseconds: 250_000_000)
        }
        throw EngineClientError.backendNotStarted
    }

    public func stopOwnedBackend() {
        if let proc = serverProcess, proc.isRunning {
            proc.terminate()
            Self.logger.info("FaceForge Python arka uç süreci kapatıldı.")
        }
        serverProcess = nil
    }

    public func fetchHealth() async throws -> HealthStatusResult {
        try await getJSON(path: "/health")
    }

    public func fetchModels() async throws -> ModelInventoryResponse {
        try await getJSON(path: "/models")
    }

    public func downloadModel(modelID: String) async throws {
        struct Req: Codable { let model_id: String }
        struct Resp: Codable { let ok: Bool; let error: String? }
        let resp: Resp = try await postJSON(path: "/models/download", body: Req(model_id: modelID))
        if !resp.ok {
            throw EngineClientError.invalidServerResponse(resp.error ?? "İndirme başarısız")
        }
    }

    public func analyzeVideo(videoPath: String, detectorBackend: String) async throws -> VideoAnalysisResult {
        struct Req: Codable { let video_path: String; let detector_backend: String; let sample_frames: Int }
        return try await postJSON(
            path: "/analyze-video",
            body: Req(video_path: videoPath, detector_backend: detectorBackend, sample_frames: 20)
        )
    }

    public func analyzeImage(imagePath: String, detectorBackend: String) async throws -> VideoAnalysisResult {
        struct Req: Codable { let image_path: String; let detector_backend: String }
        return try await postJSON(
            path: "/analyze-image",
            body: Req(image_path: imagePath, detector_backend: detectorBackend)
        )
    }

    public func previewFrame(request: SwapPipelineRequest) async throws -> PreviewFrameResult {
        try await postJSON(path: "/preview-frame", body: request)
    }

    public func swapPhoto(request: SwapPipelineRequest) async throws -> PhotoSwapResult {
        try await postJSON(path: "/swap-photo", body: request)
    }

    public func startJob(request: SwapPipelineRequest) async throws -> JobStartResult {
        try await postJSON(path: "/jobs/start", body: request)
    }

    public func fetchJobStatus(jobID: String) async throws -> JobStatusResult {
        try await getJSON(path: "/jobs/\(jobID)")
    }

    public func cancelJob(jobID: String) async throws {
        struct Empty: Codable {}
        struct Resp: Codable { let cancelled: Bool? }
        let _: Resp = try await postJSON(path: "/jobs/\(jobID)/cancel", body: Empty())
    }

    private func getJSON<T: Decodable>(path: String) async throws -> T {
        let url = baseURL.appendingPathComponent(path.trimmingCharacters(in: CharacterSet(charactersIn: "/")))
        let (data, response) = try await session.data(from: url)
        return try decodeResponse(data: data, response: response)
    }

    private func postJSON<Body: Encodable, T: Decodable>(path: String, body: Body) async throws -> T {
        let url = baseURL.appendingPathComponent(path.trimmingCharacters(in: CharacterSet(charactersIn: "/")))
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONEncoder().encode(body)
        let (data, response) = try await session.data(for: req)
        return try decodeResponse(data: data, response: response)
    }

    private func decodeResponse<T: Decodable>(data: Data, response: URLResponse) throws -> T {
        if let http = response as? HTTPURLResponse, http.statusCode >= 400 {
            if let dict = try? JSONDecoder().decode([String: String].self, from: data),
               let msg = dict["error"] {
                throw EngineClientError.invalidServerResponse(msg)
            }
            throw EngineClientError.invalidServerResponse("HTTP \(http.statusCode)")
        }
        return try JSONDecoder().decode(T.self, from: data)
    }
}

