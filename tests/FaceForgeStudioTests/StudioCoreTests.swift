import AppKit
import Foundation
import LiveSwapCore
import Testing
@testable import FaceForgeCore

@Suite("FaceForge Studio Çekirdek ve Arayüz Testleri", .serialized)
struct StudioCoreTests {
    private func makeSolidImage(size: NSSize, color: NSColor) -> NSImage {
        let img = NSImage(size: size)
        img.lockFocus()
        color.setFill()
        NSRect(origin: .zero, size: size).fill()
        img.unlockFocus()
        return img
    }

    @MainActor
    @Test("StudioMainWindow ve SplitComparisonView çökmeden oluşturulur")
    func studioWindowInitializesCleanly() {
        _ = NSApplication.shared
        let win = StudioMainWindow(autoBootBackend: false)
        #expect(win.title.contains("FaceForge Studio"))

        let split = SplitComparisonView(frame: NSRect(x: 0, y: 0, width: 640, height: 360))
        split.setSplitRatio(1.5)
        #expect(split.splitRatio <= 0.98)
        split.setSplitRatio(-0.5)
        #expect(split.splitRatio >= 0.02)

        win.close()
    }

    @MainActor
    @Test("Ana pencere tam boyut açılır ve paneller çökmez")
    func testMainWindowLayoutHasFullSizeAndNonCollapsedPanels() {
        _ = NSApplication.shared
        let win = StudioMainWindow(autoBootBackend: false)
        win.contentView?.layoutSubtreeIfNeeded()

        #expect(win.frame.width >= 1200)
        #expect(win.frame.height >= 800)
        #expect(win.leftPaneFrameForTesting.width == 280)
        #expect(win.rightPaneFrameForTesting.width == 340)
        #expect(win.viewportFrameForTesting.width >= 440)
        #expect(win.viewportFrameForTesting.height >= 420)

        win.close()
    }

    @MainActor
    @Test("SplitComparisonView tek görsel ve çift görsel karşılaştırmasını doğru çizer")
    func testSplitComparisonViewSingleAndDualImageDrawing() throws {
        _ = NSApplication.shared
        let split = SplitComparisonView(frame: NSRect(x: 0, y: 0, width: 640, height: 360))
        let redImg = makeSolidImage(size: NSSize(width: 640, height: 360), color: NSColor(srgbRed: 1, green: 0, blue: 0, alpha: 1))
        let greenImg = makeSolidImage(size: NSSize(width: 640, height: 360), color: NSColor(srgbRed: 0, green: 1, blue: 0, alpha: 1))

        // Yalnız beforeImage varken sağ yarı kırpılmamalı
        split.beforeImage = redImg
        split.afterImage = nil
        let repSingle = try #require(split.bitmapImageRepForCachingDisplay(in: split.bounds))
        split.cacheDisplay(in: split.bounds, to: repSingle)
        let leftX1 = Int(Double(repSingle.pixelsWide) * 0.25)
        let rightX1 = Int(Double(repSingle.pixelsWide) * 0.75)
        let midY1 = repSingle.pixelsHigh / 2
        let singleLeft = repSingle.colorAt(x: leftX1, y: midY1)?.usingColorSpace(.sRGB)
        let singleRight = repSingle.colorAt(x: rightX1, y: midY1)?.usingColorSpace(.sRGB)
        #expect((singleLeft?.redComponent ?? 0) > 0.7)
        #expect((singleRight?.redComponent ?? 0) > 0.7)

        // İki görsel varken sol kırmızı, sağ yeşil çizilmeli
        split.afterImage = greenImg
        split.setSplitRatio(0.50)
        let repDual = try #require(split.bitmapImageRepForCachingDisplay(in: split.bounds))
        split.cacheDisplay(in: split.bounds, to: repDual)
        let leftX2 = Int(Double(repDual.pixelsWide) * 0.25)
        let rightX2 = Int(Double(repDual.pixelsWide) * 0.75)
        let midY2 = repDual.pixelsHigh / 2
        let dualLeft = repDual.colorAt(x: leftX2, y: midY2)?.usingColorSpace(.sRGB)
        let dualRight = repDual.colorAt(x: rightX2, y: midY2)?.usingColorSpace(.sRGB)
        #expect((dualLeft?.redComponent ?? 0) > 0.7)
        #expect((dualLeft?.greenComponent ?? 1) < 0.2)
        #expect((dualRight?.greenComponent ?? 0) > 0.7)
        #expect((dualRight?.redComponent ?? 1) < 0.2)
    }

    @Test("SwapPipelineRequest JSON kodlama varsayılanları doğru")
    func pipelineRequestEncodesDefaults() throws {
        let req = SwapPipelineRequest(video_path: "/tmp/test.mp4")
        let data = try JSONEncoder().encode(req)
        let decoded = try JSONDecoder().decode(SwapPipelineRequest.self, from: data)
        #expect(decoded.swapper_model == "hyperswap_1a_256")
        #expect(decoded.pixel_boost == "512x512")
        #expect(decoded.use_landmarker_68 == true)
        #expect(decoded.xseg_mode == "ensemble")
        #expect(decoded.restorer_model == "codeformer")
        #expect(decoded.identity_strength == 0.50)
        #expect(decoded.codeformer_weight == 0.70)
        #expect(decoded.sharpen_amount == 0.15)
        #expect(decoded.video_encoder == "h264_videotoolbox")
        #expect(decoded.use_xseg == true)
        #expect(decoded.use_bisenet == true)
    }

    @Test("EngineClient arka uç kökünü ve Python yolunu doğrular")
    func engineClientResolvesRoot() {
        let client = EngineClient.shared
        #expect(FileManager.default.isExecutableFile(atPath: client.pythonExecutable))
        let root = client.resolveEngineRootURL()
        #expect(FileManager.default.fileExists(atPath: root.appendingPathComponent("backend/server.py").path))
    }

    @MainActor
    @Test("Fotoğraf modu geçişi düğmeleri ve pencere düzenini bozmaz")
    func testPhotoModeToggleUpdatesButtonsAndPreservesLayout() {
        _ = NSApplication.shared
        let previous = LocalizationManager.shared.currentLanguage
        LocalizationManager.shared.setLanguage(.tr, persist: false)
        defer { LocalizationManager.shared.setLanguage(previous, persist: false) }

        let win = StudioMainWindow(autoBootBackend: false)
        win.contentView?.layoutSubtreeIfNeeded()

        #expect(win.isPhotoModeForTesting == false)
        #expect(win.previewButtonTitleForTesting == "Bu Kareyi Önizle")
        #expect(win.renderButtonTitleForTesting == "Videoyu Dışa Aktar")

        win.setPhotoModeForTesting(true)
        win.contentView?.layoutSubtreeIfNeeded()
        #expect(win.isPhotoModeForTesting == true)
        #expect(win.previewButtonTitleForTesting == "Fotoğrafı Önizle")
        #expect(win.renderButtonTitleForTesting == "Fotoğrafı Kaydet (.png / .jpg)")
        #expect(win.frame.width >= 1200)
        #expect(win.viewportFrameForTesting.width >= 440)
        #expect(win.viewportFrameForTesting.height >= 420)

        win.setPhotoModeForTesting(false)
        #expect(win.isPhotoModeForTesting == false)
        #expect(win.previewButtonTitleForTesting == "Bu Kareyi Önizle")
        #expect(win.renderButtonTitleForTesting == "Videoyu Dışa Aktar")

        win.close()
    }

    @MainActor
    @Test("Canlı Kamera sekmesi geçişi LiveCameraWorkspaceView görünümünü açıp kapatır")
    func testLiveCameraTabToggleShowsLiveWorkspaceAndRestoresLayout() {
        _ = NSApplication.shared
        let win = StudioMainWindow(autoBootBackend: false)
        win.contentView?.layoutSubtreeIfNeeded()

        #expect(win.isLiveModeForTesting == false)
        #expect(win.isLiveWorkspaceHiddenForTesting == true)

        win.setLiveModeForTesting(true)
        win.contentView?.layoutSubtreeIfNeeded()
        #expect(win.isLiveModeForTesting == true)
        #expect(win.isLiveWorkspaceHiddenForTesting == false)
        #expect(win.liveWorkspaceFrameForTesting.width >= 1000)
        #expect(win.liveWorkspaceFrameForTesting.height >= 600)

        win.setLiveModeForTesting(false)
        win.contentView?.layoutSubtreeIfNeeded()
        #expect(win.isLiveModeForTesting == false)
        #expect(win.isLiveWorkspaceHiddenForTesting == true)
        #expect(win.viewportFrameForTesting.width >= 440)

        win.close()
    }

    @MainActor
    @Test("6 dil anlık geçişi FaceForge Studio pencere, düğme ve düzenini korur")
    func testMultiLanguageSwitchUpdatesStudioWindowAndPreservesLayout() async {
        _ = NSApplication.shared
        let previous = LocalizationManager.shared.currentLanguage
        defer { LocalizationManager.shared.setLanguage(previous, persist: false) }

        LocalizationManager.shared.setLanguage(.tr, persist: false)
        let win = StudioMainWindow(autoBootBackend: false)
        win.contentView?.layoutSubtreeIfNeeded()

        for lang in [AppLanguage.en, .de, .es, .fr, .it, .tr] {
            LocalizationManager.shared.setLanguage(lang, persist: false)
            await Task.yield()
            win.contentView?.layoutSubtreeIfNeeded()

            #expect(win.title == LocalizationManager.shared.text("studio.window.title", language: lang))
            #expect(win.previewButtonTitleForTesting == LocalizationManager.shared.text("studio.btn.preview_video", language: lang))
            #expect(win.renderButtonTitleForTesting == LocalizationManager.shared.text("studio.btn.render_video", language: lang))
            #expect(win.leftPaneFrameForTesting.width == 280)
            #expect(win.rightPaneFrameForTesting.width == 340)
            #expect(win.viewportFrameForTesting.width >= 440)
        }

        win.close()
    }
}

