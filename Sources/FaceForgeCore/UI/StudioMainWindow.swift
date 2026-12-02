import AppKit
import AVFoundation
import Foundation
import LiveSwapCore

/// AppKit Karanlık Mod + Glassmorphism FaceForge Studio ana penceresi.
@MainActor
public final class StudioMainWindow: NSWindow {
    private enum StudioTab {
        case video
        case photo
        case live
    }

    private let client = EngineClient.shared

    // Durum
    private var activeTab: StudioTab = .video
    private var isPhotoMode: Bool = false
    private var selectedVideoURL: URL?
    private var selectedTargetPhotoURL: URL?
    private var currentVideoAsset: AVURLAsset?
    private var currentVideoFPS: Double = 30.0
    private var framePreviewTask: Task<Void, Never>?
    private var sourceImageURLs: [URL] = []
    private var videoAnalysis: VideoAnalysisResult?
    private var photoAnalysis: VideoAnalysisResult?
    private var personMappingSourcesByMode: [Bool: [String: [URL]]] = [false: [:], true: [:]]
    private var personMappingSkipByMode: [Bool: Set<String>] = [false: [], true: []]
    private var currentFrameIndex: Int = 0
    private var activeJobID: String?
    private var pollTimer: Timer?

    // Üç ana sütun referansı (düzen ve test doğrulaması için)
    private var leftPaneView = NSView()
    private var centerPaneView = NSView()
    private var rightPaneView = NSView()
    private let liveWorkspaceView = LiveCameraWorkspaceView(autoBootBackend: false)

    public var viewportFrameForTesting: NSRect { comparisonView.frame }
    public var leftPaneFrameForTesting: NSRect { leftPaneView.frame }
    public var rightPaneFrameForTesting: NSRect { rightPaneView.frame }
    public var liveWorkspaceFrameForTesting: NSRect { liveWorkspaceView.frame }
    public var isLiveWorkspaceHiddenForTesting: Bool { liveWorkspaceView.isHidden }
    public var previewButtonTitleForTesting: String { previewBtn.title }
    public var renderButtonTitleForTesting: String { renderBtn.title }
    public var isPhotoModeForTesting: Bool { isPhotoMode }
    public var isLiveModeForTesting: Bool { activeTab == .live }

    public func setPhotoModeForTesting(_ photoMode: Bool) {
        applyMode(photoMode: photoMode)
    }

    public func setLiveModeForTesting(_ liveMode: Bool) {
        applyTab(liveMode ? .live : (isPhotoMode ? .photo : .video))
    }

    public func stopLiveSessionIfActive() {
        liveWorkspaceView.stopActiveSession()
    }

    // Üst kontroller
    private let statusDot = NSView()
    private let statusLabel = NSTextField(labelWithString: "AI Motoru Başlatılıyor...")
    private lazy var modeSegment = NSSegmentedControl(
        labels: ["🎬 Video Modu", "📸 Fotoğraf Modu", "📷 Canlı Kamera"],
        trackingMode: .selectOne,
        target: self,
        action: #selector(modeSegmentChanged)
    )
    private let previewBtn = NSButton(title: "Bu Kareyi Önizle", target: nil, action: nil)
    private let renderBtn = NSButton(title: "Videoyu Dışa Aktar", target: nil, action: nil)
    private let cancelBtn = NSButton(title: "İptal", target: nil, action: nil)

    // Sol panel: Kaynaklar ve Kişiler
    private let sourceCountLabel = NSTextField(labelWithString: "0 referans yüz seçili")
    private let sourceThumbsStack = NSStackView()
    private let videoInfoLabel = NSTextField(labelWithString: "Video veya fotoğraf seçilmedi")
    private lazy var analyzeTargetBtn = makeActionButton("Videodaki Kişileri Tara", symbol: "person.2.viewfinder", action: #selector(analyzeTargetClicked))
    private let clustersStack = NSStackView()

    // Orta panel: Önce / Sonra ve Zaman Çizelgesi
    private let comparisonView = SplitComparisonView(frame: .zero)
    private let frameSlider = NSSlider(value: 0, minValue: 0, maxValue: 100, target: nil, action: nil)
    private let frameInfoLabel = NSTextField(labelWithString: "Kare: 0 / 0 • Süre: —")
    private let progressBar = NSProgressIndicator()
    private let jobStatsLabel = NSTextField(labelWithString: "Hazır — Apple M5 Max (CoreML + MPS + VideoToolbox)")

    // Sağ panel: Motorlar & Ayarlar
    private let swapperPopup = NSPopUpButton(frame: .zero, pullsDown: false)
    private let pixelBoostPopup = NSPopUpButton(frame: .zero, pullsDown: false)
    private let detectorPopup = NSPopUpButton(frame: .zero, pullsDown: false)
    private let xsegModePopup = NSPopUpButton(frame: .zero, pullsDown: false)
    private let bisenetModelPopup = NSPopUpButton(frame: .zero, pullsDown: false)
    private let areaMaskPopup = NSPopUpButton(frame: .zero, pullsDown: false)
    private let restorerPopup = NSPopUpButton(frame: .zero, pullsDown: false)
    private let encoderPopup = NSPopUpButton(frame: .zero, pullsDown: false)

    private let identitySlider = NSSlider(value: 0.50, minValue: 0.0, maxValue: 1.0, target: nil, action: nil)
    private let paddingSlider = NSSlider(value: 4.0, minValue: 0.0, maxValue: 25.0, target: nil, action: nil)
    private let featherSlider = NSSlider(value: 0.30, minValue: 0.05, maxValue: 0.65, target: nil, action: nil)
    private let labStrengthSlider = NSSlider(value: 0.35, minValue: 0.0, maxValue: 1.0, target: nil, action: nil)
    private let sharpenSlider = NSSlider(value: 0.15, minValue: 0.0, maxValue: 1.0, target: nil, action: nil)
    private let restorerBlendSlider = NSSlider(value: 0.80, minValue: 0.0, maxValue: 1.0, target: nil, action: nil)
    private let codeformerWeightSlider = NSSlider(value: 0.70, minValue: 0.0, maxValue: 1.0, target: nil, action: nil)
    private let ageSlider = NSSlider(value: 0, minValue: -25, maxValue: 40, target: nil, action: nil)
    private let ageValueLabel = NSTextField(labelWithString: "0 yıl")
    private let expressionSlider = NSSlider(value: 0.0, minValue: 0.0, maxValue: 1.0, target: nil, action: nil)

    private let landmarker68Switch = NSSwitch()
    private let bisenetSwitch = NSSwitch()
    private let glassesSwitch = NSSwitch()
    private let eyesSwitch = NSSwitch()
    private let mouthSwitch = NSSwitch()
    private let sam2Switch = NSSwitch()
    private let labColorSwitch = NSSwitch()
    private let poissonBlendSwitch = NSSwitch()
    private let temporalSwitch = NSSwitch()

    private let lipsyncStatusLabel = NSTextField(labelWithString: "MuseTalk / LatentSync durumu kontrol ediliyor...")

    private let swapperIDs = [
        ("hyperswap_1a_256", "HyperSwap 1A (256px • Doğal)"),
        ("hyperswap_1b_256", "HyperSwap 1B (256px • Kimlik)"),
        ("hyperswap_1c_256", "HyperSwap 1C (256px • Dengeli)"),
        ("alphaface_256", "AlphaFace (256px • Zor Açı/Profil)"),
        ("ghost_1_256", "Ghost 1 (256px • Doğal Işık)"),
        ("simswap_512", "SimSwap (512px • Ultra Net)"),
        ("uniface_256", "UniFace (256px • FFHQ)"),
        ("inswapper_128", "InSwapper (128px • Çok Hızlı)")
    ]

    private let pixelBoostIDs = [
        ("512x512", "512×512 (Önerilen)"),
        ("768x768", "768×768 (Yüksek Detay)"),
        ("1024x1024", "1024×1024 (Ultra HD)"),
        ("1x", "1× Model Boyutu (Hızlı)")
    ]

    private let detectorIDs = [
        ("buffalo_l", "Buffalo-L / SCRFD (En İyi Doğruluk)"),
        ("yunet", "YuNet (Hafif / Hızlı)")
    ]

    private let xsegModeIDs = [
        ("ensemble", "XSeg Ensemble (1+2+3 Birleşik)"),
        ("xseg_1", "XSeg v1 (Hızlı)"),
        ("xseg_2", "XSeg v2 (Detaylı)"),
        ("xseg_3", "XSeg v3 (İnce Ayrıntı)"),
        ("none", "Kapalı")
    ]

    private let bisenetModelIDs = [
        ("bisenet_34", "BiSeNet ResNet-34 (Hassas)"),
        ("bisenet_18", "BiSeNet ResNet-18 (Hızlı)")
    ]

    private let areaMaskIDs = [
        ("full", "Tam Yüz"),
        ("upper_face", "Üst Yüz (Göz & Alın)"),
        ("lower_face", "Alt Yüz (Yanak & Çene)"),
        ("mouth_only", "Yalnız Ağız")
    ]

    private let restorerIDs = [
        ("codeformer", "CodeFormer (512px • En Dengeli)"),
        ("gpen_bfr_1024", "GPEN-BFR 1024 (Ultra HD)"),
        ("restoreformer_pp", "RestoreFormer++ (Doğal Doku)"),
        ("gpen_bfr_512", "GPEN-BFR 512 (Hızlı CoreML)"),
        ("keep_video", "KEEP (Video-Aware MPS)"),
        ("gfpgan_1.4", "GFPGAN v1.4 (CoreML)"),
        ("none", "Kapalı")
    ]

    private let encoderIDs = [
        ("h264_videotoolbox", "H.264 Hardware (VideoToolbox)"),
        ("hevc_videotoolbox", "HEVC / H.265 (VideoToolbox)")
    ]

    public init(autoBootBackend: Bool = true) {
        let initialSize = NSSize(width: 1280, height: 840)
        super.init(
            contentRect: NSRect(origin: .zero, size: initialSize),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        title = "FaceForge Studio — Apple Silicon AI Video Face-Swap"
        minSize = NSSize(width: 1120, height: 720)
        appearance = NSAppearance(named: .darkAqua)
        titlebarAppearsTransparent = true
        backgroundColor = NSColor(srgbRed: 0.07, green: 0.08, blue: 0.11, alpha: 1.0)
        isReleasedWhenClosed = false

        buildUI(initialSize: initialSize)
        setContentSize(initialSize)
        center()
        if autoBootBackend {
            bootBackend()
        }
    }

    private func buildUI(initialSize: NSSize) {
        let root = NSView(frame: NSRect(origin: .zero, size: initialSize))
        root.translatesAutoresizingMaskIntoConstraints = true
        root.autoresizingMask = [.width, .height]
        contentView = root

        let topBar = buildTopToolbar()
        let leftPane = buildLeftSourceAndPersonsPane()
        let centerPane = buildCenterViewportPane()
        let rightPane = buildRightInspectorPane()

        self.leftPaneView = leftPane
        self.centerPaneView = centerPane
        self.rightPaneView = rightPane

        topBar.translatesAutoresizingMaskIntoConstraints = false
        leftPane.translatesAutoresizingMaskIntoConstraints = false
        centerPane.translatesAutoresizingMaskIntoConstraints = false
        rightPane.translatesAutoresizingMaskIntoConstraints = false
        liveWorkspaceView.translatesAutoresizingMaskIntoConstraints = false
        liveWorkspaceView.isHidden = true

        root.addSubview(topBar)
        root.addSubview(leftPane)
        root.addSubview(centerPane)
        root.addSubview(rightPane)
        root.addSubview(liveWorkspaceView)

        NSLayoutConstraint.activate([
            topBar.leadingAnchor.constraint(equalTo: root.leadingAnchor, constant: 14),
            topBar.trailingAnchor.constraint(equalTo: root.trailingAnchor, constant: -14),
            topBar.topAnchor.constraint(equalTo: root.topAnchor, constant: 10),
            topBar.heightAnchor.constraint(equalToConstant: 48),

            leftPane.leadingAnchor.constraint(equalTo: root.leadingAnchor, constant: 14),
            leftPane.widthAnchor.constraint(equalToConstant: 280),
            leftPane.topAnchor.constraint(equalTo: topBar.bottomAnchor, constant: 10),
            leftPane.bottomAnchor.constraint(equalTo: root.bottomAnchor, constant: -14),

            rightPane.trailingAnchor.constraint(equalTo: root.trailingAnchor, constant: -14),
            rightPane.widthAnchor.constraint(equalToConstant: 340),
            rightPane.topAnchor.constraint(equalTo: topBar.bottomAnchor, constant: 10),
            rightPane.bottomAnchor.constraint(equalTo: root.bottomAnchor, constant: -14),

            centerPane.leadingAnchor.constraint(equalTo: leftPane.trailingAnchor, constant: 12),
            centerPane.trailingAnchor.constraint(equalTo: rightPane.leadingAnchor, constant: -12),
            centerPane.topAnchor.constraint(equalTo: topBar.bottomAnchor, constant: 10),
            centerPane.bottomAnchor.constraint(equalTo: root.bottomAnchor, constant: -14),
            centerPane.widthAnchor.constraint(greaterThanOrEqualToConstant: 440),

            liveWorkspaceView.leadingAnchor.constraint(equalTo: root.leadingAnchor, constant: 14),
            liveWorkspaceView.trailingAnchor.constraint(equalTo: root.trailingAnchor, constant: -14),
            liveWorkspaceView.topAnchor.constraint(equalTo: topBar.bottomAnchor, constant: 10),
            liveWorkspaceView.bottomAnchor.constraint(equalTo: root.bottomAnchor, constant: -14),
        ])
    }

    private func buildTopToolbar() -> NSView {
        let bar = makeGlassPanel()

        let titleLbl = NSTextField(labelWithString: "FaceForge Studio")
        titleLbl.font = .systemFont(ofSize: 15, weight: .bold)
        titleLbl.textColor = .white

        statusDot.wantsLayer = true
        statusDot.layer?.cornerRadius = 5
        statusDot.layer?.backgroundColor = NSColor.systemOrange.cgColor
        statusDot.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            statusDot.widthAnchor.constraint(equalToConstant: 10),
            statusDot.heightAnchor.constraint(equalToConstant: 10)
        ])

        statusLabel.font = .systemFont(ofSize: 12, weight: .medium)
        statusLabel.textColor = .secondaryLabelColor
        statusLabel.lineBreakMode = .byTruncatingTail
        statusLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        modeSegment.selectedSegment = 0
        modeSegment.segmentStyle = .texturedRounded
        modeSegment.setContentCompressionResistancePriority(.required, for: .horizontal)

        previewBtn.target = self
        previewBtn.action = #selector(previewCurrentFrameClicked)
        previewBtn.bezelStyle = .rounded
        previewBtn.setContentCompressionResistancePriority(.required, for: .horizontal)

        renderBtn.target = self
        renderBtn.action = #selector(startRenderClicked)
        renderBtn.bezelStyle = .rounded
        renderBtn.keyEquivalent = "\r"
        renderBtn.setContentCompressionResistancePriority(.required, for: .horizontal)

        cancelBtn.target = self
        cancelBtn.action = #selector(cancelRenderClicked)
        cancelBtn.bezelStyle = .rounded
        cancelBtn.isHidden = true

        let spacer = NSView()
        spacer.setContentHuggingPriority(.init(1), for: .horizontal)
        spacer.setContentCompressionResistancePriority(.init(1), for: .horizontal)

        let row = NSStackView(views: [titleLbl, statusDot, statusLabel, spacer, modeSegment, previewBtn, cancelBtn, renderBtn])
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 10
        row.edgeInsets = NSEdgeInsets(top: 8, left: 14, bottom: 8, right: 14)
        row.translatesAutoresizingMaskIntoConstraints = false
        bar.addSubview(row)

        NSLayoutConstraint.activate([
            row.leadingAnchor.constraint(equalTo: bar.leadingAnchor),
            row.trailingAnchor.constraint(equalTo: bar.trailingAnchor),
            row.topAnchor.constraint(equalTo: bar.topAnchor),
            row.bottomAnchor.constraint(equalTo: bar.bottomAnchor)
        ])
        return bar
    }

    private func buildLeftSourceAndPersonsPane() -> NSView {
        let panel = makeGlassPanel()

        let pickVideoBtn = makeActionButton("Hedef Video Seç (.mp4 / .mov)", symbol: "film", action: #selector(pickVideoClicked))
        let pickPhotoBtn = makeActionButton("Hedef Fotoğraf Seç (.png / .jpg / .heic)", symbol: "photo", action: #selector(pickTargetPhotoClicked))
        let pickSourcesBtn = makeActionButton("Kaynak Yüz Ekle (Çoklu Açı)", symbol: "person.crop.circle.badge.plus", action: #selector(pickSourcesClicked))

        videoInfoLabel.font = .systemFont(ofSize: 11.5)
        videoInfoLabel.textColor = .secondaryLabelColor
        videoInfoLabel.lineBreakMode = .byTruncatingMiddle

        sourceCountLabel.font = .systemFont(ofSize: 11.5, weight: .medium)
        sourceCountLabel.textColor = .controlAccentColor

        sourceThumbsStack.orientation = .horizontal
        sourceThumbsStack.alignment = .centerY
        sourceThumbsStack.spacing = 6
        sourceThumbsStack.translatesAutoresizingMaskIntoConstraints = false

        let sourceThumbsScroll = NSScrollView()
        sourceThumbsScroll.drawsBackground = false
        sourceThumbsScroll.borderType = .noBorder
        sourceThumbsScroll.hasHorizontalScroller = true
        sourceThumbsScroll.hasVerticalScroller = false
        sourceThumbsScroll.autohidesScrollers = true
        sourceThumbsScroll.translatesAutoresizingMaskIntoConstraints = false
        let thumbsDoc = NSView()
        thumbsDoc.translatesAutoresizingMaskIntoConstraints = false
        thumbsDoc.addSubview(sourceThumbsStack)
        sourceThumbsScroll.documentView = thumbsDoc
        NSLayoutConstraint.activate([
            sourceThumbsScroll.heightAnchor.constraint(equalToConstant: 44),
            sourceThumbsStack.leadingAnchor.constraint(equalTo: thumbsDoc.leadingAnchor),
            sourceThumbsStack.trailingAnchor.constraint(equalTo: thumbsDoc.trailingAnchor),
            sourceThumbsStack.topAnchor.constraint(equalTo: thumbsDoc.topAnchor),
            sourceThumbsStack.bottomAnchor.constraint(equalTo: thumbsDoc.bottomAnchor),
            thumbsDoc.heightAnchor.constraint(equalTo: sourceThumbsScroll.contentView.heightAnchor)
        ])
        rebuildSourceThumbnails()

        let personsHeader = NSTextField(labelWithString: "Tespit Edilen Kişiler (A→X, B→Y)")
        personsHeader.font = .systemFont(ofSize: 12.5, weight: .semibold)
        personsHeader.textColor = .white

        clustersStack.orientation = .vertical
        clustersStack.alignment = .width
        clustersStack.spacing = 8

        let scroll = NSScrollView()
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        scroll.hasVerticalScroller = true
        scroll.translatesAutoresizingMaskIntoConstraints = false
        let doc = FlippedContainerView()
        doc.translatesAutoresizingMaskIntoConstraints = false
        clustersStack.translatesAutoresizingMaskIntoConstraints = false
        doc.addSubview(clustersStack)
        scroll.documentView = doc

        NSLayoutConstraint.activate([
            clustersStack.leadingAnchor.constraint(equalTo: doc.leadingAnchor),
            clustersStack.trailingAnchor.constraint(equalTo: doc.trailingAnchor),
            clustersStack.topAnchor.constraint(equalTo: doc.topAnchor),
            clustersStack.bottomAnchor.constraint(equalTo: doc.bottomAnchor),
            doc.widthAnchor.constraint(equalTo: scroll.contentView.widthAnchor)
        ])

        setClustersPlaceholder("Video veya fotoğraf tarandığında sahnedeki benzersiz kişiler burada listelenir.")

        let headerStack = NSStackView(views: [
            makeSectionHeader("1. Medya ve Kimlikler", symbol: "photo.stack"),
            pickVideoBtn,
            pickPhotoBtn,
            videoInfoLabel,
            pickSourcesBtn,
            sourceCountLabel,
            sourceThumbsScroll,
            analyzeTargetBtn,
            makeSeparator(),
            personsHeader
        ])
        headerStack.orientation = .vertical
        headerStack.alignment = .width
        headerStack.spacing = 7
        headerStack.translatesAutoresizingMaskIntoConstraints = false

        panel.addSubview(headerStack)
        panel.addSubview(scroll)
        NSLayoutConstraint.activate([
            headerStack.leadingAnchor.constraint(equalTo: panel.leadingAnchor, constant: 12),
            headerStack.trailingAnchor.constraint(equalTo: panel.trailingAnchor, constant: -12),
            headerStack.topAnchor.constraint(equalTo: panel.topAnchor, constant: 12),

            scroll.leadingAnchor.constraint(equalTo: panel.leadingAnchor, constant: 12),
            scroll.trailingAnchor.constraint(equalTo: panel.trailingAnchor, constant: -12),
            scroll.topAnchor.constraint(equalTo: headerStack.bottomAnchor, constant: 10),
            scroll.bottomAnchor.constraint(equalTo: panel.bottomAnchor, constant: -12),
            scroll.heightAnchor.constraint(greaterThanOrEqualToConstant: 220)
        ])
        return panel
    }

    private func buildCenterViewportPane() -> NSView {
        let panel = makeGlassPanel()

        comparisonView.translatesAutoresizingMaskIntoConstraints = false
        comparisonView.setContentHuggingPriority(.defaultLow, for: .vertical)
        comparisonView.setContentHuggingPriority(.defaultLow, for: .horizontal)
        comparisonView.setContentCompressionResistancePriority(.defaultLow, for: .vertical)
        comparisonView.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        frameSlider.isContinuous = true
        frameSlider.target = self
        frameSlider.action = #selector(frameSliderMoved)
        frameSlider.translatesAutoresizingMaskIntoConstraints = false

        frameInfoLabel.font = .monospacedDigitSystemFont(ofSize: 11.5, weight: .semibold)
        frameInfoLabel.textColor = .white
        frameInfoLabel.alignment = .right
        frameInfoLabel.translatesAutoresizingMaskIntoConstraints = false

        progressBar.style = .bar
        progressBar.isIndeterminate = false
        progressBar.minValue = 0
        progressBar.maxValue = 100
        progressBar.doubleValue = 0
        progressBar.translatesAutoresizingMaskIntoConstraints = false

        jobStatsLabel.font = .monospacedDigitSystemFont(ofSize: 11.5, weight: .medium)
        jobStatsLabel.textColor = .secondaryLabelColor
        jobStatsLabel.lineBreakMode = .byTruncatingTail
        jobStatsLabel.translatesAutoresizingMaskIntoConstraints = false

        let timelineRow = NSView()
        timelineRow.translatesAutoresizingMaskIntoConstraints = false
        timelineRow.addSubview(frameSlider)
        timelineRow.addSubview(frameInfoLabel)

        panel.addSubview(comparisonView)
        panel.addSubview(timelineRow)
        panel.addSubview(progressBar)
        panel.addSubview(jobStatsLabel)

        NSLayoutConstraint.activate([
            frameSlider.leadingAnchor.constraint(equalTo: timelineRow.leadingAnchor),
            frameSlider.centerYAnchor.constraint(equalTo: timelineRow.centerYAnchor),
            frameSlider.trailingAnchor.constraint(equalTo: frameInfoLabel.leadingAnchor, constant: -10),

            frameInfoLabel.trailingAnchor.constraint(equalTo: timelineRow.trailingAnchor),
            frameInfoLabel.centerYAnchor.constraint(equalTo: timelineRow.centerYAnchor),
            frameInfoLabel.widthAnchor.constraint(equalToConstant: 210),
            timelineRow.heightAnchor.constraint(equalToConstant: 24),

            comparisonView.leadingAnchor.constraint(equalTo: panel.leadingAnchor, constant: 12),
            comparisonView.trailingAnchor.constraint(equalTo: panel.trailingAnchor, constant: -12),
            comparisonView.topAnchor.constraint(equalTo: panel.topAnchor, constant: 12),
            comparisonView.heightAnchor.constraint(greaterThanOrEqualToConstant: 420),

            timelineRow.leadingAnchor.constraint(equalTo: panel.leadingAnchor, constant: 12),
            timelineRow.trailingAnchor.constraint(equalTo: panel.trailingAnchor, constant: -12),
            timelineRow.topAnchor.constraint(equalTo: comparisonView.bottomAnchor, constant: 10),

            progressBar.leadingAnchor.constraint(equalTo: panel.leadingAnchor, constant: 12),
            progressBar.trailingAnchor.constraint(equalTo: panel.trailingAnchor, constant: -12),
            progressBar.topAnchor.constraint(equalTo: timelineRow.bottomAnchor, constant: 10),

            jobStatsLabel.leadingAnchor.constraint(equalTo: panel.leadingAnchor, constant: 12),
            jobStatsLabel.trailingAnchor.constraint(equalTo: panel.trailingAnchor, constant: -12),
            jobStatsLabel.topAnchor.constraint(equalTo: progressBar.bottomAnchor, constant: 8),
            jobStatsLabel.bottomAnchor.constraint(equalTo: panel.bottomAnchor, constant: -12)
        ])
        return panel
    }

    private func buildRightInspectorPane() -> NSView {
        let panel = makeGlassPanel()

        populatePopup(swapperPopup, items: swapperIDs)
        populatePopup(pixelBoostPopup, items: pixelBoostIDs)
        populatePopup(detectorPopup, items: detectorIDs)
        populatePopup(xsegModePopup, items: xsegModeIDs)
        populatePopup(bisenetModelPopup, items: bisenetModelIDs)
        populatePopup(areaMaskPopup, items: areaMaskIDs)
        populatePopup(restorerPopup, items: restorerIDs)
        populatePopup(encoderPopup, items: encoderIDs)

        landmarker68Switch.state = .on
        bisenetSwitch.state = .on
        glassesSwitch.state = .on
        eyesSwitch.state = .off
        mouthSwitch.state = .off
        sam2Switch.state = .off
        labColorSwitch.state = .on
        poissonBlendSwitch.state = .off
        temporalSwitch.state = .on

        ageSlider.target = self
        ageSlider.action = #selector(ageSliderChanged)
        ageSlider.isContinuous = true
        ageValueLabel.font = .monospacedDigitSystemFont(ofSize: 11.5, weight: .semibold)
        ageValueLabel.textColor = .white
        ageValueLabel.alignment = .right
        NSLayoutConstraint.activate([ageValueLabel.widthAnchor.constraint(equalToConstant: 50)])

        lipsyncStatusLabel.font = .systemFont(ofSize: 11)
        lipsyncStatusLabel.textColor = .secondaryLabelColor
        lipsyncStatusLabel.maximumNumberOfLines = 2
        lipsyncStatusLabel.preferredMaxLayoutWidth = 300

        let downloadMuseBtn = makeActionButton("MuseTalk v1.5 İndir (3.2 GB)", symbol: "arrow.down.circle", action: #selector(downloadMuseTalkClicked))
        let downloadLatentBtn = makeActionButton("LatentSync 1.5 İndir (4.8 GB)", symbol: "arrow.down.circle", action: #selector(downloadLatentSyncClicked))

        let scroll = NSScrollView()
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        scroll.hasVerticalScroller = true

        let doc = FlippedContainerView()
        doc.translatesAutoresizingMaskIntoConstraints = false

        let form = NSStackView(views: [
            makeSectionHeader("2. Yüz Değiştirme & Çözünürlük", symbol: "wand.and.stars"),
            labeledRow("Swap Motoru", swapperPopup),
            labeledRow("Pixel Boost", pixelBoostPopup),
            labeledRow("Kimlik Dengesi", identitySlider),
            labeledRow("Yüz Dedektörü", detectorPopup),
            switchRow("68→5 Hassas Landmark", landmarker68Switch),
            makeSeparator(),
            makeSectionHeader("3. Maske, Renk & Stabilizasyon", symbol: "face.dashed"),
            labeledRow("Oklüzyon (XSeg)", xsegModePopup),
            labeledRow("BiSeNet Parser", bisenetModelPopup),
            switchRow("BiSeNet Yüz Maskesi", bisenetSwitch),
            switchRow("Gözlük Çerçevesini Koru", glassesSwitch),
            switchRow("Hedef Gözlerini Koru", eyesSwitch),
            switchRow("Hedef Ağzını Koru", mouthSwitch),
            labeledRow("Alan Maskesi", areaMaskPopup),
            switchRow("SAM 2.1 Zor Sahne", sam2Switch),
            labeledRow("Kenar Boşluğu (%)", paddingSlider),
            labeledRow("Kenar Yumuşatma", featherSlider),
            switchRow("Cilt LAB Renk Uyumu", labColorSwitch),
            labeledRow("Renk Uyumu Gücü", labStrengthSlider),
            switchRow("Poisson Harmanlama (Doğal Işık)", poissonBlendSwitch),
            labeledRow("Keskinleştirme", sharpenSlider),
            switchRow("One-Euro Stabilizasyon", temporalSwitch),
            makeSeparator(),
            makeSectionHeader("4. FFHQ 512/1024 Restorasyon", symbol: "sparkles"),
            labeledRow("Restorasyon", restorerPopup),
            labeledRow("CodeFormer Sadakat", codeformerWeightSlider),
            labeledRow("Karışım Oranı", restorerBlendSlider),
            makeSeparator(),
            makeSectionHeader("5. Yaratıcı Ek Modüller", symbol: "slider.horizontal.3"),
            labeledRow("FRAN Yaş", NSStackView(views: [ageSlider, ageValueLabel])),
            labeledRow("LivePortrait İfade", expressionSlider),
            makeSeparator(),
            makeSectionHeader("6. Dudak Senkronu & Çıktı", symbol: "waveform"),
            lipsyncStatusLabel,
            downloadMuseBtn,
            downloadLatentBtn,
            labeledRow("Video Kodlayıcı", encoderPopup)
        ])
        form.orientation = .vertical
        form.alignment = .width
        form.spacing = 9
        form.edgeInsets = NSEdgeInsets(top: 12, left: 12, bottom: 16, right: 12)
        form.translatesAutoresizingMaskIntoConstraints = false

        doc.addSubview(form)
        scroll.documentView = doc
        scroll.translatesAutoresizingMaskIntoConstraints = false
        panel.addSubview(scroll)

        NSLayoutConstraint.activate([
            scroll.leadingAnchor.constraint(equalTo: panel.leadingAnchor),
            scroll.trailingAnchor.constraint(equalTo: panel.trailingAnchor),
            scroll.topAnchor.constraint(equalTo: panel.topAnchor),
            scroll.bottomAnchor.constraint(equalTo: panel.bottomAnchor),

            form.leadingAnchor.constraint(equalTo: doc.leadingAnchor),
            form.trailingAnchor.constraint(equalTo: doc.trailingAnchor),
            form.topAnchor.constraint(equalTo: doc.topAnchor),
            form.bottomAnchor.constraint(equalTo: doc.bottomAnchor),
            doc.widthAnchor.constraint(equalTo: scroll.contentView.widthAnchor)
        ])
        return panel
    }

    // MARK: - Yardımcı Arayüz Oluşturucular

    private func makeGlassPanel() -> NSView {
        let v = NSVisualEffectView()
        v.material = .hudWindow
        v.blendingMode = .withinWindow
        v.state = .active
        v.appearance = NSAppearance(named: .darkAqua)
        v.wantsLayer = true
        v.layer?.cornerRadius = 12
        v.layer?.borderWidth = 1.0
        v.layer?.borderColor = NSColor.white.withAlphaComponent(0.12).cgColor
        return v
    }

    private func makeSectionHeader(_ text: String, symbol: String) -> NSView {
        let icon = NSImageView(image: NSImage(systemSymbolName: symbol, accessibilityDescription: nil) ?? NSImage())
        icon.contentTintColor = .controlAccentColor
        let lbl = NSTextField(labelWithString: text)
        lbl.font = .systemFont(ofSize: 12.5, weight: .bold)
        lbl.textColor = .white
        let row = NSStackView(views: [icon, lbl, NSView()])
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 6
        return row
    }

    private func makeActionButton(_ title: String, symbol: String, action: Selector) -> NSButton {
        let btn = NSButton(title: " \(title)", target: self, action: action)
        btn.image = NSImage(systemSymbolName: symbol, accessibilityDescription: nil)
        btn.imagePosition = .imageLeading
        btn.bezelStyle = .rounded
        return btn
    }

    private func makeSeparator() -> NSBox {
        let box = NSBox()
        box.boxType = .separator
        return box
    }

    private func switchRow(_ title: String, _ toggle: NSSwitch) -> NSView {
        let lbl = NSTextField(labelWithString: title)
        lbl.font = .systemFont(ofSize: 12)
        lbl.textColor = .labelColor
        lbl.setContentHuggingPriority(.defaultHigh, for: .horizontal)
        let spacer = NSView()
        spacer.setContentHuggingPriority(.init(1), for: .horizontal)
        spacer.setContentCompressionResistancePriority(.init(1), for: .horizontal)
        let row = NSStackView(views: [lbl, spacer, toggle])
        row.orientation = .horizontal
        row.alignment = .centerY
        return row
    }

    private func labeledRow(_ title: String, _ control: NSView) -> NSView {
        let lbl = NSTextField(labelWithString: title)
        lbl.font = .systemFont(ofSize: 12)
        lbl.textColor = .labelColor
        lbl.setContentHuggingPriority(.defaultHigh, for: .horizontal)
        lbl.setContentCompressionResistancePriority(.required, for: .horizontal)
        let spacer = NSView()
        spacer.setContentHuggingPriority(.init(1), for: .horizontal)
        spacer.setContentCompressionResistancePriority(.init(1), for: .horizontal)
        let row = NSStackView(views: [lbl, spacer, control])
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 8
        if control is NSSlider {
            NSLayoutConstraint.activate([control.widthAnchor.constraint(equalToConstant: 145)])
        } else if control is NSPopUpButton {
            NSLayoutConstraint.activate([control.widthAnchor.constraint(equalToConstant: 185)])
        }
        return row
    }

    private func populatePopup(_ popup: NSPopUpButton, items: [(String, String)]) {
        popup.removeAllItems()
        for (_, label) in items {
            popup.addItem(withTitle: label)
        }
        popup.selectItem(at: 0)
    }

    private func selectedID(_ popup: NSPopUpButton, from items: [(String, String)]) -> String {
        let idx = max(0, min(popup.indexOfSelectedItem, items.count - 1))
        return items[idx].0
    }

    private func setClustersPlaceholder(_ text: String) {
        clustersStack.arrangedSubviews.forEach { view in
            clustersStack.removeArrangedSubview(view)
            view.removeFromSuperview()
        }
        let emptyLbl = NSTextField(labelWithString: text)
        emptyLbl.font = .systemFont(ofSize: 11)
        emptyLbl.textColor = .secondaryLabelColor
        emptyLbl.maximumNumberOfLines = 3
        emptyLbl.preferredMaxLayoutWidth = 232
        clustersStack.addArrangedSubview(emptyLbl)
    }

    private func rebuildSourceThumbnails() {
        sourceThumbsStack.arrangedSubviews.forEach { view in
            sourceThumbsStack.removeArrangedSubview(view)
            view.removeFromSuperview()
        }

        if sourceImageURLs.isEmpty {
            let hint = NSTextField(labelWithString: "Seçilen kaynak yüz küçük resimleri burada görünür")
            hint.font = .systemFont(ofSize: 10.5)
            hint.textColor = .tertiaryLabelColor
            sourceThumbsStack.addArrangedSubview(hint)
            return
        }

        for url in sourceImageURLs {
            let imgView = NSImageView()
            imgView.image = NSImage(contentsOf: url)
            imgView.imageScaling = .scaleProportionallyUpOrDown
            imgView.wantsLayer = true
            imgView.layer?.cornerRadius = 6
            imgView.layer?.masksToBounds = true
            imgView.layer?.borderWidth = 1
            imgView.layer?.borderColor = NSColor.white.withAlphaComponent(0.18).cgColor
            imgView.toolTip = url.lastPathComponent
            imgView.translatesAutoresizingMaskIntoConstraints = false
            NSLayoutConstraint.activate([
                imgView.widthAnchor.constraint(equalToConstant: 38),
                imgView.heightAnchor.constraint(equalToConstant: 38)
            ])
            sourceThumbsStack.addArrangedSubview(imgView)
        }
    }

    private func loadVideoFramePreview(atFrame frameIdx: Int, immediate: Bool = false) {
        guard let url = selectedVideoURL else { return }
        let asset = currentVideoAsset ?? AVURLAsset(url: url)
        currentVideoAsset = asset

        framePreviewTask?.cancel()
        framePreviewTask = Task { [weak self] in
            if !immediate {
                try? await Task.sleep(nanoseconds: 45_000_000)
            }
            guard !Task.isCancelled else { return }

            do {
                var fps = self?.currentVideoFPS ?? 30.0
                if let tracks = try? await asset.loadTracks(withMediaType: .video),
                   let track = tracks.first {
                    let nominal = try? await track.load(.nominalFrameRate)
                    if let nominal, nominal > 1.0 {
                        fps = Double(nominal)
                    }
                }
                let duration = try await asset.load(.duration)
                let durationSec = max(0.0, CMTimeGetSeconds(duration))

                guard !Task.isCancelled else { return }

                let safeFPS = max(1.0, self?.videoAnalysis?.fps ?? fps)
                let totalFrames = self?.videoAnalysis?.total_frames ?? max(1, Int((durationSec * safeFPS).rounded()))
                let clampedIdx = max(0, min(frameIdx, max(0, totalFrames - 1)))
                let targetSec = min(max(0.0, Double(clampedIdx) / safeFPS), max(0.0, durationSec - 0.001))

                let generator = AVAssetImageGenerator(asset: asset)
                generator.appliesPreferredTrackTransform = true
                generator.requestedTimeToleranceBefore = .zero
                generator.requestedTimeToleranceAfter = .zero

                let time = CMTime(seconds: targetSec, preferredTimescale: 600)
                let (cgImage, _) = try await generator.image(at: time)
                guard !Task.isCancelled else { return }

                let img = NSImage(cgImage: cgImage, size: NSSize(width: cgImage.width, height: cgImage.height))
                guard let self, self.selectedVideoURL == url else { return }
                self.currentVideoFPS = safeFPS
                if self.videoAnalysis == nil {
                    self.frameSlider.minValue = 0
                    self.frameSlider.maxValue = Double(max(1, totalFrames - 1))
                    self.frameInfoLabel.stringValue = String(format: "Kare: %d / %d • %.1f sn", clampedIdx, totalFrames, durationSec)
                } else {
                    self.frameInfoLabel.stringValue = String(format: "Kare: %d / %d • %.2f sn", clampedIdx, totalFrames, targetSec)
                }
                self.comparisonView.beforeImage = img
            } catch {
                if !Task.isCancelled {
                    self?.jobStatsLabel.stringValue = "Video karesi çözülemedi; AI arka uç ile önizleme yapabilirsiniz."
                }
            }
        }
    }

    // MARK: - Motor Yaşam Döngüsü ve İşlemler

    private func bootBackend() {
        Task {
            do {
                try await client.ensureBackendRunning()
                let modelsResp = try await client.fetchModels()
                await MainActor.run {
                    self.statusDot.layer?.backgroundColor = NSColor.systemGreen.cgColor
                    self.statusLabel.stringValue = "AI Motoru Hazır (Port \(self.client.port) • CoreML + MPS)"
                    let museReady = modelsResp.models.first(where: { $0.id == "musetalk" })?.available ?? false
                    let latentReady = modelsResp.models.first(where: { $0.id == "latentsync" })?.available ?? false
                    self.lipsyncStatusLabel.stringValue = "MuseTalk: \(museReady ? "Hazır" : "İndirilebilir") • LatentSync: \(latentReady ? "Hazır" : "İndirilebilir")"
                    self.liveWorkspaceView.syncWithAlreadyRunningBackend()
                }
            } catch {
                await MainActor.run {
                    self.statusDot.layer?.backgroundColor = NSColor.systemRed.cgColor
                    self.statusLabel.stringValue = "Motor Hatası: \(error.localizedDescription)"
                }
            }
        }
    }

    // MARK: - Mod Değişimi ve Medya Seçimi

    @objc private func modeSegmentChanged() {
        switch modeSegment.selectedSegment {
        case 1: applyTab(.photo)
        case 2: applyTab(.live)
        default: applyTab(.video)
        }
    }

    private func applyTab(_ tab: StudioTab) {
        if activeTab == .live && tab != .live {
            liveWorkspaceView.stopActiveSession()
        }
        activeTab = tab
        if tab == .live {
            modeSegment.selectedSegment = 2
            leftPaneView.isHidden = true
            centerPaneView.isHidden = true
            rightPaneView.isHidden = true
            liveWorkspaceView.isHidden = false
            previewBtn.isHidden = true
            renderBtn.isHidden = true
            cancelBtn.isHidden = true
            return
        }

        leftPaneView.isHidden = false
        centerPaneView.isHidden = false
        rightPaneView.isHidden = false
        liveWorkspaceView.isHidden = true
        previewBtn.isHidden = false
        renderBtn.isHidden = false
        applyMode(photoMode: tab == .photo)
    }

    private func applyMode(photoMode: Bool) {
        activeTab = photoMode ? .photo : .video
        isPhotoMode = photoMode
        modeSegment.selectedSegment = photoMode ? 1 : 0
        leftPaneView.isHidden = false
        centerPaneView.isHidden = false
        rightPaneView.isHidden = false
        liveWorkspaceView.isHidden = true
        previewBtn.isHidden = false
        renderBtn.isHidden = false

        if photoMode {
            previewBtn.title = "Fotoğrafı Önizle"
            renderBtn.title = "Fotoğrafı Kaydet (.png / .jpg)"
            analyzeTargetBtn.title = " Fotoğraftaki Kişileri Tara"
            frameSlider.isEnabled = false

            if let photoURL = selectedTargetPhotoURL {
                let img = loadNSImage(from: photoURL)
                comparisonView.beforeImage = img
                comparisonView.afterImage = nil
                if let analysis = photoAnalysis {
                    videoInfoLabel.stringValue = "\(photoURL.lastPathComponent) (\(analysis.width)×\(analysis.height) px)"
                    frameInfoLabel.stringValue = "Fotoğraf: \(analysis.width)×\(analysis.height) px"
                    rebuildClusterCards(analysis.clusters)
                } else {
                    videoInfoLabel.stringValue = photoURL.lastPathComponent
                    updatePhotoResolutionLabel(from: img)
                    setClustersPlaceholder("Fotoğraftaki yüzleri görmek için 'Fotoğraftaki Kişileri Tara'ya tıklayın.")
                }
            } else {
                videoInfoLabel.stringValue = "Hedef fotoğraf seçilmedi (.png / .jpg / .heic)"
                frameInfoLabel.stringValue = "Fotoğraf Modu — Önce / Sonra"
                comparisonView.beforeImage = nil
                comparisonView.afterImage = nil
                setClustersPlaceholder("Fotoğraf tarandığında içindeki kişiler burada listelenir.")
            }
        } else {
            previewBtn.title = "Bu Kareyi Önizle"
            renderBtn.title = "Videoyu Dışa Aktar"
            analyzeTargetBtn.title = " Videodaki Kişileri Tara"
            frameSlider.isEnabled = true

            if let videoURL = selectedVideoURL {
                comparisonView.afterImage = nil
                if let analysis = videoAnalysis {
                    videoInfoLabel.stringValue = "\(videoURL.lastPathComponent) (\(analysis.width)×\(analysis.height), \(analysis.fps) fps)"
                    frameSlider.minValue = 0
                    frameSlider.maxValue = Double(max(1, analysis.total_frames - 1))
                    frameSlider.doubleValue = Double(currentFrameIndex)
                    frameInfoLabel.stringValue = "Kare: \(currentFrameIndex) / \(analysis.total_frames) • \(analysis.duration_sec) sn"
                    rebuildClusterCards(analysis.clusters)
                } else {
                    videoInfoLabel.stringValue = videoURL.lastPathComponent
                    setClustersPlaceholder("Videodaki kişiler taranıyor...")
                }
                loadVideoFramePreview(atFrame: currentFrameIndex, immediate: true)
            } else {
                videoInfoLabel.stringValue = "Video seçilmedi (.mp4 / .mov)"
                frameInfoLabel.stringValue = "Kare: 0 / 0 • Süre: —"
                comparisonView.beforeImage = nil
                comparisonView.afterImage = nil
                setClustersPlaceholder("Video tarandığında sahnedeki benzersiz kişiler burada listelenir.")
            }
        }
    }

    private func loadNSImage(from url: URL) -> NSImage? {
        if let direct = NSImage(contentsOf: url) {
            return direct
        }
        return nil
    }

    private func updatePhotoResolutionLabel(from image: NSImage?) {
        guard let image else {
            frameInfoLabel.stringValue = "Fotoğraf Modu"
            return
        }
        if let rep = image.representations.first, rep.pixelsWide > 0, rep.pixelsHigh > 0 {
            frameInfoLabel.stringValue = "Fotoğraf: \(rep.pixelsWide)×\(rep.pixelsHigh) px"
        } else {
            frameInfoLabel.stringValue = "Fotoğraf: \(Int(image.size.width))×\(Int(image.size.height)) px"
        }
    }

    @objc private func pickVideoClicked() {
        let panel = NSOpenPanel()
        panel.title = "İşlenecek Hedef Videoyu Seçin"
        panel.allowedContentTypes = [.mpeg4Movie, .quickTimeMovie, .movie]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            selectedVideoURL = url
            currentVideoAsset = AVURLAsset(url: url)
            videoAnalysis = nil
            personMappingSourcesByMode[false] = [:]
            personMappingSkipByMode[false] = []
            currentFrameIndex = 0
            frameSlider.doubleValue = 0
            applyMode(photoMode: false)
            loadVideoFramePreview(atFrame: 0, immediate: true)
            analyzeTargetClicked()
        }
    }

    @objc private func pickTargetPhotoClicked() {
        let panel = NSOpenPanel()
        panel.title = "Yüzü Değiştirilecek Hedef Fotoğrafı Seçin"
        panel.allowedContentTypes = [.png, .jpeg, .heic, .webP, .tiff, .bmp]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            selectedTargetPhotoURL = url
            photoAnalysis = nil
            personMappingSourcesByMode[true] = [:]
            personMappingSkipByMode[true] = []
            applyMode(photoMode: true)
            setClustersPlaceholder("Fotoğraftaki yüzler taranıyor...")
            analyzeTargetClicked()
        }
    }

    @objc private func pickSourcesClicked() {
        let panel = NSOpenPanel()
        panel.title = "Kaynak Yüz Fotoğraflarını Seçin (Çoklu Açı Önerilir)"
        panel.allowedContentTypes = [.png, .jpeg, .heic, .webP]
        panel.allowsMultipleSelection = true
        if panel.runModal() == .OK, !panel.urls.isEmpty {
            sourceImageURLs = panel.urls
            sourceCountLabel.stringValue = "\(sourceImageURLs.count) referans fotoğraf birleştirilecek"
            rebuildSourceThumbnails()
        }
    }

    @objc private func analyzeTargetClicked() {
        if isPhotoMode {
            analyzeSelectedPhoto()
        } else {
            analyzeVideoClicked()
        }
    }

    private func analyzeSelectedPhoto() {
        guard let photoURL = selectedTargetPhotoURL else {
            showAlert("Önce Fotoğraf Seçin", "Kişileri tespit etmek için bir hedef fotoğraf seçmelisiniz.")
            return
        }
        let detector = selectedID(detectorPopup, from: detectorIDs)
        jobStatsLabel.stringValue = "Fotoğraftaki yüzler tespit ediliyor..."
        Task {
            do {
                let analysis = try await client.analyzeImage(imagePath: photoURL.path, detectorBackend: detector)
                await MainActor.run {
                    guard self.selectedTargetPhotoURL == photoURL else { return }
                    self.photoAnalysis = analysis
                    if self.isPhotoMode {
                        self.videoInfoLabel.stringValue = "\(photoURL.lastPathComponent) (\(analysis.width)×\(analysis.height) px)"
                        self.frameInfoLabel.stringValue = "Fotoğraf: \(analysis.width)×\(analysis.height) px"
                        self.rebuildClusterCards(analysis.clusters)
                    }
                    self.jobStatsLabel.stringValue = "Fotoğrafta \(analysis.clusters.count) kişi yüzü tespit edildi."
                }
            } catch {
                await MainActor.run {
                    self.jobStatsLabel.stringValue = "Fotoğraf analiz hatası: \(error.localizedDescription)"
                }
            }
        }
    }

    @objc private func analyzeVideoClicked() {
        guard let videoURL = selectedVideoURL else {
            showAlert("Önce Video Seçin", "Kişi kümelerini çıkarmak için bir .mp4/.mov dosyası seçmelisiniz.")
            return
        }
        let detector = selectedID(detectorPopup, from: detectorIDs)
        jobStatsLabel.stringValue = "Video analiz ediliyor ve yüzler kümeleniyor..."
        Task {
            do {
                let analysis = try await client.analyzeVideo(videoPath: videoURL.path, detectorBackend: detector)
                await MainActor.run {
                    guard self.selectedVideoURL == videoURL else { return }
                    self.videoAnalysis = analysis
                    self.currentVideoFPS = analysis.fps
                    if !self.isPhotoMode {
                        self.videoInfoLabel.stringValue = "\(videoURL.lastPathComponent) (\(analysis.width)×\(analysis.height), \(analysis.fps) fps)"
                        self.frameSlider.minValue = 0
                        self.frameSlider.maxValue = Double(max(1, analysis.total_frames - 1))
                        self.frameSlider.doubleValue = Double(self.currentFrameIndex)
                        self.frameInfoLabel.stringValue = "Kare: \(self.currentFrameIndex) / \(analysis.total_frames) • \(analysis.duration_sec) sn"
                        self.rebuildClusterCards(analysis.clusters)
                        if self.comparisonView.beforeImage == nil {
                            self.loadVideoFramePreview(atFrame: self.currentFrameIndex, immediate: true)
                        }
                    }
                    self.jobStatsLabel.stringValue = "\(analysis.clusters.count) benzersiz kişi profili tespit edildi."
                }
            } catch {
                await MainActor.run {
                    self.jobStatsLabel.stringValue = "Analiz hatası: \(error.localizedDescription)"
                }
            }
        }
    }

    private func rebuildClusterCards(_ clusters: [VideoClusterItem]) {
        clustersStack.arrangedSubviews.forEach { view in
            clustersStack.removeArrangedSubview(view)
            view.removeFromSuperview()
        }

        if clusters.isEmpty {
            setClustersPlaceholder(isPhotoMode ? "Bu fotoğrafta yüz tespit edilemedi." : "Bu videoda yüz tespit edilemedi.")
            return
        }

        let skipSet = personMappingSkipByMode[isPhotoMode] ?? []
        let sourcesMap = personMappingSourcesByMode[isPhotoMode] ?? [:]

        for cl in clusters {
            let card = NSView()
            card.wantsLayer = true
            card.layer?.cornerRadius = 8
            card.layer?.backgroundColor = NSColor.white.withAlphaComponent(0.06).cgColor

            let thumbView = NSImageView()
            if let data = Data(base64Encoded: cl.thumbnail_b64) {
                thumbView.image = NSImage(data: data)
            }
            thumbView.imageScaling = .scaleProportionallyUpOrDown
            thumbView.wantsLayer = true
            thumbView.layer?.cornerRadius = 6
            thumbView.layer?.masksToBounds = true
            thumbView.translatesAutoresizingMaskIntoConstraints = false
            NSLayoutConstraint.activate([
                thumbView.widthAnchor.constraint(equalToConstant: 44),
                thumbView.heightAnchor.constraint(equalToConstant: 44)
            ])

            let subtitle = isPhotoMode ? "\(cl.label)" : "\(cl.label) (\(cl.appearance_count) örnek)"
            let title = NSTextField(labelWithString: subtitle)
            title.font = .systemFont(ofSize: 12, weight: .semibold)
            title.textColor = .white

            let assignedCount = sourcesMap[cl.cluster_id]?.count ?? 0
            let btnTitle = assignedCount > 0 ? "\(assignedCount) Yüz Atandı ✓" : "Yüz Ata..."
            let assignBtn = NSButton(title: btnTitle, target: self, action: #selector(assignFaceForClusterClicked(_:)))
            assignBtn.identifier = NSUserInterfaceItemIdentifier(cl.cluster_id)
            assignBtn.bezelStyle = .rounded

            let skipToggle = NSSwitch()
            skipToggle.state = skipSet.contains(cl.cluster_id) ? .off : .on
            skipToggle.identifier = NSUserInterfaceItemIdentifier(cl.cluster_id)
            skipToggle.target = self
            skipToggle.action = #selector(toggleClusterActive(_:))
            skipToggle.toolTip = "Bu kişinin yüzünü değiştir"

            let controlsRow = NSStackView(views: [assignBtn, skipToggle])
            controlsRow.orientation = .horizontal
            controlsRow.spacing = 6

            let col = NSStackView(views: [title, controlsRow])
            col.orientation = .vertical
            col.alignment = .leading
            col.spacing = 4

            let row = NSStackView(views: [thumbView, col])
            row.orientation = .horizontal
            row.alignment = .centerY
            row.spacing = 8
            row.edgeInsets = NSEdgeInsets(top: 6, left: 8, bottom: 6, right: 8)
            row.translatesAutoresizingMaskIntoConstraints = false
            card.addSubview(row)

            NSLayoutConstraint.activate([
                row.leadingAnchor.constraint(equalTo: card.leadingAnchor),
                row.trailingAnchor.constraint(equalTo: card.trailingAnchor),
                row.topAnchor.constraint(equalTo: card.topAnchor),
                row.bottomAnchor.constraint(equalTo: card.bottomAnchor)
            ])
            clustersStack.addArrangedSubview(card)
        }
    }

    @objc private func assignFaceForClusterClicked(_ sender: NSButton) {
        guard let clusterID = sender.identifier?.rawValue else { return }
        let panel = NSOpenPanel()
        panel.title = "Bu Kişi İçin Hedef Kaynak Yüz Seçin"
        panel.allowedContentTypes = [.png, .jpeg, .heic, .webP]
        panel.allowsMultipleSelection = true
        if panel.runModal() == .OK, !panel.urls.isEmpty {
            personMappingSourcesByMode[isPhotoMode, default: [:]][clusterID] = panel.urls
            personMappingSkipByMode[isPhotoMode, default: []].remove(clusterID)
            sender.title = "\(panel.urls.count) Yüz Atandı ✓"
        }
    }

    @objc private func toggleClusterActive(_ sender: NSSwitch) {
        guard let clusterID = sender.identifier?.rawValue else { return }
        if sender.state == .off {
            personMappingSkipByMode[isPhotoMode, default: []].insert(clusterID)
        } else {
            personMappingSkipByMode[isPhotoMode, default: []].remove(clusterID)
        }
    }

    @objc private func frameSliderMoved() {
        guard !isPhotoMode else { return }
        currentFrameIndex = Int(frameSlider.doubleValue.rounded())
        let total = videoAnalysis?.total_frames ?? max(1, Int(frameSlider.maxValue.rounded()) + 1)
        frameInfoLabel.stringValue = "Kare: \(currentFrameIndex) / \(total)"
        comparisonView.afterImage = nil
        loadVideoFramePreview(atFrame: currentFrameIndex, immediate: false)
    }

    @objc private func ageSliderChanged() {
        let val = Int(ageSlider.doubleValue.rounded())
        ageValueLabel.stringValue = val > 0 ? "+\(val) yıl" : "\(val) yıl"
    }

    private func buildCurrentRequest(outputPath: String = "") -> SwapPipelineRequest? {
        let targetURL = isPhotoMode ? selectedTargetPhotoURL : selectedVideoURL
        guard let mediaURL = targetURL else {
            if isPhotoMode {
                showAlert("Hedef Fotoğraf Seçilmedi", "Lütfen önce yüzü değiştirilecek hedef fotoğrafı seçin.")
            } else {
                showAlert("Video Seçilmedi", "Lütfen önce işlenecek videoyu seçin.")
            }
            return nil
        }

        let activeAnalysis = isPhotoMode ? photoAnalysis : videoAnalysis
        let activeSourcesMap = personMappingSourcesByMode[isPhotoMode] ?? [:]
        let activeSkipSet = personMappingSkipByMode[isPhotoMode] ?? []

        let hasAnyMapping = !(activeAnalysis?.clusters.isEmpty ?? true) && !activeSourcesMap.isEmpty
        if sourceImageURLs.isEmpty && !hasAnyMapping {
            showAlert("Kaynak Yüz Eksik", "Lütfen en az bir kaynak yüz fotoğrafı seçin.")
            return nil
        }

        var req = SwapPipelineRequest(video_path: mediaURL.path)
        req.output_path = outputPath
        req.frame_index = isPhotoMode ? 0 : currentFrameIndex
        req.source_image_paths = sourceImageURLs.map(\.path)
        req.swapper_model = selectedID(swapperPopup, from: swapperIDs)
        req.pixel_boost = selectedID(pixelBoostPopup, from: pixelBoostIDs)
        req.detector_backend = selectedID(detectorPopup, from: detectorIDs)
        req.use_landmarker_68 = (landmarker68Switch.state == .on)
        req.restorer_model = selectedID(restorerPopup, from: restorerIDs)
        req.restorer_blend = restorerBlendSlider.doubleValue
        req.codeformer_weight = codeformerWeightSlider.doubleValue
        req.identity_strength = identitySlider.doubleValue

        let selectedXseg = selectedID(xsegModePopup, from: xsegModeIDs)
        req.xseg_mode = selectedXseg
        req.use_xseg = (selectedXseg != "none")
        req.use_bisenet = (bisenetSwitch.state == .on)
        req.bisenet_model = selectedID(bisenetModelPopup, from: bisenetModelIDs)
        req.use_sam2 = (sam2Switch.state == .on)
        req.preserve_glasses = (glassesSwitch.state == .on)
        req.preserve_eyes = (eyesSwitch.state == .on)
        req.preserve_mouth = (mouthSwitch.state == .on)
        req.area_mask_mode = selectedID(areaMaskPopup, from: areaMaskIDs)
        req.mask_padding = Int(paddingSlider.doubleValue.rounded())
        req.mask_feather = featherSlider.doubleValue
        req.use_lab_color = (labColorSwitch.state == .on)
        req.lab_color_strength = labStrengthSlider.doubleValue
        req.use_poisson_blend = (poissonBlendSwitch.state == .on)
        req.sharpen_amount = sharpenSlider.doubleValue
        req.use_temporal_smoothing = isPhotoMode ? false : (temporalSwitch.state == .on)
        req.age_delta = Int(ageSlider.doubleValue.rounded())
        req.expression_restore = expressionSlider.doubleValue
        req.video_encoder = selectedID(encoderPopup, from: encoderIDs)

        if let clusters = activeAnalysis?.clusters, !clusters.isEmpty {
            var dtos: [PersonMappingDTO] = []
            for cl in clusters where !activeSkipSet.contains(cl.cluster_id) {
                let srcs = (activeSourcesMap[cl.cluster_id] ?? sourceImageURLs).map(\.path)
                if !srcs.isEmpty {
                    dtos.append(PersonMappingDTO(centroid: cl.centroid, source_image_paths: srcs, label: cl.label))
                }
            }
            req.person_mappings = dtos
            req.swap_unmapped_largest = false
        }

        return req
    }

    private func applyPreviewImages(beforeB64: String, afterB64: String) {
        if let bData = Data(base64Encoded: beforeB64) {
            comparisonView.beforeImage = NSImage(data: bData)
        }
        if let aData = Data(base64Encoded: afterB64) {
            comparisonView.afterImage = NSImage(data: aData)
        }
    }

    @objc private func previewCurrentFrameClicked() {
        guard let req = buildCurrentRequest() else { return }
        previewBtn.isEnabled = false

        if isPhotoMode {
            jobStatsLabel.stringValue = "Fotoğraf yüz değiştirme önizlemesi hazırlanıyor..."
            Task {
                do {
                    let res = try await client.swapPhoto(request: req)
                    await MainActor.run {
                        self.applyPreviewImages(beforeB64: res.before_png_b64, afterB64: res.after_png_b64)
                        self.frameInfoLabel.stringValue = "Fotoğraf • \(Int(res.elapsed_ms.rounded())) ms"
                        self.jobStatsLabel.stringValue = "Fotoğraf önizlemesi tamamlandı: \(res.swapped_faces) yüz değiştirildi (\(res.elapsed_ms) ms)."
                        self.previewBtn.isEnabled = true
                    }
                } catch {
                    await MainActor.run {
                        self.jobStatsLabel.stringValue = "Fotoğraf önizleme hatası: \(error.localizedDescription)"
                        self.previewBtn.isEnabled = true
                    }
                }
            }
            return
        }

        jobStatsLabel.stringValue = "Kare \(req.frame_index) işleniyor..."
        Task {
            do {
                let res = try await client.previewFrame(request: req)
                await MainActor.run {
                    self.applyPreviewImages(beforeB64: res.before_png_b64, afterB64: res.after_png_b64)
                    self.frameInfoLabel.stringValue = "Kare: \(res.frame_index) • \(Int(res.elapsed_ms.rounded())) ms"
                    self.jobStatsLabel.stringValue = "Önizleme tamamlandı: \(res.swapped_faces) yüz değiştirildi (\(res.elapsed_ms) ms)."
                    self.previewBtn.isEnabled = true
                }
            } catch {
                await MainActor.run {
                    self.jobStatsLabel.stringValue = "Önizleme hatası: \(error.localizedDescription)"
                    self.previewBtn.isEnabled = true
                }
            }
        }
    }

    @objc private func startRenderClicked() {
        if isPhotoMode {
            exportSwappedPhoto()
            return
        }

        guard let videoURL = selectedVideoURL else {
            showAlert("Video Seçilmedi", "Lütfen önce hedef videoyu seçin.")
            return
        }

        let savePanel = NSSavePanel()
        savePanel.title = "Çıktı Videosunu Kaydet"
        savePanel.allowedContentTypes = [.mpeg4Movie]
        let base = videoURL.deletingPathExtension().lastPathComponent
        savePanel.nameFieldStringValue = "\(base)_FaceForge.mp4"
        guard savePanel.runModal() == .OK, let outURL = savePanel.url else { return }

        guard let req = buildCurrentRequest(outputPath: outURL.path) else { return }

        renderBtn.isEnabled = false
        cancelBtn.isHidden = false
        progressBar.doubleValue = 0
        jobStatsLabel.stringValue = "Sıfır-disk akış işleme başlatılıyor..."

        Task {
            do {
                let startRes = try await client.startJob(request: req)
                await MainActor.run {
                    self.activeJobID = startRes.job_id
                    self.startJobPolling(jobID: startRes.job_id)
                }
            } catch {
                await MainActor.run {
                    self.jobStatsLabel.stringValue = "Başlatma hatası: \(error.localizedDescription)"
                    self.renderBtn.isEnabled = true
                    self.cancelBtn.isHidden = true
                }
            }
        }
    }

    private func exportSwappedPhoto() {
        guard let photoURL = selectedTargetPhotoURL else {
            showAlert("Hedef Fotoğraf Seçilmedi", "Lütfen önce yüzü değiştirilecek hedef fotoğrafı seçin.")
            return
        }

        let savePanel = NSSavePanel()
        savePanel.title = "Yüzü Değiştirilmiş Fotoğrafı Kaydet"
        savePanel.allowedContentTypes = [.png, .jpeg]
        let base = photoURL.deletingPathExtension().lastPathComponent
        savePanel.nameFieldStringValue = "\(base)_FaceForge.png"
        guard savePanel.runModal() == .OK, let outURL = savePanel.url else { return }

        guard let req = buildCurrentRequest(outputPath: outURL.path) else { return }

        renderBtn.isEnabled = false
        previewBtn.isEnabled = false
        progressBar.doubleValue = 35
        jobStatsLabel.stringValue = "Tam çözünürlüklü fotoğraf işleniyor ve kaydediliyor..."

        Task {
            do {
                let res = try await client.swapPhoto(request: req)
                await MainActor.run {
                    self.applyPreviewImages(beforeB64: res.before_png_b64, afterB64: res.after_png_b64)
                    self.progressBar.doubleValue = 100.0
                    let savedURL = URL(fileURLWithPath: res.output_path ?? outURL.path)
                    self.frameInfoLabel.stringValue = "Fotoğraf • \(Int(res.elapsed_ms.rounded())) ms"
                    self.jobStatsLabel.stringValue = "Fotoğraf kaydedildi: \(res.swapped_faces) yüz (\(res.elapsed_ms) ms) → \(savedURL.lastPathComponent)"
                    self.renderBtn.isEnabled = true
                    self.previewBtn.isEnabled = true
                    NSWorkspace.shared.activateFileViewerSelecting([savedURL])
                }
            } catch {
                await MainActor.run {
                    self.progressBar.doubleValue = 0
                    self.jobStatsLabel.stringValue = "Fotoğraf kaydetme hatası: \(error.localizedDescription)"
                    self.renderBtn.isEnabled = true
                    self.previewBtn.isEnabled = true
                }
            }
        }
    }

    @objc private func cancelRenderClicked() {
        guard let jid = activeJobID else { return }
        Task {
            try? await client.cancelJob(jobID: jid)
        }
    }

    private func startJobPolling(jobID: String) {
        pollTimer?.invalidate()
        pollTimer = Timer.scheduledTimer(withTimeInterval: 0.4, repeats: true) { [weak self] _ in
            guard let self else { return }
            Task {
                guard let status = try? await self.client.fetchJobStatus(jobID: jobID) else { return }
                await MainActor.run {
                    let total = max(1, status.total_frames)
                    let pct = min(100.0, Double(status.processed_frames) / Double(total) * 100.0)
                    self.progressBar.doubleValue = pct
                    self.jobStatsLabel.stringValue = "İşleniyor: \(status.processed_frames)/\(total) kare (%\(Int(pct.rounded()))) • Hız: \(status.fps) FPS"

                    if status.status == "completed" {
                        self.pollTimer?.invalidate()
                        self.renderBtn.isEnabled = true
                        self.cancelBtn.isHidden = true
                        self.progressBar.doubleValue = 100.0
                        self.jobStatsLabel.stringValue = "Tamamlandı: \(status.processed_frames) kare, \(status.elapsed_sec) sn (Ortalama \(status.fps) FPS) → \(URL(fileURLWithPath: status.output_path).lastPathComponent)"
                        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: status.output_path)])
                    } else if status.status == "failed" || status.status == "cancelled" {
                        self.pollTimer?.invalidate()
                        self.renderBtn.isEnabled = true
                        self.cancelBtn.isHidden = true
                        self.jobStatsLabel.stringValue = status.status == "cancelled" ? "Kullanıcı tarafından iptal edildi." : "Hata: \(status.error ?? "Bilinmeyen hata")"
                    }
                }
            }
        }
    }

    @objc private func downloadMuseTalkClicked() {
        downloadOptionalLipSync(modelID: "musetalk")
    }

    @objc private func downloadLatentSyncClicked() {
        downloadOptionalLipSync(modelID: "latentsync")
    }

    private func downloadOptionalLipSync(modelID: String) {
        jobStatsLabel.stringValue = "\(modelID) ağırlıkları indiriliyor (büyük dosya, arka planda devam eder)..."
        Task {
            do {
                try await client.downloadModel(modelID: modelID)
                await MainActor.run {
                    self.jobStatsLabel.stringValue = "\(modelID) indirildi ve kullanıma hazır."
                    self.bootBackend()
                }
            } catch {
                await MainActor.run {
                    self.jobStatsLabel.stringValue = "İndirme hatası (\(modelID)): \(error.localizedDescription)"
                }
            }
        }
    }

    private func showAlert(_ title: String, _ message: String) {
        let alert = NSAlert()
        alert.alertStyle = .informational
        alert.messageText = title
        alert.informativeText = message
        alert.addButton(withTitle: "Tamam")
        alert.beginSheetModal(for: self)
    }
}

private final class FlippedContainerView: NSView {
    override var isFlipped: Bool { true }
}

