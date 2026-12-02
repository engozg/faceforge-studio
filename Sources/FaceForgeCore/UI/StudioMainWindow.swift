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
    private let liveWorkspaceView = LiveCameraWorkspaceView(autoBootBackend: false, showLanguagePicker: false)
    private let languageController = CompactLanguagePopupController()
    private var localizationUpdaters: [@MainActor () -> Void] = []
    private var languageObserver: NSObjectProtocol?
    private var backendReadyPort: Int?
    private var lipsyncAvailability: (muse: Bool, latent: Bool)?
    private var lastJobStatusKind: StudioJobStatusKind = .readyDefault

    private enum StudioJobStatusKind {
        case readyDefault
        case decodeFallback
        case analyzingPhoto
        case analyzedPhoto(Int)
        case analyzingVideo
        case analyzedVideo(Int)
        case cancelled
        case other
    }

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
    private let statusLabel = NSTextField(labelWithString: L("studio.status.booting"))
    private lazy var modeSegment = NSSegmentedControl(
        labels: [L("studio.tab.video"), L("studio.tab.photo"), L("studio.tab.live")],
        trackingMode: .selectOne,
        target: self,
        action: #selector(modeSegmentChanged)
    )
    private let previewBtn = NSButton(title: L("studio.btn.preview_video"), target: nil, action: nil)
    private let renderBtn = NSButton(title: L("studio.btn.render_video"), target: nil, action: nil)
    private let cancelBtn = NSButton(title: L("common.cancel"), target: nil, action: nil)

    // Sol panel: Kaynaklar ve Kişiler
    private let sourceCountLabel = NSTextField(labelWithString: L("studio.lbl.source_count_zero"))
    private let sourceThumbsStack = NSStackView()
    private let videoInfoLabel = NSTextField(labelWithString: L("studio.lbl.media_empty"))
    private lazy var analyzeTargetBtn = makeActionButtonKey("studio.btn.analyze_video", symbol: "person.2.viewfinder", action: #selector(analyzeTargetClicked))
    private let clustersStack = NSStackView()

    // Orta panel: Önce / Sonra ve Zaman Çizelgesi
    private let comparisonView = SplitComparisonView(frame: .zero)
    private let frameSlider = NSSlider(value: 0, minValue: 0, maxValue: 100, target: nil, action: nil)
    private let frameInfoLabel = NSTextField(labelWithString: L("studio.frame.empty"))
    private let progressBar = NSProgressIndicator()
    private let jobStatsLabel = NSTextField(labelWithString: L("studio.job.ready_default"))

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
    private let ageValueLabel = NSTextField(labelWithString: Lf("studio.age.years", 0))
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

    private let lipsyncStatusLabel = NSTextField(labelWithString: L("studio.lipsync.checking"))

    private var swapperIDs: [(String, String)] {
        [
            ("hyperswap_1a_256", L("studio.opt.swapper.hyperswap_1a")),
            ("hyperswap_1b_256", L("studio.opt.swapper.hyperswap_1b")),
            ("hyperswap_1c_256", L("studio.opt.swapper.hyperswap_1c")),
            ("alphaface_256", L("studio.opt.swapper.alphaface")),
            ("ghost_1_256", L("studio.opt.swapper.ghost_1")),
            ("simswap_512", L("studio.opt.swapper.simswap_512")),
            ("uniface_256", L("studio.opt.swapper.uniface")),
            ("inswapper_128", L("studio.opt.swapper.inswapper"))
        ]
    }

    private var pixelBoostIDs: [(String, String)] {
        [
            ("512x512", L("studio.opt.boost.512")),
            ("768x768", L("studio.opt.boost.768")),
            ("1024x1024", L("studio.opt.boost.1024")),
            ("1x", L("studio.opt.boost.1x"))
        ]
    }

    private var detectorIDs: [(String, String)] {
        [
            ("buffalo_l", L("studio.opt.detector.buffalo_l")),
            ("yunet", L("studio.opt.detector.yunet"))
        ]
    }

    private var xsegModeIDs: [(String, String)] {
        [
            ("ensemble", L("studio.opt.xseg.ensemble")),
            ("xseg_1", L("studio.opt.xseg.1")),
            ("xseg_2", L("studio.opt.xseg.2")),
            ("xseg_3", L("studio.opt.xseg.3")),
            ("none", L("studio.opt.xseg.none"))
        ]
    }

    private var bisenetModelIDs: [(String, String)] {
        [
            ("bisenet_34", L("studio.opt.bisenet.34")),
            ("bisenet_18", L("studio.opt.bisenet.18"))
        ]
    }

    private var areaMaskIDs: [(String, String)] {
        [
            ("full", L("studio.opt.area.full")),
            ("upper_face", L("studio.opt.area.upper")),
            ("lower_face", L("studio.opt.area.lower")),
            ("mouth_only", L("studio.opt.area.mouth"))
        ]
    }

    private var restorerIDs: [(String, String)] {
        [
            ("codeformer", L("studio.opt.restorer.codeformer")),
            ("gpen_bfr_1024", L("studio.opt.restorer.gpen1024")),
            ("restoreformer_pp", L("studio.opt.restorer.restoreformer")),
            ("gpen_bfr_512", L("studio.opt.restorer.gpen512")),
            ("keep_video", L("studio.opt.restorer.keep")),
            ("gfpgan_1.4", L("studio.opt.restorer.gfpgan")),
            ("none", L("studio.opt.restorer.none"))
        ]
    }

    private var encoderIDs: [(String, String)] {
        [
            ("h264_videotoolbox", L("studio.opt.encoder.h264")),
            ("hevc_videotoolbox", L("studio.opt.encoder.hevc"))
        ]
    }

    public init(autoBootBackend: Bool = true) {
        let initialSize = NSSize(width: 1280, height: 840)
        super.init(
            contentRect: NSRect(origin: .zero, size: initialSize),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        title = L("studio.window.title")
        minSize = NSSize(width: 1120, height: 720)
        appearance = NSAppearance(named: .darkAqua)
        titlebarAppearsTransparent = true
        backgroundColor = NSColor(srgbRed: 0.07, green: 0.08, blue: 0.11, alpha: 1.0)
        isReleasedWhenClosed = false

        buildUI(initialSize: initialSize)
        applyLocalization()

        languageObserver = NotificationCenter.default.addObserver(
            forName: .appLanguageDidChange,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.applyLocalization()
            }
        }

        setContentSize(initialSize)
        center()
        if autoBootBackend {
            bootBackend()
        }
    }

    deinit {
        if let languageObserver {
            NotificationCenter.default.removeObserver(languageObserver)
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

        let row = NSStackView(views: [titleLbl, statusDot, statusLabel, spacer, modeSegment, previewBtn, cancelBtn, renderBtn, languageController.popup])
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

        let pickVideoBtn = makeActionButtonKey("studio.btn.pick_video", symbol: "film", action: #selector(pickVideoClicked))
        let pickPhotoBtn = makeActionButtonKey("studio.btn.pick_photo", symbol: "photo", action: #selector(pickTargetPhotoClicked))
        let pickSourcesBtn = makeActionButtonKey("studio.btn.pick_sources", symbol: "person.crop.circle.badge.plus", action: #selector(pickSourcesClicked))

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

        let personsHeader = NSTextField(labelWithString: L("studio.sec.persons"))
        personsHeader.font = .systemFont(ofSize: 12.5, weight: .semibold)
        personsHeader.textColor = .white
        localizationUpdaters.append { personsHeader.stringValue = L("studio.sec.persons") }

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

        setClustersPlaceholder(L("studio.clusters.empty_default"))

        let headerStack = NSStackView(views: [
            makeSectionHeaderKey("studio.sec.media", symbol: "photo.stack"),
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

        let downloadMuseBtn = makeActionButtonKey("studio.btn.dl_musetalk", symbol: "arrow.down.circle", action: #selector(downloadMuseTalkClicked))
        let downloadLatentBtn = makeActionButtonKey("studio.btn.dl_latentsync", symbol: "arrow.down.circle", action: #selector(downloadLatentSyncClicked))

        let scroll = NSScrollView()
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        scroll.hasVerticalScroller = true

        let doc = FlippedContainerView()
        doc.translatesAutoresizingMaskIntoConstraints = false

        let form = NSStackView(views: [
            makeSectionHeaderKey("studio.sec.swap", symbol: "wand.and.stars"),
            labeledRowKey("studio.lbl.swapper", swapperPopup),
            labeledRowKey("studio.lbl.pixel_boost", pixelBoostPopup),
            labeledRowKey("studio.lbl.identity", identitySlider),
            labeledRowKey("studio.lbl.detector", detectorPopup),
            switchRowKey("studio.sw.landmarker68", landmarker68Switch),
            makeSeparator(),
            makeSectionHeaderKey("studio.sec.mask", symbol: "face.dashed"),
            labeledRowKey("studio.lbl.xseg", xsegModePopup),
            labeledRowKey("studio.lbl.bisenet_parser", bisenetModelPopup),
            switchRowKey("studio.sw.bisenet", bisenetSwitch),
            switchRowKey("studio.sw.glasses", glassesSwitch),
            switchRowKey("studio.sw.eyes", eyesSwitch),
            switchRowKey("studio.sw.mouth", mouthSwitch),
            labeledRowKey("studio.lbl.area_mask", areaMaskPopup),
            switchRowKey("studio.sw.sam2", sam2Switch),
            labeledRowKey("studio.lbl.padding", paddingSlider),
            labeledRowKey("studio.lbl.feather", featherSlider),
            switchRowKey("studio.sw.lab", labColorSwitch),
            labeledRowKey("studio.lbl.lab_strength", labStrengthSlider),
            switchRowKey("studio.sw.poisson", poissonBlendSwitch),
            labeledRowKey("studio.lbl.sharpen", sharpenSlider),
            switchRowKey("studio.sw.temporal", temporalSwitch),
            makeSeparator(),
            makeSectionHeaderKey("studio.sec.restorer", symbol: "sparkles"),
            labeledRowKey("studio.lbl.restorer", restorerPopup),
            labeledRowKey("studio.lbl.cf_weight", codeformerWeightSlider),
            labeledRowKey("studio.lbl.restorer_blend", restorerBlendSlider),
            makeSeparator(),
            makeSectionHeaderKey("studio.sec.creative", symbol: "slider.horizontal.3"),
            labeledRowKey("studio.lbl.age", NSStackView(views: [ageSlider, ageValueLabel])),
            labeledRowKey("studio.lbl.expression", expressionSlider),
            makeSeparator(),
            makeSectionHeaderKey("studio.sec.lipsync", symbol: "waveform"),
            lipsyncStatusLabel,
            downloadMuseBtn,
            downloadLatentBtn,
            labeledRowKey("studio.lbl.encoder", encoderPopup)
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

    private func makeSectionHeaderKey(_ key: String, symbol: String) -> NSView {
        let icon = NSImageView(image: NSImage(systemSymbolName: symbol, accessibilityDescription: nil) ?? NSImage())
        icon.contentTintColor = .controlAccentColor
        let lbl = NSTextField(labelWithString: L(key))
        lbl.font = .systemFont(ofSize: 12.5, weight: .bold)
        lbl.textColor = .white
        localizationUpdaters.append { lbl.stringValue = L(key) }
        let row = NSStackView(views: [icon, lbl, NSView()])
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 6
        return row
    }

    private func makeActionButtonKey(_ key: String, symbol: String, action: Selector) -> NSButton {
        let btn = NSButton(title: " \(L(key))", target: self, action: action)
        btn.image = NSImage(systemSymbolName: symbol, accessibilityDescription: nil)
        btn.imagePosition = .imageLeading
        btn.bezelStyle = .rounded
        localizationUpdaters.append { btn.title = " \(L(key))" }
        return btn
    }

    private func makeSeparator() -> NSBox {
        let box = NSBox()
        box.boxType = .separator
        return box
    }

    private func switchRowKey(_ key: String, _ toggle: NSSwitch) -> NSView {
        let lbl = NSTextField(labelWithString: L(key))
        lbl.font = .systemFont(ofSize: 12)
        lbl.textColor = .labelColor
        lbl.lineBreakMode = .byTruncatingTail
        lbl.setContentHuggingPriority(.defaultHigh, for: .horizontal)
        localizationUpdaters.append { lbl.stringValue = L(key) }
        let spacer = NSView()
        spacer.setContentHuggingPriority(.init(1), for: .horizontal)
        spacer.setContentCompressionResistancePriority(.init(1), for: .horizontal)
        let row = NSStackView(views: [lbl, spacer, toggle])
        row.orientation = .horizontal
        row.alignment = .centerY
        return row
    }

    private func labeledRowKey(_ key: String, _ control: NSView) -> NSView {
        let lbl = NSTextField(labelWithString: L(key))
        lbl.font = .systemFont(ofSize: 12)
        lbl.textColor = .labelColor
        lbl.lineBreakMode = .byTruncatingTail
        lbl.setContentHuggingPriority(.defaultHigh, for: .horizontal)
        lbl.setContentCompressionResistancePriority(.required, for: .horizontal)
        localizationUpdaters.append { lbl.stringValue = L(key) }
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

    private func populatePopup(_ popup: NSPopUpButton, items: [(String, String)], preserveSelection: Bool = false) {
        let savedIdx = preserveSelection ? max(0, popup.indexOfSelectedItem) : 0
        popup.removeAllItems()
        for (_, label) in items {
            popup.addItem(withTitle: label)
        }
        if popup.numberOfItems > 0 {
            popup.selectItem(at: min(savedIdx, popup.numberOfItems - 1))
        }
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
            let hint = NSTextField(labelWithString: L("studio.lbl.thumbs_empty"))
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
                    self.frameInfoLabel.stringValue = Lf("studio.frame.video_dur", clampedIdx, totalFrames, durationSec)
                } else {
                    self.frameInfoLabel.stringValue = Lf("studio.frame.video_pos", clampedIdx, totalFrames, targetSec)
                }
                self.comparisonView.beforeImage = img
            } catch {
                if !Task.isCancelled {
                    self?.lastJobStatusKind = .decodeFallback
                    self?.jobStatsLabel.stringValue = L("studio.job.decode_fallback")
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
                    self.backendReadyPort = self.client.port
                    self.statusLabel.stringValue = Lf("studio.status.ready", self.client.port)
                    let museReady = modelsResp.models.first(where: { $0.id == "musetalk" })?.available ?? false
                    let latentReady = modelsResp.models.first(where: { $0.id == "latentsync" })?.available ?? false
                    self.lipsyncAvailability = (museReady, latentReady)
                    self.updateLipsyncStatusLabel()
                    self.liveWorkspaceView.syncWithAlreadyRunningBackend()
                }
            } catch {
                await MainActor.run {
                    self.statusDot.layer?.backgroundColor = NSColor.systemRed.cgColor
                    self.statusLabel.stringValue = Lf("studio.status.error", error.localizedDescription)
                }
            }
        }
    }

    private func updateLipsyncStatusLabel() {
        if let avail = lipsyncAvailability {
            let museTxt = avail.muse ? L("studio.lipsync.ready") : L("studio.lipsync.downloadable")
            let latentTxt = avail.latent ? L("studio.lipsync.ready") : L("studio.lipsync.downloadable")
            lipsyncStatusLabel.stringValue = Lf("studio.lipsync.status", museTxt, latentTxt)
        } else {
            lipsyncStatusLabel.stringValue = L("studio.lipsync.checking")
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
            previewBtn.title = L("studio.btn.preview_photo")
            renderBtn.title = L("studio.btn.render_photo")
            analyzeTargetBtn.title = " \(L("studio.btn.analyze_photo"))"
            frameSlider.isEnabled = false

            if let photoURL = selectedTargetPhotoURL {
                let img = loadNSImage(from: photoURL)
                comparisonView.beforeImage = img
                comparisonView.afterImage = nil
                if let analysis = photoAnalysis {
                    videoInfoLabel.stringValue = "\(photoURL.lastPathComponent) (\(analysis.width)×\(analysis.height) px)"
                    frameInfoLabel.stringValue = Lf("studio.frame.photo_dims", analysis.width, analysis.height)
                    rebuildClusterCards(analysis.clusters)
                } else {
                    videoInfoLabel.stringValue = photoURL.lastPathComponent
                    updatePhotoResolutionLabel(from: img)
                    setClustersPlaceholder(L("studio.clusters.empty_photo_hint"))
                }
            } else {
                videoInfoLabel.stringValue = L("studio.lbl.photo_empty")
                frameInfoLabel.stringValue = L("studio.frame.photo_before_after")
                comparisonView.beforeImage = nil
                comparisonView.afterImage = nil
                setClustersPlaceholder(L("studio.clusters.empty_photo_wait"))
            }
        } else {
            previewBtn.title = L("studio.btn.preview_video")
            renderBtn.title = L("studio.btn.render_video")
            analyzeTargetBtn.title = " \(L("studio.btn.analyze_video"))"
            frameSlider.isEnabled = true

            if let videoURL = selectedVideoURL {
                comparisonView.afterImage = nil
                if let analysis = videoAnalysis {
                    videoInfoLabel.stringValue = "\(videoURL.lastPathComponent) (\(analysis.width)×\(analysis.height), \(analysis.fps) fps)"
                    frameSlider.minValue = 0
                    frameSlider.maxValue = Double(max(1, analysis.total_frames - 1))
                    frameSlider.doubleValue = Double(currentFrameIndex)
                    frameInfoLabel.stringValue = Lf("studio.frame.video_dur", currentFrameIndex, analysis.total_frames, analysis.duration_sec)
                    rebuildClusterCards(analysis.clusters)
                } else {
                    videoInfoLabel.stringValue = videoURL.lastPathComponent
                    setClustersPlaceholder(L("studio.clusters.scanning_video"))
                }
                loadVideoFramePreview(atFrame: currentFrameIndex, immediate: true)
            } else {
                videoInfoLabel.stringValue = L("studio.lbl.video_empty")
                frameInfoLabel.stringValue = L("studio.frame.empty")
                comparisonView.beforeImage = nil
                comparisonView.afterImage = nil
                setClustersPlaceholder(L("studio.clusters.empty_video_wait"))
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
            frameInfoLabel.stringValue = L("studio.frame.photo_mode")
            return
        }
        if let rep = image.representations.first, rep.pixelsWide > 0, rep.pixelsHigh > 0 {
            frameInfoLabel.stringValue = Lf("studio.frame.photo_dims", rep.pixelsWide, rep.pixelsHigh)
        } else {
            frameInfoLabel.stringValue = Lf("studio.frame.photo_dims", Int(image.size.width), Int(image.size.height))
        }
    }

    @objc private func pickVideoClicked() {
        let panel = NSOpenPanel()
        panel.title = L("studio.panel.pick_video")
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
        panel.title = L("studio.panel.pick_photo")
        panel.allowedContentTypes = [.png, .jpeg, .heic, .webP, .tiff, .bmp]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            selectedTargetPhotoURL = url
            photoAnalysis = nil
            personMappingSourcesByMode[true] = [:]
            personMappingSkipByMode[true] = []
            applyMode(photoMode: true)
            setClustersPlaceholder(L("studio.clusters.scanning_photo"))
            analyzeTargetClicked()
        }
    }

    @objc private func pickSourcesClicked() {
        let panel = NSOpenPanel()
        panel.title = L("studio.panel.pick_sources")
        panel.allowedContentTypes = [.png, .jpeg, .heic, .webP]
        panel.allowsMultipleSelection = true
        if panel.runModal() == .OK, !panel.urls.isEmpty {
            sourceImageURLs = panel.urls
            sourceCountLabel.stringValue = Lf("studio.lbl.source_count_n", sourceImageURLs.count)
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
            showAlert(L("studio.alert.no_photo_scan.title"), L("studio.alert.no_photo_scan.msg"))
            return
        }
        let detector = selectedID(detectorPopup, from: detectorIDs)
        lastJobStatusKind = .analyzingPhoto
        jobStatsLabel.stringValue = L("studio.job.analyzing_photo")
        Task {
            do {
                let analysis = try await client.analyzeImage(imagePath: photoURL.path, detectorBackend: detector)
                await MainActor.run {
                    guard self.selectedTargetPhotoURL == photoURL else { return }
                    self.photoAnalysis = analysis
                    if self.isPhotoMode {
                        self.videoInfoLabel.stringValue = "\(photoURL.lastPathComponent) (\(analysis.width)×\(analysis.height) px)"
                        self.frameInfoLabel.stringValue = Lf("studio.frame.photo_dims", analysis.width, analysis.height)
                        self.rebuildClusterCards(analysis.clusters)
                    }
                    self.lastJobStatusKind = .analyzedPhoto(analysis.clusters.count)
                    self.jobStatsLabel.stringValue = Lf("studio.job.analyzed_photo", analysis.clusters.count)
                }
            } catch {
                await MainActor.run {
                    self.lastJobStatusKind = .other
                    self.jobStatsLabel.stringValue = Lf("studio.job.analyze_photo_err", error.localizedDescription)
                }
            }
        }
    }

    @objc private func analyzeVideoClicked() {
        guard let videoURL = selectedVideoURL else {
            showAlert(L("studio.alert.no_video_scan.title"), L("studio.alert.no_video_scan.msg"))
            return
        }
        let detector = selectedID(detectorPopup, from: detectorIDs)
        lastJobStatusKind = .analyzingVideo
        jobStatsLabel.stringValue = L("studio.job.analyzing_video")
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
                        self.frameInfoLabel.stringValue = Lf("studio.frame.video_dur", self.currentFrameIndex, analysis.total_frames, analysis.duration_sec)
                        self.rebuildClusterCards(analysis.clusters)
                        if self.comparisonView.beforeImage == nil {
                            self.loadVideoFramePreview(atFrame: self.currentFrameIndex, immediate: true)
                        }
                    }
                    self.lastJobStatusKind = .analyzedVideo(analysis.clusters.count)
                    self.jobStatsLabel.stringValue = Lf("studio.job.analyzed_video", analysis.clusters.count)
                }
            } catch {
                await MainActor.run {
                    self.lastJobStatusKind = .other
                    self.jobStatsLabel.stringValue = Lf("studio.job.analyze_video_err", error.localizedDescription)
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
            setClustersPlaceholder(isPhotoMode ? L("studio.clusters.none_photo") : L("studio.clusters.none_video"))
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

            let subtitle = isPhotoMode ? "\(cl.label)" : Lf("studio.clusters.samples", cl.label, cl.appearance_count)
            let title = NSTextField(labelWithString: subtitle)
            title.font = .systemFont(ofSize: 12, weight: .semibold)
            title.textColor = .white

            let assignedCount = sourcesMap[cl.cluster_id]?.count ?? 0
            let btnTitle = assignedCount > 0 ? Lf("studio.clusters.assigned", assignedCount) : L("studio.clusters.assign_btn")
            let assignBtn = NSButton(title: btnTitle, target: self, action: #selector(assignFaceForClusterClicked(_:)))
            assignBtn.identifier = NSUserInterfaceItemIdentifier(cl.cluster_id)
            assignBtn.bezelStyle = .rounded

            let skipToggle = NSSwitch()
            skipToggle.state = skipSet.contains(cl.cluster_id) ? .off : .on
            skipToggle.identifier = NSUserInterfaceItemIdentifier(cl.cluster_id)
            skipToggle.target = self
            skipToggle.action = #selector(toggleClusterActive(_:))
            skipToggle.toolTip = L("studio.clusters.swap_tooltip")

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
        panel.title = L("studio.panel.assign_face")
        panel.allowedContentTypes = [.png, .jpeg, .heic, .webP]
        panel.allowsMultipleSelection = true
        if panel.runModal() == .OK, !panel.urls.isEmpty {
            personMappingSourcesByMode[isPhotoMode, default: [:]][clusterID] = panel.urls
            personMappingSkipByMode[isPhotoMode, default: []].remove(clusterID)
            sender.title = Lf("studio.clusters.assigned", panel.urls.count)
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
        frameInfoLabel.stringValue = Lf("studio.frame.video_simple", currentFrameIndex, total)
        comparisonView.afterImage = nil
        loadVideoFramePreview(atFrame: currentFrameIndex, immediate: false)
    }

    @objc private func ageSliderChanged() {
        let val = Int(ageSlider.doubleValue.rounded())
        ageValueLabel.stringValue = val > 0 ? Lf("studio.age.plus_years", val) : Lf("studio.age.years", val)
    }

    private func buildCurrentRequest(outputPath: String = "") -> SwapPipelineRequest? {
        let targetURL = isPhotoMode ? selectedTargetPhotoURL : selectedVideoURL
        guard let mediaURL = targetURL else {
            if isPhotoMode {
                showAlert(L("studio.alert.no_photo.title"), L("studio.alert.no_photo.msg"))
            } else {
                showAlert(L("studio.alert.no_video.title"), L("studio.alert.no_video.msg"))
            }
            return nil
        }

        let activeAnalysis = isPhotoMode ? photoAnalysis : videoAnalysis
        let activeSourcesMap = personMappingSourcesByMode[isPhotoMode] ?? [:]
        let activeSkipSet = personMappingSkipByMode[isPhotoMode] ?? []

        let hasAnyMapping = !(activeAnalysis?.clusters.isEmpty ?? true) && !activeSourcesMap.isEmpty
        if sourceImageURLs.isEmpty && !hasAnyMapping {
            showAlert(L("studio.alert.no_source.title"), L("studio.alert.no_source.msg"))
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
            lastJobStatusKind = .other
            jobStatsLabel.stringValue = L("studio.job.preview_photo_busy")
            Task {
                do {
                    let res = try await client.swapPhoto(request: req)
                    await MainActor.run {
                        self.applyPreviewImages(beforeB64: res.before_png_b64, afterB64: res.after_png_b64)
                        self.frameInfoLabel.stringValue = Lf("studio.frame.photo_ms", Int(res.elapsed_ms.rounded()))
                        self.jobStatsLabel.stringValue = Lf("studio.job.preview_photo_done", res.swapped_faces, res.elapsed_ms)
                        self.previewBtn.isEnabled = true
                    }
                } catch {
                    await MainActor.run {
                        self.jobStatsLabel.stringValue = Lf("studio.job.preview_photo_err", error.localizedDescription)
                        self.previewBtn.isEnabled = true
                    }
                }
            }
            return
        }

        lastJobStatusKind = .other
        jobStatsLabel.stringValue = Lf("studio.job.preview_frame_busy", req.frame_index)
        Task {
            do {
                let res = try await client.previewFrame(request: req)
                await MainActor.run {
                    self.applyPreviewImages(beforeB64: res.before_png_b64, afterB64: res.after_png_b64)
                    self.frameInfoLabel.stringValue = Lf("studio.frame.video_ms", res.frame_index, Int(res.elapsed_ms.rounded()))
                    self.jobStatsLabel.stringValue = Lf("studio.job.preview_frame_done", res.swapped_faces, res.elapsed_ms)
                    self.previewBtn.isEnabled = true
                }
            } catch {
                await MainActor.run {
                    self.jobStatsLabel.stringValue = Lf("studio.job.preview_frame_err", error.localizedDescription)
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
            showAlert(L("studio.alert.no_video.title"), L("studio.alert.no_video.msg"))
            return
        }

        let savePanel = NSSavePanel()
        savePanel.title = L("studio.panel.save_video")
        savePanel.allowedContentTypes = [.mpeg4Movie]
        let base = videoURL.deletingPathExtension().lastPathComponent
        savePanel.nameFieldStringValue = "\(base)_FaceForge.mp4"
        guard savePanel.runModal() == .OK, let outURL = savePanel.url else { return }

        guard let req = buildCurrentRequest(outputPath: outURL.path) else { return }

        renderBtn.isEnabled = false
        cancelBtn.isHidden = false
        progressBar.doubleValue = 0
        lastJobStatusKind = .other
        jobStatsLabel.stringValue = L("studio.job.render_starting")

        Task {
            do {
                let startRes = try await client.startJob(request: req)
                await MainActor.run {
                    self.activeJobID = startRes.job_id
                    self.startJobPolling(jobID: startRes.job_id)
                }
            } catch {
                await MainActor.run {
                    self.jobStatsLabel.stringValue = Lf("studio.job.render_start_err", error.localizedDescription)
                    self.renderBtn.isEnabled = true
                    self.cancelBtn.isHidden = true
                }
            }
        }
    }

    private func exportSwappedPhoto() {
        guard let photoURL = selectedTargetPhotoURL else {
            showAlert(L("studio.alert.no_photo.title"), L("studio.alert.no_photo.msg"))
            return
        }

        let savePanel = NSSavePanel()
        savePanel.title = L("studio.panel.save_photo")
        savePanel.allowedContentTypes = [.png, .jpeg]
        let base = photoURL.deletingPathExtension().lastPathComponent
        savePanel.nameFieldStringValue = "\(base)_FaceForge.png"
        guard savePanel.runModal() == .OK, let outURL = savePanel.url else { return }

        guard let req = buildCurrentRequest(outputPath: outURL.path) else { return }

        renderBtn.isEnabled = false
        previewBtn.isEnabled = false
        progressBar.doubleValue = 35
        lastJobStatusKind = .other
        jobStatsLabel.stringValue = L("studio.job.photo_export_busy")

        Task {
            do {
                let res = try await client.swapPhoto(request: req)
                await MainActor.run {
                    self.applyPreviewImages(beforeB64: res.before_png_b64, afterB64: res.after_png_b64)
                    self.progressBar.doubleValue = 100.0
                    let savedURL = URL(fileURLWithPath: res.output_path ?? outURL.path)
                    self.frameInfoLabel.stringValue = Lf("studio.frame.photo_ms", Int(res.elapsed_ms.rounded()))
                    self.jobStatsLabel.stringValue = Lf("studio.job.photo_export_done", res.swapped_faces, res.elapsed_ms, savedURL.lastPathComponent)
                    self.renderBtn.isEnabled = true
                    self.previewBtn.isEnabled = true
                    NSWorkspace.shared.activateFileViewerSelecting([savedURL])
                }
            } catch {
                await MainActor.run {
                    self.progressBar.doubleValue = 0
                    self.jobStatsLabel.stringValue = Lf("studio.job.photo_export_err", error.localizedDescription)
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
                    self.lastJobStatusKind = .other
                    self.jobStatsLabel.stringValue = Lf("studio.job.progress", status.processed_frames, total, Int(pct.rounded()), status.fps)

                    if status.status == "completed" {
                        self.pollTimer?.invalidate()
                        self.renderBtn.isEnabled = true
                        self.cancelBtn.isHidden = true
                        self.progressBar.doubleValue = 100.0
                        self.jobStatsLabel.stringValue = Lf("studio.job.completed", status.processed_frames, status.elapsed_sec, status.fps, URL(fileURLWithPath: status.output_path).lastPathComponent)
                        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: status.output_path)])
                    } else if status.status == "failed" || status.status == "cancelled" {
                        self.pollTimer?.invalidate()
                        self.renderBtn.isEnabled = true
                        self.cancelBtn.isHidden = true
                        if status.status == "cancelled" {
                            self.lastJobStatusKind = .cancelled
                            self.jobStatsLabel.stringValue = L("studio.job.cancelled")
                        } else {
                            self.jobStatsLabel.stringValue = Lf("studio.job.failed", status.error ?? L("common.unknown_error"))
                        }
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
        lastJobStatusKind = .other
        jobStatsLabel.stringValue = Lf("studio.job.downloading", modelID)
        Task {
            do {
                try await client.downloadModel(modelID: modelID)
                await MainActor.run {
                    self.jobStatsLabel.stringValue = Lf("studio.job.downloaded", modelID)
                    self.bootBackend()
                }
            } catch {
                await MainActor.run {
                    self.jobStatsLabel.stringValue = Lf("studio.job.download_err", modelID, error.localizedDescription)
                }
            }
        }
    }

    private func showAlert(_ title: String, _ message: String) {
        let alert = NSAlert()
        alert.alertStyle = .informational
        alert.messageText = title
        alert.informativeText = message
        alert.addButton(withTitle: L("common.ok"))
        alert.beginSheetModal(for: self)
    }

    public func applyLocalization() {
        title = L("studio.window.title")
        languageController.syncFromCurrentLanguage()

        modeSegment.setLabel(L("studio.tab.video"), forSegment: 0)
        modeSegment.setLabel(L("studio.tab.photo"), forSegment: 1)
        modeSegment.setLabel(L("studio.tab.live"), forSegment: 2)

        cancelBtn.title = L("common.cancel")
        previewBtn.title = isPhotoMode ? L("studio.btn.preview_photo") : L("studio.btn.preview_video")
        renderBtn.title = isPhotoMode ? L("studio.btn.render_photo") : L("studio.btn.render_video")
        analyzeTargetBtn.title = " \(L(isPhotoMode ? "studio.btn.analyze_photo" : "studio.btn.analyze_video"))"

        if let port = backendReadyPort {
            statusLabel.stringValue = Lf("studio.status.ready", port)
        } else {
            statusLabel.stringValue = L("studio.status.booting")
        }

        for updater in localizationUpdaters {
            updater()
        }

        populatePopup(swapperPopup, items: swapperIDs, preserveSelection: true)
        populatePopup(pixelBoostPopup, items: pixelBoostIDs, preserveSelection: true)
        populatePopup(detectorPopup, items: detectorIDs, preserveSelection: true)
        populatePopup(xsegModePopup, items: xsegModeIDs, preserveSelection: true)
        populatePopup(bisenetModelPopup, items: bisenetModelIDs, preserveSelection: true)
        populatePopup(areaMaskPopup, items: areaMaskIDs, preserveSelection: true)
        populatePopup(restorerPopup, items: restorerIDs, preserveSelection: true)
        populatePopup(encoderPopup, items: encoderIDs, preserveSelection: true)

        sourceCountLabel.stringValue = sourceImageURLs.isEmpty
            ? L("studio.lbl.source_count_zero")
            : Lf("studio.lbl.source_count_n", sourceImageURLs.count)
        if sourceImageURLs.isEmpty {
            rebuildSourceThumbnails()
        }

        ageSliderChanged()
        updateLipsyncStatusLabel()

        if isPhotoMode {
            if selectedTargetPhotoURL == nil {
                videoInfoLabel.stringValue = L("studio.lbl.photo_empty")
                frameInfoLabel.stringValue = L("studio.frame.photo_before_after")
                setClustersPlaceholder(L("studio.clusters.empty_photo_wait"))
            } else if let analysis = photoAnalysis {
                rebuildClusterCards(analysis.clusters)
                frameInfoLabel.stringValue = Lf("studio.frame.photo_dims", analysis.width, analysis.height)
            } else {
                setClustersPlaceholder(L("studio.clusters.empty_photo_hint"))
            }
        } else {
            if selectedVideoURL == nil {
                videoInfoLabel.stringValue = L("studio.lbl.video_empty")
                frameInfoLabel.stringValue = L("studio.frame.empty")
                setClustersPlaceholder(L("studio.clusters.empty_video_wait"))
            } else if let analysis = videoAnalysis {
                rebuildClusterCards(analysis.clusters)
                frameInfoLabel.stringValue = Lf("studio.frame.video_dur", currentFrameIndex, analysis.total_frames, analysis.duration_sec)
            } else {
                setClustersPlaceholder(L("studio.clusters.scanning_video"))
            }
        }

        switch lastJobStatusKind {
        case .readyDefault:
            jobStatsLabel.stringValue = L("studio.job.ready_default")
        case .decodeFallback:
            jobStatsLabel.stringValue = L("studio.job.decode_fallback")
        case .analyzingPhoto:
            jobStatsLabel.stringValue = L("studio.job.analyzing_photo")
        case .analyzedPhoto(let count):
            jobStatsLabel.stringValue = Lf("studio.job.analyzed_photo", count)
        case .analyzingVideo:
            jobStatsLabel.stringValue = L("studio.job.analyzing_video")
        case .analyzedVideo(let count):
            jobStatsLabel.stringValue = Lf("studio.job.analyzed_video", count)
        case .cancelled:
            jobStatsLabel.stringValue = L("studio.job.cancelled")
        case .other:
            break
        }

        comparisonView.needsDisplay = true
    }
}

private final class FlippedContainerView: NSView {
    override var isFlipped: Bool { true }
}

