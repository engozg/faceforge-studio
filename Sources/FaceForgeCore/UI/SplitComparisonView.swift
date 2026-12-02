import AppKit
import Foundation
import LiveSwapCore

/// Fare ile sürüklenebilen etkileşimli Önce / Sonra bölünmüş kare karşılaştırma görünümü.
public final class SplitComparisonView: NSView {
    public var beforeImage: NSImage? {
        didSet { needsDisplay = true }
    }

    public var afterImage: NSImage? {
        didSet { needsDisplay = true }
    }

    public private(set) var splitRatio: CGFloat = 0.50 {
        didSet {
            let clamped = min(0.98, max(0.02, splitRatio))
            if splitRatio != clamped {
                splitRatio = clamped
            }
            needsDisplay = true
        }
    }

    private var isDraggingDivider = false
    private var languageObserver: NSObjectProtocol?

    public override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.cornerRadius = 10
        layer?.masksToBounds = true
        layer?.backgroundColor = NSColor(calibratedWhite: 0.06, alpha: 1.0).cgColor
        layer?.borderWidth = 1.0
        layer?.borderColor = NSColor.white.withAlphaComponent(0.12).cgColor
        languageObserver = NotificationCenter.default.addObserver(
            forName: .appLanguageDidChange,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.needsDisplay = true
            }
        }
    }

    deinit {
        if let languageObserver {
            NotificationCenter.default.removeObserver(languageObserver)
        }
    }

    public required init?(coder: NSCoder) {
        fatalError("init(coder:) kullanılmaz")
    }

    public override var isFlipped: Bool { true }

    public func setSplitRatio(_ ratio: CGFloat) {
        splitRatio = ratio
    }

    public override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)

        guard let targetImg = afterImage ?? beforeImage else {
            drawEmptyPlaceholder()
            return
        }

        let drawRect = aspectFitRect(imageSize: targetImg.size, container: bounds.insetBy(dx: 8, dy: 8))

        if let before = beforeImage, let after = afterImage {
            let splitX = drawRect.minX + drawRect.width * splitRatio

            // Sol taraf: Önce (Before)
            NSGraphicsContext.saveGraphicsState()
            NSBezierPath(rect: CGRect(x: bounds.minX, y: bounds.minY, width: splitX - bounds.minX, height: bounds.height)).addClip()
            before.draw(in: drawRect, from: .zero, operation: .sourceOver, fraction: 1.0, respectFlipped: true, hints: nil)
            NSGraphicsContext.restoreGraphicsState()

            // Sağ taraf: Sonra (After)
            NSGraphicsContext.saveGraphicsState()
            NSBezierPath(rect: CGRect(x: splitX, y: bounds.minY, width: bounds.maxX - splitX, height: bounds.height)).addClip()
            after.draw(in: drawRect, from: .zero, operation: .sourceOver, fraction: 1.0, respectFlipped: true, hints: nil)
            NSGraphicsContext.restoreGraphicsState()

            NSColor.white.withAlphaComponent(0.92).setStroke()
            let line = NSBezierPath()
            line.lineWidth = 2.0
            line.move(to: CGPoint(x: splitX, y: drawRect.minY))
            line.line(to: CGPoint(x: splitX, y: drawRect.maxY))
            line.stroke()

            let knobRect = CGRect(x: splitX - 13, y: drawRect.midY - 13, width: 26, height: 26)
            NSColor.controlAccentColor.setFill()
            NSBezierPath(ovalIn: knobRect).fill()
            NSColor.white.setStroke()
            let knobRing = NSBezierPath(ovalIn: knobRect)
            knobRing.lineWidth = 2.0
            knobRing.stroke()

            drawCornerTag(L("studio.split.before"), at: CGPoint(x: drawRect.minX + 10, y: drawRect.minY + 10))
            drawCornerTag(L("studio.split.after"), at: CGPoint(x: drawRect.maxX - 74, y: drawRect.minY + 10))
        } else if let before = beforeImage {
            before.draw(in: drawRect, from: .zero, operation: .sourceOver, fraction: 1.0, respectFlipped: true, hints: nil)
            drawCornerTag(L("studio.split.original"), at: CGPoint(x: drawRect.minX + 10, y: drawRect.minY + 10))
        } else if let after = afterImage {
            after.draw(in: drawRect, from: .zero, operation: .sourceOver, fraction: 1.0, respectFlipped: true, hints: nil)
            drawCornerTag(L("studio.split.after"), at: CGPoint(x: drawRect.maxX - 74, y: drawRect.minY + 10))
        }
    }

    private func drawEmptyPlaceholder() {
        let msg = L("studio.split.empty") as NSString
        let para = NSMutableParagraphStyle()
        para.alignment = .center
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: 13, weight: .medium),
            .foregroundColor: NSColor.secondaryLabelColor,
            .paragraphStyle: para
        ]
        let size = msg.size(withAttributes: attrs)
        msg.draw(
            in: CGRect(x: bounds.midX - size.width / 2, y: bounds.midY - size.height / 2, width: size.width + 4, height: size.height + 4),
            withAttributes: attrs
        )
    }

    private func drawCornerTag(_ title: String, at origin: CGPoint) {
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: 10.5, weight: .bold),
            .foregroundColor: NSColor.white
        ]
        let sz = (title as NSString).size(withAttributes: attrs)
        let boxWidth = max(64, ceil(sz.width) + 18)
        let rect = CGRect(origin: origin, size: CGSize(width: boxWidth, height: 22))
        NSColor.black.withAlphaComponent(0.68).setFill()
        NSBezierPath(roundedRect: rect, xRadius: 6, yRadius: 6).fill()
        (title as NSString).draw(at: CGPoint(x: rect.midX - sz.width / 2, y: rect.midY - sz.height / 2), withAttributes: attrs)
    }

    public func aspectFitRect(imageSize: CGSize, container: CGRect) -> CGRect {
        guard imageSize.width > 0, imageSize.height > 0, container.width > 0, container.height > 0 else {
            return container
        }
        let scale = min(container.width / imageSize.width, container.height / imageSize.height)
        let w = imageSize.width * scale
        let h = imageSize.height * scale
        return CGRect(x: container.midX - w / 2, y: container.midY - h / 2, width: w, height: h)
    }

    public override func mouseDown(with event: NSEvent) {
        isDraggingDivider = true
        updateRatio(from: event)
    }

    public override func mouseDragged(with event: NSEvent) {
        if isDraggingDivider {
            updateRatio(from: event)
        }
    }

    public override func mouseUp(with event: NSEvent) {
        isDraggingDivider = false
    }

    private func updateRatio(from event: NSEvent) {
        guard let targetImg = afterImage ?? beforeImage else { return }
        let pt = convert(event.locationInWindow, from: nil)
        let drawRect = aspectFitRect(imageSize: targetImg.size, container: bounds.insetBy(dx: 8, dy: 8))
        guard drawRect.width > 1 else { return }
        splitRatio = (pt.x - drawRect.minX) / drawRect.width
    }
}

