#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_NAME="FaceForge Studio"
EXECUTABLE_NAME="FaceForgeStudio"
BUNDLE_ID="com.enginozguz.faceforge.studio"
CERT_NAME="LightshotNextGen Local Signer"
PYTHON_BIN="/Users/enginozguz/ComfyUI-Installs/ComfyUI/ComfyUI/.venv/bin/python"
BUILD_ROOT="$PROJECT_DIR/build"
APP_BUNDLE="$BUILD_ROOT/$APP_NAME.app"
INSTALL_TARGET="/Applications/$APP_NAME.app"

log_info() { echo "ℹ️  [Derleyici] $1"; }
log_ok()   { echo "✅ [Başarılı] $1"; }
log_warn() { echo "⚠️  [Uyarı] $1"; }

cd "$PROJECT_DIR"

log_info "Python arka uç birim ve M5 Max boru hattı testleri çalıştırılıyor..."
"$PYTHON_BIN" -m unittest discover -s "$PROJECT_DIR/tests" -v
log_ok "Tüm Python arka uç testleri geçti."

log_info "Swift birim testleri çalıştırılıyor..."
CLT_TESTING_PLUGIN="/Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing"
if [[ "$(xcode-select -p 2>/dev/null || true)" == "/Library/Developer/CommandLineTools"* ]] && [[ -d "$CLT_TESTING_PLUGIN" ]]; then
    swift test --enable-swift-testing --disable-xctest \
        -Xswiftc -plugin-path \
        -Xswiftc "$CLT_TESTING_PLUGIN"
else
    swift test --enable-swift-testing --disable-xctest
fi
log_ok "Tüm Swift testleri geçti."

log_info "Apple Silicon (arm64) Release derlemesi başlatılıyor..."
swift build -c release
RELEASE_BIN="$PROJECT_DIR/.build/release/$EXECUTABLE_NAME"
if [[ ! -x "$RELEASE_BIN" ]]; then
    echo "❌ [Hata] Release ikili dosyası bulunamadı: $RELEASE_BIN"
    exit 1
fi

log_info "Uygulama paketi ve yerel AI arka ucu paketleniyor..."
rm -rf "$APP_BUNDLE"
mkdir -p "$APP_BUNDLE/Contents/MacOS"
mkdir -p "$APP_BUNDLE/Contents/Resources/Engine"

cp "$RELEASE_BIN" "$APP_BUNDLE/Contents/MacOS/$EXECUTABLE_NAME"
chmod +x "$APP_BUNDLE/Contents/MacOS/$EXECUTABLE_NAME"

# Python arka ucu + statik FFmpeg + KEEP vendor kodu (model ağırlıkları paylaşımlı havuzdan okunur)
rsync -a --exclude '__pycache__' --exclude '*.pyc' "$PROJECT_DIR/backend" "$APP_BUNDLE/Contents/Resources/Engine/"
rsync -a "$PROJECT_DIR/bin" "$APP_BUNDLE/Contents/Resources/Engine/"
if [[ -d "$PROJECT_DIR/vendor" ]]; then
    rsync -a --exclude '.git' --exclude '__pycache__' "$PROJECT_DIR/vendor" "$APP_BUNDLE/Contents/Resources/Engine/"
fi

# Vektörel AppIcon.icns üretimi (iconutil)
ICONSET_DIR="$BUILD_ROOT/AppIcon.iconset"
rm -rf "$ICONSET_DIR"
mkdir -p "$ICONSET_DIR"

ICON_GENERATOR_SWIFT="$BUILD_ROOT/generate_icon.swift"
cat > "$ICON_GENERATOR_SWIFT" <<'EOF'
import AppKit
import CoreGraphics
import Foundation

let iconsetPath = CommandLine.arguments[1]
let sizes: [(name: String, px: Int)] = [
    ("icon_16x16.png", 16), ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32), ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128), ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256), ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512), ("icon_512x512@2x.png", 1024)
]

for item in sizes {
    let dim = CGFloat(item.px)
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: item.px, pixelsHigh: item.px,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0
    )!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)

    let bounds = CGRect(x: 0, y: 0, width: dim, height: dim)
    let card = NSBezierPath(roundedRect: bounds.insetBy(dx: dim * 0.08, dy: dim * 0.08), xRadius: dim * 0.22, yRadius: dim * 0.22)
    NSGradient(colors: [
        NSColor(srgbRed: 0.07, green: 0.11, blue: 0.22, alpha: 1.0),
        NSColor(srgbRed: 0.12, green: 0.42, blue: 0.88, alpha: 1.0),
        NSColor(srgbRed: 0.56, green: 0.20, blue: 0.82, alpha: 1.0)
    ])!.draw(in: card, angle: -45)

    NSColor.white.withAlphaComponent(0.28).setStroke()
    card.lineWidth = max(1.0, dim * 0.02)
    card.stroke()

    // Yüz / katman ikonu (bölünmüş çift halka)
    let outerOval = NSBezierPath(ovalIn: bounds.insetBy(dx: dim * 0.28, dy: dim * 0.24))
    outerOval.lineWidth = max(1.5, dim * 0.05)
    NSColor.white.withAlphaComponent(0.92).setStroke()
    outerOval.stroke()

    let splitLine = NSBezierPath()
    splitLine.lineWidth = max(1.2, dim * 0.04)
    splitLine.move(to: CGPoint(x: bounds.midX, y: dim * 0.20))
    splitLine.line(to: CGPoint(x: bounds.midX, y: dim * 0.80))
    NSColor(srgbRed: 0.35, green: 0.90, blue: 1.0, alpha: 1.0).setStroke()
    splitLine.stroke()

    NSGraphicsContext.restoreGraphicsState()
    if let pngData = rep.representation(using: .png, properties: [:]) {
        try pngData.write(to: URL(fileURLWithPath: iconsetPath).appendingPathComponent(item.name))
    }
}
EOF

swift "$ICON_GENERATOR_SWIFT" "$ICONSET_DIR"
/usr/bin/iconutil -c icns "$ICONSET_DIR" -o "$APP_BUNDLE/Contents/Resources/AppIcon.icns"
rm -rf "$ICONSET_DIR" "$ICON_GENERATOR_SWIFT"

cat > "$APP_BUNDLE/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>tr</string>
    <key>CFBundleExecutable</key>
    <string>$EXECUTABLE_NAME</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>$BUNDLE_ID</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>$APP_NAME</string>
    <key>CFBundleDisplayName</key>
    <string>$APP_NAME</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSCameraUsageDescription</key>
    <string>FaceForge Studio Canlı Kamera sekmesinde gerçek zamanlı yüz değiştirme ve stil filtresi için kameranıza erişir.</string>
    <key>NSMicrophoneUsageDescription</key>
    <string>FaceForge Studio canlı kamera video kayıtlarına ses eklemek için mikrofonunuza erişir.</string>
</dict>
</plist>
PLIST
plutil -lint "$APP_BUNDLE/Contents/Info.plist"
log_ok "Info.plist doğrulandı."

# Kod imzalama
codesign --force --deep --options runtime \
    --entitlements "$PROJECT_DIR/Entitlements.plist" \
    --identifier "$BUNDLE_ID" \
    --sign - "$APP_BUNDLE"
codesign --verify --deep --strict "$APP_BUNDLE"
log_ok "Hardened Runtime ($BUNDLE_ID) imzası doğrulandı."

rm -rf "$INSTALL_TARGET"
ditto "$APP_BUNDLE" "$INSTALL_TARGET"
codesign --verify --deep --strict "$INSTALL_TARGET"
log_ok "Kurulum tamamlandı: $INSTALL_TARGET"

# Sürükle-bırak DMG + ZIP
DMG_STAGE="$BUILD_ROOT/dmg_stage"
DMG_OUT="$BUILD_ROOT/FaceForge-Studio-v1.0.0-macOS-arm64.dmg"
ZIP_OUT="$BUILD_ROOT/FaceForge-Studio-v1.0.0-macOS-arm64.zip"
rm -rf "$DMG_STAGE" "$DMG_OUT" "$ZIP_OUT"
mkdir -p "$DMG_STAGE"
ditto "$APP_BUNDLE" "$DMG_STAGE/$APP_NAME.app"
ln -s /Applications "$DMG_STAGE/Applications"
/usr/bin/hdiutil create -volname "$APP_NAME" -srcfolder "$DMG_STAGE" -ov -format UDZO "$DMG_OUT" >/dev/null
/usr/bin/hdiutil verify "$DMG_OUT" >/dev/null
rm -rf "$DMG_STAGE"
ditto -c -k --sequesterRsrc --keepParent "$APP_BUNDLE" "$ZIP_OUT"
rm -rf "$APP_BUNDLE"
log_ok "DMG ve ZIP hazır: $DMG_OUT"

