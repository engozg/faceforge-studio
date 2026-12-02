import AppKit
import Foundation
import LiveSwapCore

@MainActor
public final class AppDelegate: NSObject, NSApplicationDelegate {
    private var mainWindow: StudioMainWindow?
    private var languageObserver: NSObjectProtocol?

    public func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.appearance = NSAppearance(named: .darkAqua)
        NSApp.mainMenu = buildMainMenu()

        languageObserver = NotificationCenter.default.addObserver(
            forName: .appLanguageDidChange,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                guard let self else { return }
                NSApp.mainMenu = self.buildMainMenu()
            }
        }

        let win = StudioMainWindow()
        self.mainWindow = win

        if win.frame.width < 1080 || win.frame.height < 720 {
            win.setContentSize(NSSize(width: 1280, height: 840))
        }
        win.center()
        win.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    public func applicationWillTerminate(_ notification: Notification) {
        if let languageObserver {
            NotificationCenter.default.removeObserver(languageObserver)
            self.languageObserver = nil
        }
        mainWindow?.stopLiveSessionIfActive()
        EngineClient.shared.stopOwnedBackend()
    }

    public func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    private func buildMainMenu() -> NSMenu {
        let mainMenu = NSMenu()
        let currentLang = LocalizationManager.shared.currentLanguage

        // Uygulama menüsü
        let appMenuItem = NSMenuItem()
        mainMenu.addItem(appMenuItem)
        let appMenu = NSMenu(title: "FaceForge Studio")
        appMenu.addItem(
            withTitle: Lf("menu.about_app", "FaceForge Studio"),
            action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)),
            keyEquivalent: ""
        )
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(
            withTitle: L("menu.hide"),
            action: #selector(NSApplication.hide(_:)),
            keyEquivalent: "h"
        )
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(
            withTitle: L("menu.quit"),
            action: #selector(NSApplication.terminate(_:)),
            keyEquivalent: "q"
        )
        appMenuItem.submenu = appMenu

        // Pencere menüsü
        let windowMenuItem = NSMenuItem()
        mainMenu.addItem(windowMenuItem)
        let windowMenu = NSMenu(title: L("menu.window"))
        windowMenu.addItem(
            withTitle: L("menu.minimize"),
            action: #selector(NSWindow.performMiniaturize(_:)),
            keyEquivalent: "m"
        )
        windowMenu.addItem(
            withTitle: L("menu.close"),
            action: #selector(NSWindow.performClose(_:)),
            keyEquivalent: "w"
        )
        windowMenuItem.submenu = windowMenu
        NSApp.windowsMenu = windowMenu

        // Dil menüsü
        let langMenuItem = NSMenuItem()
        mainMenu.addItem(langMenuItem)
        let langMenu = NSMenu(title: L("menu.language"))
        for lang in AppLanguage.allCases {
            let item = NSMenuItem(
                title: lang.menuTitle,
                action: #selector(selectLanguageMenuItem(_:)),
                keyEquivalent: ""
            )
            item.target = self
            item.representedObject = lang.rawValue
            item.state = (lang == currentLang) ? .on : .off
            langMenu.addItem(item)
        }
        langMenuItem.submenu = langMenu

        return mainMenu
    }

    @objc private func selectLanguageMenuItem(_ sender: NSMenuItem) {
        guard let raw = sender.representedObject as? String,
              let lang = AppLanguage(rawValue: raw) else { return }
        LocalizationManager.shared.setLanguage(lang)
    }
}

