// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "FaceForgeStudio",
    defaultLocalization: "tr",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(
            name: "FaceForgeCore",
            targets: ["FaceForgeCore"]
        ),
        .executable(
            name: "FaceForgeStudio",
            targets: ["FaceForgeStudio"]
        )
    ],
    dependencies: [
        .package(path: "../LiveSwapStudio")
    ],
    targets: [
        .target(
            name: "FaceForgeCore",
            dependencies: [
                .product(name: "LiveSwapCore", package: "LiveSwapStudio")
            ],
            path: "Sources/FaceForgeCore",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        ),
        .executableTarget(
            name: "FaceForgeStudio",
            dependencies: ["FaceForgeCore"],
            path: "Sources/FaceForgeStudio",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        ),
        .testTarget(
            name: "FaceForgeStudioTests",
            dependencies: ["FaceForgeCore"],
            path: "Tests/FaceForgeStudioTests",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ]
)

