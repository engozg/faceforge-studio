<div align="center">

# FaceForge Studio

**Privacy-focused, on-device AI media studio for Apple Silicon**

[Turkish documentation](README.md) · [Releases](https://github.com/engozg/faceforge-studio/releases) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

<img src="docs/assets/hero-banner.png" alt="FaceForge Studio banner" width="100%" />

</div>

FaceForge Studio brings photo, video and live-camera face editing into a native macOS application. Its Swift/AppKit interface connects to a local Python inference backend; supported models use Apple Silicon acceleration where available.

## Features

- Video and photo workflows with preview, masking, restoration and export.
- Local live camera workflow using the shared LiveSwapCore package.
- CoreML inference, GPU/Neural Engine scheduling and VideoToolbox encoding.
- Six interface languages: Turkish, English, German, Spanish, French and Italian.
- Local processing of media and reference images; optional model setup may require network access.
- Use imagery and likenesses only with permission and clearly disclose synthetic or altered media where appropriate.

## Architecture

<img src="docs/assets/pipeline-architecture.png" alt="FaceForge Studio inference architecture" width="100%" />

The native interface communicates with the loopback Python server. Detection, model inference, masks and restoration feed the local video rendering pipeline. Supported hardware and model combinations can have different performance.

## Installation

The project targets macOS 14 or later on Apple Silicon and Swift 6. See the [Releases page](https://github.com/engozg/faceforge-studio/releases) for available artifacts. Verify release provenance before installing.

To inspect the source, clone both projects side by side:

```sh
git clone https://github.com/engozg/liveswap-studio.git LiveSwapStudio
git clone https://github.com/engozg/faceforge-studio.git FaceForgeStudio
cd FaceForgeStudio
```

The current build scripts and model registry still assume maintainer-specific Python and model locations. A clean-machine build, installation procedure, and pinned dependencies are not yet documented as reproducible. Do not run the setup or packaging scripts without reviewing their download, filesystem and installation behavior. See the [readiness checklist](docs/OPEN_SOURCE_READINESS.md).

## Performance

The Turkish README records measurements on one Apple M5 Max with 64 GB memory, including YuNet detection at 2.8 ms and a measured 15% improvement in one SimSwap scenario after CoreML optimization. These are maintainer-reported results, not independently reproduced benchmarks; configuration matters.

## License and third-party materials

The repository's source license and the redistribution terms of every model, dependency and binary need to be confirmed. Public source visibility does not itself grant permission to reuse or redistribute code or model weights.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Report suspected vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

