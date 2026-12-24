# Contributing

Thank you for your interest in FaceForge Studio. Focus on reproducible bug reports, documentation, accessibility, tests, maintainability and improvements to the Apple Silicon media pipeline.

## Before opening a contribution

- Search existing issues for duplicates.
- For a substantial change, describe the proposed scope and agree on an approach first.
- Source-code licensing and third-party model redistribution terms must be clarified before accepting code that requires particular redistribution rights.
- Never include API credentials, real biometric samples, private media, machine-specific paths, proprietary weights or copyrighted assets without permission.

## Development layout

FaceForgeStudio and LiveSwapStudio must be sibling directories because SwiftPM resolves LiveSwapCore through a local package dependency. Apple Silicon, macOS 14+ and Swift 6 are the current intended platform.

The current build and setup scripts are maintainer-environment-specific. Review the scripts before running them; do not install or download artifacts merely to validate a documentation change. Improvements that make paths configurable, pin dependencies and isolate tests are welcome.

## Quality checks

For changes to Python and Swift, report which environment you used and provide commands and actual results. The existing suites are Python unittest discovery in tests/ and Swift package tests. Avoid real identifying data in fixtures; use synthetic data or permissioned samples.

## Pull requests

Use a narrowly scoped branch. Explain the problem, change, testing evidence, and any performance or compatibility impact. Document optional model requirements separately from source dependencies. Confirm that dependencies and assets can legally be distributed in the intended way.

For security defects, follow [SECURITY.md](SECURITY.md) rather than opening a public issue.
