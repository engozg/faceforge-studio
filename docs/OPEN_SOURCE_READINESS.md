# Open-source readiness checklist

This document describes improvements to validate before claiming that FaceForge Studio is portable, independently reproducible or mature. It is a roadmap, not a certification.

## Initial audit

| Item | Status |
| --- | --- |
| Turkish README, existing architecture and visual assets | Present |
| English project overview | Drafted in this branch |
| Six-language application UI | Documented; independent verification pending |
| Source license | Maintainer decision required |
| Model, vendor and binary redistribution rights | Review needed |
| Portable Python and model configuration | Required: fixed local paths exist in build/setup and model registry |
| LiveSwapCore dependency | Required: sibling checkout; establish compatible revisions |
| Clean-machine setup | Required: document Python version, dependencies, FFmpeg and optional models |
| Model download integrity | Required: review checksum, source and failure behavior |
| Independent CI | Required: split model-free checks from hardware tests |
| Performance reproducibility | Required: record benchmark commands, fixtures, baselines and hardware |
| Release integrity | Verify artifacts and publish checksums with confirmed build provenance |
| Community guidelines | Drafted in this branch |
| Security disclosure | Drafted in this branch |
| Documentation in DE/ES/FR/IT | Pending |
| Product website | Pending |

## Order of work

1. Establish source and third-party licensing.
2. Remove maintainer-only filesystem assumptions while preserving existing local configuration.
3. Pin dependency versions and define a test-only build path that does not install an app or download weights.
4. Run verified tests in a clean environment; then add CI.
5. Verify documented performance with reproducible fixtures and release artifact integrity.
6. Publish the remaining translations, changelog, issue templates and product page.

Only publish evidence that has actually been measured or verified. Public repository visibility and download counts alone do not establish an open-source ecosystem dependency.
