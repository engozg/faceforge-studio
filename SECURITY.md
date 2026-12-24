# Security

FaceForge Studio processes potentially sensitive images, videos, and camera inputs. Responsible disclosure helps protect users.

## Reporting vulnerabilities

If the repository has GitHub private vulnerability reporting enabled, use its Security tab to submit a private report. Otherwise, request a private reporting channel from the maintainer without posting exploit details, credentials or personal media publicly.

Include the affected revision or version, platform, a minimal synthetic reproduction, impact and relevant logs with personal data removed. Do not test on people or systems without permission.

The current release support scope and response-time commitments have not yet been established.

## Areas of interest

- Unintended network exposure of the local media API.
- Access to reference images, project paths, temporary output or camera data.
- Unsafe model or binary downloads, archive extraction, and subprocess arguments.
- Dependency and release artifact integrity.
- Permission checks and disclosure of sensitive data in logs.

Do not upload private images, real biometric samples, secret tokens or unnecessary exploit material to public GitHub issues.
