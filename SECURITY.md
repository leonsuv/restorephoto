# Security & Privacy Policy

## Local-Only Architecture & Privacy Guarantees

RestorePhoto Studio is designed as a **100% local, offline-first desktop workstation**:

- **Zero Cloud Uploads & Zero Telemetry:** Your photographs, prompts, scene graphs, and restored outputs never leave your machine. Network requests occur **only** when you explicitly download open-weight models from Hugging Face (`huggingface.co`) via the Model Manager or CLI.
- **Loopback-Only Engine Binding:** The local FastAPI Studio server binds strictly to `127.0.0.1` (`localhost`) on an ephemeral or local port—never `0.0.0.0`.
- **Zero Path-Traversal Media Exposure:** `/api/media/{token}` serves local image previews exclusively through an in-memory SHA-256 opaque token registry (`register_media` / `resolve_media_token`), rejecting arbitrary filesystem paths.
- **Process Isolation:** Heavy C++ inference stages (`sd-cli` and `llama-mtmd-cli`) execute as short-lived child processes without shell interpolation (`subprocess.Popen` argument lists).

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.3.x` | Yes |
| `< 0.3.0` | No |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities (such as localhost SSRF/CSRF, path traversal, or command injection) in public GitHub issues.

Instead, report them privately via **[GitHub Private Vulnerability Reporting](https://github.com/leonsuv/restorephoto/security/advisories/new)**. Include reproduction steps, affected OS (`macOS` / `Windows`), and impact assessment. You can expect an initial response within 72 hours.
