# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `1.x` | Yes |

## Security Practices in VectorGate

- **Zero Hardcoded Secrets:** API keys, database credentials, and SSH passphrases are read exclusively from environment variables or identity providers and masked via Pydantic `SecretStr`. Never commit `.env` files or secrets to YAML configuration.
- **Automated Supply-Chain & Container Audits:** Every CI run audits GitHub Actions workflows (`actionlint` and `zizmor`), Python dependencies (`pip-audit`), Docker Compose configuration (`trivy config`), and the live Qdrant container image & runtime posture (`trivy image`, `no-new-privileges:true`, `cap_drop: ALL`).
- **Safe Operational Defaults:** SFTP host-key verification is enabled by default (`trust_unknown_host: false`), in-place production mutations are blocked, and `prune` strictly protects active, rollback, and canary targets.

## Reporting a Vulnerability

If you discover a security vulnerability in VectorGate, **please do not open a public GitHub issue**. Instead, report it privately via [GitHub Security Advisories](https://github.com/EfrainPerez23/vectorgate/security/advisories/new) or contact the repository maintainer directly.

Please include:
- A clear description of the issue and potential impact.
- Steps to reproduce or a minimal proof of concept.
- Any suggested remediation if known.
