# Security Guardrail: Never Read `.env` or Secret Files

- **NEVER** read, open, inspect, `cat`, `grep`, or print the contents of `.env`, `.env.*` (except `.env.example`), private keys, or credential files using any file-reading or terminal tool.
- **NEVER** echo, log, or display API keys or secret environment variables (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `VOYAGE_API_KEY`, `QDRANT_API_KEY`, etc.).
- To check whether a variable is configured, only verify its presence/non-emptiness (e.g., `test -n "$GEMINI_API_KEY"`) without printing its value.
- If a secret is missing or needs to be updated, ask the user to edit `.env` directly.

