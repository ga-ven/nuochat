# Security

This project is intended for authorized local desktop automation. Do not use it to send spam, impersonate people, bypass platform controls, or process conversations without permission.

## Reporting

Please report vulnerabilities privately through GitHub Security Advisories after the repository is published. Do not include API keys, conversation screenshots, or personal data in reports.

## Data handling

- OCR runs locally on the captured WeChat window.
- Non-secret settings are stored in `config.json` in the application directory by default.
- Runtime activity diagnostics are stored in `stats.json` in the same directory. The directory may contain chat-derived text and should be protected accordingly.
- API keys are encrypted with Windows DPAPI and written to `secret.bin` in the same directory. They are never written to the JSON configuration, logs, or screenshots. The encrypted blob is bound to the current Windows user and machine, so copying it to another account or computer does not expose usable keys.
- When generating a reply, the selected conversation context and imported training-document text are sent to the API endpoint configured by the user.
- When content understanding is enabled, extracted webpage, official-account article, and supported file text is also sent to that endpoint. The extracted text may be stored in the local `stats.json` model-input diagnostics; original file bytes and image base64 are not stored there.
- Training documents and supported chat files are parsed locally. Do not import credentials or sensitive personal data.
- Automatic sending and content understanding are disabled by default. Review drafts before enabling them.

## External-content boundaries

- Link reading accepts only public HTTP(S) URLs. Localhost, private, LAN, reserved, and credential-bearing URLs are blocked, and every redirect target is validated again. Direct connections use only the validated numeric IP addresses to prevent DNS rebinding. Link fetching is skipped when proxy mode is enabled because the destination cannot be reliably pinned through a proxy.
- Responses are limited by an absolute timeout covering DNS resolution, redirects, and body consumption, as well as media type, byte size, and extracted-character count. PDF parsing is capped at 200 pages and cumulative extracted characters; CSV fields are bounded by the document byte limit, and parser/depth failures become controlled read errors. Unsupported documents and executables are not opened or executed.
- Official-account articles and file cards are handled through conservative OCR detection and background UI actions. After opening either view, the original conversation title must be verified again; otherwise reply generation and sending are skipped for that scan.
- External text is passed to the model as bounded, explicitly untrusted reference material. Prompt instructions are not a security sandbox and cannot guarantee that model output is safe; keep automatic sending disabled until the workflow has been reviewed.
- Normal file lookup is restricted to the configured receive directory when one is set, or to standard receive/download directories otherwise. During an explicitly enabled auto-download attempt, the resolver may also search standard WeChat receive/download directories for a file created after the attachment click and copy a uniquely matched, size-stable supported file into the configured receive directory. It rejects path traversal, sources that leave the searched roots, truncated scans, ambiguous matches, and files that change during copying. Displayed sizes may vary by rounding tolerance; existing same-name files are not overwritten, unsupported or oversized files are not copied or opened, and a configured receive directory should not contain unrelated sensitive files with names matching incoming attachments.
