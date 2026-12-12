# Local inference interfaces

Keep the [HTTP server](../src/server.py) on trusted loopback. The UI generation route accepts unauthenticated requests. Use `./hapa-llada-node` for the [CLI](../src/cli.py). Completion tests may download or load model weights. Use existing approved model storage and synthetic prompts. These are verification instructions with live inference and visual checks outstanding.

| Capability | API | CLI | UI | Data source | Auth | Verification | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Check availability | `GET /health` | `health` | Browser loads the operator page separately | Running process | Public | Compare the reported state with the selected node address. Check model readiness separately. | partial |
| Inspect supported models | `GET /capabilities`, `GET /v1/models` | `capabilities` and the model check within `self-test` | No dedicated model inventory confirmed | Configured model path and feature flags | Bearer | Compare the model identifier in both reads. Listing a model does not establish successful loading. | partial |
| Generate text | `POST /v1/completions`, UI `POST /generate` | `complete` uses the completions API | Prompt form uses the UI route | Local model and prompt | Bearer on completions, no auth on UI generation | With an approved model, compare prompt settings and check that both outputs contain text. The two handlers use different response contracts. | partial |
| Capture the interface | `GET /v1/screenshot` | `screenshot` | Browser page is the subject | Rendered page and optional Playwright support | Bearer | Check the screenshot capability first. Use a blank test page and keep the image private. | partial |
