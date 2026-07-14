# Hapa LLaDA Node Interfaces

The local default is `http://127.0.0.1:8085`. Start with
`./hapa-llada-node serve --host 127.0.0.1 --port 8085`; avoid model download
or inference during documentation-only checks.

| Surface | Entry | Auth and boundary |
| --- | --- | --- |
| API | `/health`, `/capabilities`, `/v1/models`, `/v1/completions`, `/v1/screenshot` | `/v1/*` requires the node bearer token. The local UI `POST /generate` is unauthenticated and must remain loopback-only. |
| CLI | `./hapa-llada-node config|health|capabilities|complete|smoke-test|self-test` | JSON/command lifecycle and model operations. |
| UI | `static/` served from `/` | Local operator inference screen. |

Static verification is `python3 -m compileall src scripts` plus
`./hapa-llada-node config`. A live smoke is only valid when model, MLX, RAM,
and local operator intent make it safe.
