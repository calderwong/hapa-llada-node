# Hapa LLaDA Node

<!-- HAPA_ECOSYSTEM_CONTEXT_START -->
## Hapa ecosystem context

Unless this repository explicitly declares a narrower, evidence-backed maturity for a particular capability, treat its Hapa-facing work as **First Pass / Prototype Stage**. Interfaces and workflows may change. There is no general promise of stability, compatibility, uptime, production support, or fitness for a particular use. A label such as **Core** describes current ecosystem importance, not production readiness; a declared release, verified state, MVP, scaffold, or archive status applies only to the named surface and supporting evidence.

Use Hapa as an artist kit. Apps and nodes are work surfaces or specialized paints; Cards and Decks are reusable swatches, recipes, constraints, and remembered techniques; agents are paintbrushes that apply and combine them; Hapa protocols keep the canvas attributable, bounded, and reversible. Start from the closest existing app, Card, agent pattern, or protocol as a **jump-off point**, adapt that pre-existing wisdom to the new problem, verify the result, and preserve source ownership, custody, licenses, attribution, and lineage.

Calder welcomes **for-profit and nonprofit teams and organizations** to suggest a clearly attributed ecosystem presence, service integration, public-interest pilot, connector, Card/Deck, agent route, or future decentralized-commerce experiment. This is an open invitation to explore, not a promise of partnership, acceptance, compatibility, decentralization, funding, commerce capability, or commercial outcome. Canonical guidance: `$HAPA_FRONT_DOOR_ROOT/docs/ECOSYSTEM_STAGE_AND_PARTICIPATION.md` ([public copy](https://github.com/calderwong/hapa/blob/main/docs/ECOSYSTEM_STAGE_AND_PARTICIPATION.md)).
<!-- HAPA_ECOSYSTEM_CONTEXT_END -->

[Interface coverage and verification](docs/FEATURE_PARITY.md)

Local-first LLaDA 2.0 inference service for the Hapa node ecosystem.

## Ownership and upstream attribution

| Role | Source | What it owns |
| --- | --- | --- |
| Hapa LLaDA Node | This repository | Hapa service/auth, UI/API/CLI, lifecycle, local sampler/model-loading implementation, and ecosystem routing. |
| LLaDA upstream | [inclusionAI/LLaDA2.0](https://github.com/inclusionAI/LLaDA2.0) and [inclusionAI/LLaDA2.0-mini](https://huggingface.co/inclusionAI/LLaDA2.0-mini) | The LLaDA 2.0 research, architecture, base model/weights, and upstream claims. |
| MLX model conversion | [mlx-community/LLaDA2.0-mini-4bit](https://huggingface.co/mlx-community/LLaDA2.0-mini-4bit) | The default converted model weights and conversion metadata. |
| MLX frameworks | [MLX](https://github.com/ml-explore/mlx) and [MLX LM](https://github.com/ml-explore/mlx-lm) | The Apple Silicon array/runtime and model tooling used by the node. |

**Hapa relationship: Integrated + locally implemented adapter.** Hapa does not claim invention of LLaDA 2.0, its weights, the MLX conversion, or the MLX frameworks. Hapa-owned runtime code must remain described separately from those upstream assets and claims.

## Verified role

Hapa LLaDA Node is a Python/FastAPI node that wraps a local Apple Silicon MLX implementation of LLaDA 2.0 and exposes it through:

- a browser UI served from `static/`
- unauthenticated health and UI generation endpoints
- bearer-token authenticated node/API endpoints
- a local CLI entrypoint: `./hapa-llada-node`

This repository is intended to act as Hapa's sovereign/local inference surface for LLaDA-class diffusion language models. That ecosystem role is verified from repository code and docs, not from a live runtime guarantee in this commit.

## Inferred Hapa role

Within Hapa, this node should be treated as a Local Compute / Inference node: a capability provider that other Hapa tools, Phamiliars, Overwatch processes, or UI surfaces can call when they need local text generation without sending prompts to a hosted model provider.

Related global wiki note:

- `../Hapa_Worldbuilding_Wiki/Nodes/Existing/hapa-llada-node.md`
- Obsidian link: `[[Nodes/Existing/hapa-llada-node|hapa-llada-node]]`

## What it runs

Default model:

- `MODEL_PATH=mlx-community/LLaDA2.0-mini-4bit`

Key implementation files:

- `src/server.py` — FastAPI app, static UI, health, capabilities, completions, screenshot endpoint
- `src/engine.py` — MLX/Hugging Face snapshot loading and LLaDA diffusion generation loop
- `src/llada_mlx.py` — local MLX model architecture implementation
- `src/cli.py` — lifecycle, status, config, health, capabilities, completion, screenshot, and self-test commands
- `src/node_common.py` — runtime and token file helpers
- `src/auth.py` — bearer/query-token auth helper
- `scripts/test_api.py` — simple HTTP API test client

## Installation

Recommended local setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Apple Silicon with MLX support is expected. The model snapshot is downloaded under `models/` on first load if it is not already present.

## Configuration

Create `.env` from `.env.example` if desired:

```bash
MODEL_PATH=mlx-community/LLaDA2.0-mini-4bit
PORT=8085
HAPA_LLADA_NODE_TOKEN=devtoken
```

Environment variables:

- `MODEL_PATH` — Hugging Face repo ID or local model path. Default: `mlx-community/LLaDA2.0-mini-4bit`.
- `PORT` — server port. Default: `8085`.
- `HAPA_LLADA_NODE_HOST` — host for CLI-managed start. Default: `127.0.0.1`.
- `HAPA_LLADA_NODE_TOKEN` — bearer token for authenticated endpoints. If absent, the node generates one and stores it in `.node_token`.
- `HAPA_LLADA_NODE_BASE_URL` — CLI/client override for API calls. Default: `http://127.0.0.1:8085` or the runtime file when present.

Do not commit `.env`, `.node_token`, downloaded models, or runtime artifacts.

## Run commands

Foreground server:

```bash
./hapa-llada-node serve --host 127.0.0.1 --port 8085
```

Legacy startup script:

```bash
./start.sh
```

Background lifecycle CLI:

```bash
./hapa-llada-node start --host 127.0.0.1 --port 8085
./hapa-llada-node status
./hapa-llada-node stop
```

Show local configuration without revealing the token:

```bash
./hapa-llada-node config
```

## Ports and auth

Default local URL:

- `http://127.0.0.1:8085`

Unauthenticated endpoints:

- `GET /` — web UI
- `GET /health` — service status
- `POST /generate` — UI-oriented text generation endpoint

Authenticated endpoints require an `Authorization` bearer header or `?token=<token>` query parameter where supported:

- `GET /capabilities`
- `GET /v1/models`
- `POST /v1/completions`
- `GET /v1/screenshot`

Security notes:

- Default binding is localhost. Bind to `0.0.0.0` only when intentionally exposing the node on a trusted LAN.
- Treat `.node_token` and `HAPA_LLADA_NODE_TOKEN` like passwords.
- The current `/generate` endpoint is unauthenticated because it backs the local UI; do not expose it publicly without adding an access-control layer.

## Data inputs and outputs

Inputs:

- Prompt text from the UI, CLI, or API.
- Model files downloaded from Hugging Face or supplied locally under `models/`.
- Optional runtime/configuration from `.env`, `.node_token`, and environment variables.

Outputs:

- JSON health/capability/completion responses.
- Browser-rendered UI assets from `static/`.
- Optional screenshot bytes from `/v1/screenshot`.
- Runtime metadata in `artifacts/runtime/hapa_llada_node_runtime.json` while managed server mode is active.
- Downloaded model snapshots under `models/`.

## API examples

Health:

```bash
./hapa-llada-node health --base-url http://127.0.0.1:8085
```

Capabilities:

```bash
export HAPA_LLADA_NODE_TOKEN="devtoken"
./hapa-llada-node capabilities --base-url http://127.0.0.1:8085 --token "$HAPA_LLADA_NODE_TOKEN"
```

Completion:

```bash
./hapa-llada-node complete \
  --base-url http://127.0.0.1:8085 \
  --token "$HAPA_LLADA_NODE_TOKEN" \
  --prompt "Explain diffusion language models in one sentence." \
  --max-tokens 64
```

Smoke test against a running node:

```bash
./hapa-llada-node smoke-test --base-url http://127.0.0.1:8085 --token "$HAPA_LLADA_NODE_TOKEN"
```

Self-test can optionally start the node, but it may trigger model loading/download and is therefore heavier than syntax checks:

```bash
./hapa-llada-node self-test --start --port 8085
```

## Verification notes for this sweep

Cheap static verification should pass with:

```bash
python3 -m compileall src scripts
```

A full runtime smoke test was not assumed in documentation unless it is explicitly run in the current working session, because it can require Apple Silicon MLX support, model availability, RAM, and download time.

## License and Bananas attribution

Project-level code and documentation in this repository are licensed under the MIT License by Hapa.ai / Calder Wong. See `LICENSE`.

Contributors may also opt into Bananas work-contribution tracking for attribution. Bananas is an attribution/accounting layer for recognizing who contributed work; it is optional and does not replace the MIT License. Third-party dependency and model licenses remain governed by their own upstream terms and notices.

<!-- HAPA-README-SCREENSHOT-2026-05-22 -->

## Screenshot

![hapa-llada-node UI screenshot](docs/assets/screenshots/readme-hapa-llada-node.png)

Hapa LLaDA Node static operator UI.


<!-- HAPA-README-QUALITY-PASS-2026-05-22 -->

## Hapa ecosystem context

<p>
  <img src="docs/assets/hapa-ecosystem-context/overview.jpg" alt="Hapa ecosystem context visual showing modular nodes, human and AI-agent interfaces, Hapa Cards, avatar-agents, Second Brain, and wiki enrichment loop" width="100%">
</p>

### Shared ecosystem pattern

Hapa is built as a constellation of modular nodes. Each node owns a focused capability, but participates in a shared protocol for provenance, handoff, cards, memory, and operations.

Every node is designed for both human operators and AI agents. The target contract is three surfaces: a UI for direct human review/control, an API for node-to-node and agent calls, and a CLI for scripted runs, audits, and handoffs. Individual repos may be at different maturity levels, but the public contract is that humans and agents can inspect, operate, and verify the node.

Hapa nodes power AI agents and avatar-agents that build new nodes and enhance existing ones. As work moves through the ecosystem, it is mined for utility, wisdom, and repeatable logic, then distilled into Hapa Cards: portable packets of skills, context, memories, and operational patterns.

Humans and AIs use Hapa Cards to discuss, ideate, prototype, and deploy increasingly complex workflows through a playable, card-collecting mechanic. Collaboration history, skills, work artifacts, and canonical decisions are stored in [hapa-second-brain](https://github.com/calderwong/hapa-second-brain), enriched into [Hapa Worldbuilding Wiki](https://github.com/calderwong/hapa-worldbuilding-wiki) entries, and converted back into cards. Avatar-agents can also be combined or specialized into purpose-built identities with their own storage, lore, canon, card decks, skills, and protocols.

### Purpose

Sovereign local LLM/completion node for LLaDA/MLX experiments with authenticated completion and static operator UI.

### Current status

- Status: **active LLM node**.
- Local source root: `${HAPA_NODE_ROOT}`.
- This README is intended to be useful to both human operators and future agents: it should explain what the node is for, what it consumes, what it emits, how it connects to other Hapa nodes, and what should stay out of git.

### Inputs

- Bearer token and prompt text
- Model configuration and sampling parameters

### Outputs

- Completion text, node health/capability responses, and UI telemetry

### Interfaces

- HTTP completion API
- Static web UI
- CLI/start scripts

### Related Hapa nodes

- [Hapa AG / Dev Proto](https://github.com/calderwong/hapa-dev-proto-private) — Primary local-first app; many nodes feed it cards, assets, chat, debug, or projection data.
- [Hapa Worldbuilding Wiki](https://github.com/calderwong/hapa-worldbuilding-wiki) — Canonical Markdown graph for lore, nodes, names, cards, systems, and provenance.
- [Overwatch](https://github.com/calderwong/overwatch) — Operations map: inventory, source index, task inbox, protocols, and runbooks.
- [Hapa Telemetry Node](https://github.com/calderwong/hapa-telemetry-node) — Discovery/monitoring hub for node health, capabilities, launchers, and relationships.
- [Hapa Keys Node](https://github.com/calderwong/hapa-keys-node) — Local key vault used by authenticated nodes and tools.
- [Hapa Lore Node](https://github.com/calderwong/hapa-lore-node) — Chronicle/canon service for daily progress, lore, and searchable wisdom.
- [Hapa Anvil Node](https://github.com/calderwong/hapa-anvil-node) — Card standardization/evaluation/forge node for turning raw card ideas into usable artifacts.
- [Hapa Janus World Node](https://github.com/calderwong/hapa-janus-world-node) — World-state truth kernel and event tape for Janus/desktop simulation work.
- [Hapa MLX Station](https://github.com/calderwong/hapa-mlx-station) — Apple Silicon media-generation station that produces visual/audio assets for cards, wiki, and production runs.
- [Hapa Lance Node](https://github.com/calderwong/hapa-lance-node) — Local indexing/projection layer for cards, wiki chunks, embeddings, and multimodal records.

### Operating contract

- Treat generated media, local databases, model weights, dependency folders, build outputs, app bundles, and secrets as runtime artifacts unless this README explicitly says otherwise.
- Prefer loopback/local operation first; expose network services only with explicit auth and operator intent.
- When this node produces artifacts for another node, record enough provenance for the receiving node or wiki page to recover the source path, command, prompt, or API request.
- Keep `README.md`, `LICENSE`, `NOTICE.md` where applicable, and repo-local screenshots current as the node evolves.

<!-- HAPA_NODE_ATLAS_DEMO:START -->
## See It In Action

<a href="https://calderwong.github.io/hapa-node-atlas/">
  <img src="https://calderwong.github.io/hapa-node-atlas/assets/atalas-hero-loop-poster.jpg" alt="Hapa Node Atlas live demo" width="360">
</a>

[Open the Hapa Node Atlas demo](https://calderwong.github.io/hapa-node-atlas/)
<!-- HAPA_NODE_ATLAS_DEMO:END -->

See the [interface contract](docs/INTERFACES.md) for local setup and behavior.
