# Moirai Developer & Architecture Guide

This document details local development workflows, provider configuration, ledger storage schemas, and verification gates for **Moirai**.

## 1. Local Hot-Reload Setup

Run the FastAPI backend and the Vite Editorial Studio dev server side-by-side:

```bash
# Terminal 1: FastAPI backend (showcase mode or live mode with .env)
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
moirai serve --demo --port 8000

# Terminal 2: React + Vite Studio UI with /api proxy to :8000
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173` during frontend development. For single-port production serving, run `npm --prefix frontend run build` and start `moirai serve --port 8000`.

## 2. Role-Based Provider Configuration

Moirai dispatches prompts across five specialized narrative roles (`architect`, `lachesis`, `clotho`, `atropos`, `arbiter`). By default, all roles inherit `MOIRAI_BASE_URL`, `MOIRAI_API_KEY`, `MOIRAI_MODEL`, and `MOIRAI_API_FORMAT` (`openai` or `anthropic`).

To separate creative prose drafting from structured JSON planning and continuity auditing (recommended to eliminate single-model blindspots), override individual roles in `.env`:

```bash
MOIRAI_BASE_URL=https://api.openai.com/v1
MOIRAI_API_KEY=...
MOIRAI_ARCHITECT_MODEL=gpt-5.6-sol
MOIRAI_LACHESIS_MODEL=gpt-5.6-sol
MOIRAI_CLOTHO_MODEL=claude-sonnet-5
MOIRAI_ATROPOS_MODEL=gpt-5.6-sol
MOIRAI_ARBITER_MODEL=claude-sonnet-5
```

### Security & Transport Rules

- Non-loopback endpoints carrying an API key must use `https://` without embedded URL userinfo (`user:pass@host`), query strings, or fragments.
- `moirai/safe_io.py` scrubs API keys, authorization headers, non-public gateway hostnames, and local workstation paths before persisting any JSON ledger or trace.
- All workspace novel saves execute via temp-file creation, `fsync`, and atomic `os.replace` inside a symlink-checked confined directory (`data/novels/`).

## 3. Ledger Schema & Merkle Provenance

Each novel project is stored as a single self-contained UTF-8 JSON ledger (`NovelProject` in `moirai/ir.py`) containing:

- **Story Bible**: `characters`, `locations`, `artifacts`, `world_rules`, `style`.
- **Epistemic Registry**: `facts` (with `ground_truth`, `secrecy_level`, `forbidden_keywords`) and append-only `epistemic_transitions`.
- **Chekhov Debt Registry**: `hooks` (`planted_chapter`, `[min_payoff_chapter, max_payoff_chapter]`, `salience`, `status`).
- **Event Stream**: append-only `events` (`location_move`, `status_change`, `item_transfer`, `relationship_shift`, `revelation`, `world_alteration`).
- **Chapter Chain**: `chapters`, each linking `prev_merkle_hash -> merkle_hash` computed over canonicalized prose SHA-256 plus committed event, epistemic, and hook deltas.

Verify any ledger from the terminal:

```bash
moirai audit the-glass-meridian --demo
moirai audit tide-astrarium --demo
```

## 4. Verification & CI Gates

Run the complete test, lint, security, and benchmark verification suite before committing:

```bash
python -m pytest -q
python -m ruff check .
python eval/run_narrative_eval.py --offline
npm --prefix frontend test
npm --prefix frontend run build
```
