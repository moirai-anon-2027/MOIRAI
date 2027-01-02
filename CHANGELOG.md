# Changelog

## 3.0.0 — Moirai Ground-Up Narrative Engine & Studio Overhaul

- Released **Moirai**, a training-free, epistemic-constrained autonomous long-form novel engine, multi-backbone benchmark suite, and bilingual editorial studio.
- **Mnemosyne Ledger (`moirai/mnemosyne.py`)**: Added append-only `WorldEvent` replay, bipartite character-by-secret epistemic belief matrix $K_t(a, f)$ (`unknown`, `suspected`, `witnessed`, `misbelieved`), dramatic irony detector, logistic Chekhov foreshadowing urgency $U(h, c)$, and SHA-256 Merkle chapter chaining.
- **Lachesis Planner (`moirai/lachesis.py`)**: Added counterfactual multi-branch plot sandbox scored on pacing alignment $T^*(c)$, foreshadowing debt relief, dramatic irony gain, and deterministic canon precheck, paired with a POV-safe submodular context compiler.
- **Clotho Weaver (`moirai/clotho.py`)**: Added beat choreography, strict third-person-limited bilingual (`en`/`zh`) prose synthesis, surgical revision mode, and sentence-burstiness / anti-cliché analysis.
- **Atropos Gate (`moirai/atropos.py`)**: Added hybrid deterministic + semantic continuity, perspective-leak, deceased-actor, world-rule, and stock-phrase verification prior to atomic Saga chapter commits.
- **Editorial Studio, CLI & MCP (`frontend/`, `moirai/cli.py`, `moirai/mcp_server.py`)**: Shipped archival light/dark bilingual React Studio, unified `moirai` CLI, zero-dependency JSON-RPC 2.0 Stdio MCP server, two pre-compiled bilingual 4-chapter showcase novels, and empirical narrative consistency benchmarks.
