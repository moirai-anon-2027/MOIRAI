# MOIRAI: Multi-Agent Obligation-Guided Irony-Aware Rollout with Asymmetric Invariant Tracking for Long-Form Story Generation

**Anonymous Double-Blind Reproducibility Artifact, Engine, Benchmarks & Editorial Narrative Studio**

[Technical Report](MOIRAI_Technical_Report.pdf) · [10-Second Verification](#10-second-offline-artifact-verification) · [Architecture](#core-architecture-the-four-stage-narrative-runtime) · [Benchmarks](#empirical-benchmarks--reproducibility-ledger) · [Editorial Studio](#editorial-web-studio--pre-compiled-showcases) · [CLI & MCP](#unified-cli--zero-dependency-mcp-server) · [Repository Layout](#repository-layout)

---

Named after the **Moirai** of Greek mythology — **Clotho** (who spins the thread), **Lachesis** (who measures the allotment), and **Atropos** (who severs what violates fate), anchored by **Mnemosyne** (titaness of memory) — **MOIRAI** treats autonomous long-form fiction not as a rolling text-completion prompt, but as a **training-free, epistemically partitioned, cryptographically auditable narrative compiler**.

While single-pass novel scripts and flat global-state pipelines can draft plausible isolated scenes, multi-chapter generation routinely collapses along three structural fault lines: **omniscient perspective leakage** (first-person or third-person-limited POV characters acting on secrets they never witnessed), **frozen-outline obligation drift** (forgotten inventory transfers, spatial teleports, and unpaid Chekhov foreshadowing hooks), and **unmasked retrieval redundancy** (repetitive top-$k$ historical chunks that exhaust the context budget while re-importing secret-bearing spans). MOIRAI resolves all three through **append-only event sourcing (AESA)**, **obligation-guided counterfactual multi-branch plot rollouts (OCRP)**, **epistemic-safe submodular context compilation (ESCC)**, and a **dual-channel surgical continuity verification gate (DIVG)**.

<div align="center">
  <img src="docs/moirai-framework.png" alt="MOIRAI System Architecture" width="100%" />
</div>

---

## Companion Technical Report

- **Canonical Anonymous Repository**: `https://github.com/moirai-anon-2027/MOIRAI`
- **Standalone Anonymous Technical Report**: [`MOIRAI_Technical_Report.pdf`](MOIRAI_Technical_Report.pdf) — Complete formalization of $\mathcal{S}_t = (\mathcal{E}_t, \mathcal{K}_t, \mathcal{F}_t, H_t)$ and deterministic event replay $\Psi(\mathcal{E}_t)$, Algorithm 1 pseudocode, full step-by-step proofs of **Proposition 1** (Epistemic Non-Interference, $I(c_t ; g(f) \mid \mathcal{P}_t) = 0$) and **Proposition 2** (Budgeted Monotone Submodular Coverage, $\le 3 + R_{\max}$ bounded-context per-chapter calls in benchmark mode, and $\mathcal{O}(L)$ Linear Prompt Scaling), complete main and extended benchmark tables across both backbones and all contradiction categories, bilingual surgical span-repair transcripts, and reproducibility specifications.
- **Frozen Symbolic & Decoding Configuration**: [`configs/optimal_hyperparameters.yaml`](configs/optimal_hyperparameters.yaml) (`K=3`, `B_max=6400`, `R_max=2`, `tau_sec=0.40`, logistic hazard and scorer weights, and stateless API decoding temperatures).

---

## 10-Second Offline Artifact Verification

Run the zero-key, pure-CPU deterministic verification suite in under 10 seconds (requires Python 3.11+ and `pip install -r requirements.txt`):

```bash
git clone https://github.com/moirai-anon-2027/MOIRAI.git
cd MOIRAI
pip install -r requirements.txt

# Execute all 5 deterministic proofs, cryptographic audits, and unit tests on CPU
python verify_artifact.py
```

`verify_artifact.py` executes five self-contained checks with zero API keys and zero network access:

1. **Cryptographic Merkle & Event-Replay Audit**: Loads both bundled bilingual 4-chapter showcase chronicles (`moirai/showcase/the-glass-meridian.json` in English and `moirai/showcase/tide-astrarium.json` in Mandarin Chinese) into `MnemosyneLedger`, replays typed world and belief transitions across Chapters 0--4, and verifies unbroken SHA-256 Merkle chain integrity (`verify_merkle_chain() == (True, [])`).
2. **Executable Proof Check for Proposition 1 (Epistemic Non-Interference)**: Mutates the ground-truth payload $g(f) \mapsto g'(f)$ of unrevealed secrets $f \in \mathcal{K}_t^-$ (`cam_sabotage` and `gu_swapped_gear`), executes `partition_for_pov`, `compile_submodular_context`, and `ClothoWeaver.build_draft_prompt`, and verifies bit-identical SHA-256 prompt digests.
3. **Executable Proof Check for Proposition 2 (Submodular Coverage & Diversity)**: Runs `LachesisPlanner.compile_submodular_context` across $B_{\max} \in \{2000, 4000, 6400\}$, asserting strict character-budget compliance, zero leaked witness tokens from $\mathcal{K}_t^-$, and strictly lower pairwise Jaccard overlap than unmasked top-$k$ BM25 retrieval.
4. **DIVG Surgical Gate Verification**: Runs `AtroposVerifier.verify_deterministic` on pre-repair Round-0 drafts versus post-repair Round-1 committed chapters, confirming deterministic leak interception (`passed == False` before surgical repair, `passed == True` after surgical repair).
5. **Quantitative Ledger, Syntax, Unit-Test & SHA-256 Integrity Gate**: Cross-checks headline metrics in `benchmarks/results/paper_numbers.json`, `eval/results/narrative_benchmark.json`, and `configs/optimal_hyperparameters.yaml`, runs `py_compile` across all `.py` modules, executes the full `pytest` suite across `tests/`, validates `MOIRAI_Technical_Report.pdf`, and verifies `SHA256SUMS.txt`.

---

## Core Architecture: The Four-Stage Narrative Runtime

### Stage 1: Asymmetric Epistemic State Automaton — AESA (`moirai/mnemosyne.py`, `moirai/ir.py`)

- **Append-Only `WorldEvent` Stream & Time-Travel Projection**: Every committed chapter appends typed `WorldEvent` deltas (`location_move`, `status_change`, `item_transfer`, `relationship_shift`, `revelation`, `world_alteration`, `plot_milestone`). Calling `ledger.project_world_state(up_to_chapter=t)` deterministically replays events $(0 \dots t)$ to materialize exact character locations, statuses, inventories, artifact holders, and world flags at any chapter boundary.
- **SHA-256 Merkle Provenance Chain**: Each chapter seals its canonical prose digest together with its committed world events, epistemic transitions, and hook updates:
  $$H_c = \operatorname{SHA256}\!\Big(H_{c-1} \;\|\; \operatorname{canon\_json}\big(\operatorname{SHA256}(\text{prose}_c),\; \Delta\mathcal{E}_c,\; \Delta\mathcal{K}_c,\; \Delta\mathcal{F}_c\big)\Big)$$
- **Four-State Epistemic Belief Tensor $\mathcal{K}_t(a, f)$**: Tracks every character $a \in \mathcal{A}$ across every story fact $f \in \Phi_t$ over four discrete epistemic states — `witnessed`, `suspected`, `misbelieved` (storing explicit false belief $\mu_t(a, f)$ for dramatic irony), and `unknown`. Before drafting Chapter $t$ in the limited POV of $a_t$, AESA projects facts into a three-part perspective view $\Pi_{\mathrm{pov}}(a_t, t) = (\mathcal{K}_t^+, \mathcal{M}_t, \mathcal{K}_t^-)$:
  - **Authorized Horizon $\mathcal{K}_t^+$**: Witnessed/suspected facts, scheduled in-chapter revelations $R_t$, and public facts ($\sigma(f) = 0$).
  - **Active Misbeliefs $\mathcal{M}_t$**: False beliefs $\mu_{t-1}(a_t, f)$ injected as subjective subtext cues without revealing ground truth $g(f)$.
  - **Hard-Masked Secrets $\mathcal{K}_t^-$**: Unrevealed secrets ($\sigma(f) \ge \tau_{\mathrm{sec}} = 0.40$), physically excised from retrieval spans and enforced as negative guardrails (**Proposition 1**).

### Stage 2: Counterfactual Rollout & Submodular Context Compiler — OCRP + ESCC (`moirai/lachesis.py`)

- **Logistic Chekhov Obligation Hazard**: Models deadline pressure for every open or escalated `ForeshadowHook` $h$ planted at $t_{\mathrm{plant}}$ with payoff window $[t_{\min}, t_{\max}]$:
  $$U(h, t) = \min\!\left(1,\; \frac{\omega_h\,\eta(t)}{1 + \exp\!\big({-\kappa}(z_h(t) - z_0)\big)}\right), \qquad \kappa = 3.20,\; z_0 = 0.72,\; \eta_{\mathrm{due}} = 1.25$$
- **Counterfactual $K$-Branch Sandbox**: Rolls out $K = 3$ isolated candidate branches $\{B_1, B_2, B_3\}$ without mutating canon, runs deterministic `CanonPrecheck` against $\Psi(\mathcal{E}_{t-1})$, and ranks branches via composite scorer $S(B_k)$:
  $$S(B_k) = 0.28\,\Phi_{\mathrm{pace}}(B_k, t) + 0.26\,\Phi_{\mathrm{ob}}(B_k, t) + 0.18\,I_{\mathrm{irony}}(\mathcal{K}_{t-1}, B_k) + 0.28\,Q_{\mathrm{arb}}(B_k) - 0.45\,V_{\mathrm{pre}}(B_k, \mathcal{S}_{t-1})$$
- **Epistemic-Safe Submodular Context Compiler (ESCC)**: Excises $\mathcal{K}_t^-$ spans and sentence-level secret witnesses from bilingual (English + CJK bigram) candidate pools, then selects spans greedily under character budget $B_{\max} = 6400$ via cost-normalized submodular marginal gain (**Proposition 2**, guaranteeing $\mathcal{O}(L)$ total prompt complexity):
  $$\Delta G(s \mid S) = r_0(s) + 0.55\,\operatorname{Rel}_{\mathrm{idf}}(B_t^*, s \mid S) + 0.45\,\operatorname{Cov}_{\mathcal{E}}(B_t^*, s \mid S) - 0.38 \max_{s' \in S} J(s, s'), \qquad u(s \mid S) = \frac{\Delta G(s \mid S)}{\max(80, |s|)^{0.32}}$$

### Stage 3: Clotho Weaver (`moirai/clotho.py`)

- **Choreographed Limited-POV Prose Synthesis**: Translates winning `PlotBranch` scene beats, tactile sensory anchors, and false-belief subtext cues into literary English or Chinese chapters while strictly forbidding omniscient narrator commentary.
- **Cadence Burstiness & Anti-Cliché Profiling**: Deterministically computes sentence-length coefficient of variation ($CV = \sigma_L / \mu_L$), dialogue ratio, and bilingual stock-phrase hits.

### Stage 4: Dual-Channel Invariant Verification Gate — DIVG (`moirai/atropos.py`, `moirai/engine.py`)

- **Hybrid Deterministic + Cross-Model Prosecutor Gate**: Audits every draft across (1) deterministic $\mathcal{K}_t^-$ witness scanning, omniscient narrator intrusion markers, deceased-actor liveness, world-rule invariants, and cliché bounds, plus (2) an adversarial semantic prosecutor channel.
- **Localized Surgical Span Repair ($r \le R_{\max} = 2$)**: Rewrites only flagged paragraph intervals between read-only anchor paragraphs, preserving $100\%$ of surrounding validated prose before atomic `fsync` + `os.replace` Saga commit.

---

## Comparison with Existing Long-Form Story Systems

| Dimension | Rolling-Prompt / Flat RAG | DOC (ACL'23) | StoryWriter (CIKM'25) | DOME (NAACL'25) | NstAgent (2026) | MOIRAI (Ours) |
| --- | --- | --- | --- | --- | --- | --- |
| **Canonical World State** | Overwritten flat summaries | Static hierarchical outline | Event-graph compressed history | Temporal KG triples | Typed 3-tuple global state | Append-only `WorldEvent` log + SHA-256 Merkle chain |
| **Epistemic Secret Control** | Unfiltered global prefix | Shared outline controller | Unpartitioned chapter memory | Global KG conflict query | Shared character cards | 4-state $\mathcal{K}_t(a,f)$ tensor + hard $\mathcal{K}_t^-$ masking |
| **Plot & Obligation Planning** | Single-pass linear prompt | Recursive frozen outline | Pre-committed event plan | Dynamic outline expansion | Unweighted future requirements | $K$-branch counterfactual rollout + logistic hazard $U(h,t)$ |
| **Context Budgeting** | Sliding window / top-$k$ | Outline-conditioned window | Compressed chapter history | KG neighborhood lookup | Unmasked top-$k$ BM25 | POV-safe budgeted submodular packing ($B_{\max}=6400$) |
| **Pre-Commit Continuity Gate** | None | Step adherence controller | Post-plan writer pass | Pre-draft KG check | Post-chapter state update | Dual-channel DIVG + localized surgical span repair |

---

## Empirical Benchmarks & Reproducibility Ledger

All pre-computed quantitative tables, category breakdowns, sensitivity curves, and prompt datasets are bundled for offline verification and figure regeneration:

- **Prompt Benchmark Dataset**: [`benchmarks/data/constory_writingbench_100.jsonl`](benchmarks/data/constory_writingbench_100.jsonl) (100 multi-genre long-form narrative prompts from ConStory-Bench and WritingBench)
- **Complete Quantitative Evidence Ledger**: [`benchmarks/results/paper_numbers.json`](benchmarks/results/paper_numbers.json) and [`eval/results/narrative_benchmark.json`](eval/results/narrative_benchmark.json)

### 1. ConStory-Bench Consistency & Perspective Isolation

Evaluated against 6 published baselines (`Direct`, `DOC`, `RollSum`, `StoryWriter`, `DOME`, `NstAgent`) across **Claude-Sonnet-5** and **GPT-5.6-Sol**, judged by an independent **GPT-6.1-Sol** ConStory-Checker (5 categories, 19 consistency subtypes, grounded contradictions per 10,000 words) and pre-finale $\mathcal{K}_t^-$ perspective-leak auditing:

| Method | GPT-5.6-Sol Sub. CED (lower) | GPT-5.6-Sol Inst. CED (lower) | GPT-5.6-Sol Timeline CED (lower) | Claude-Sonnet-5 EPLR (lower) | Cross-Backbone EPLR (lower) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 3.50 | 5.28 | 3.57 | 20.83% | 10.42% |
| DOC | 6.26 | 6.59 | 1.78 | 41.67% | 20.84% |
| RollSum | 7.03 | 8.44 | 1.51 | 20.83% | 10.42% |
| StoryWriter | 5.83 | 6.58 | 2.42 | 50.00% | 27.09% |
| DOME | 7.15 | 8.53 | 2.23 | 25.00% | 12.50% |
| NstAgent | 6.43 | 7.36 | 2.93 | 8.33% | 6.25% |
| **MOIRAI (Ours)** | **3.46** | **4.07** | **1.29** | **0.00%** | **0.00%** |

### 2. Bilingual ToM-LongStory (English + Mandarin) Epistemic Isolation & Dramatic Irony

Evaluated across **Claude-Sonnet-5** and **GPT-5.6-Sol** over 8 limited-POV mystery/suspense scenarios (4 English + 4 Mandarin Chinese) with planted $\mathcal{K}_t^-$ antagonist secrets and scheduled Chekhov payoff windows (**MOIRAI** closes **100.00%** of scheduled obligations with **0.0491** retrieved-context Jaccard overlap):

| Method | Claude-Sonnet-5 EPLR (lower) | Claude-Sonnet-5 DIR (higher) | GPT-5.6-Sol EPLR (lower) | GPT-5.6-Sol DIR (higher) | Bilingual EN EPLR (lower) | Bilingual All EPLR (lower) | Bilingual DIR (higher) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 12.50% | 75.00% | 4.17% | 87.50% | 8.33% | 8.34% | 81.25% |
| DOC | 29.17% | 62.50% | 8.33% | 75.00% | 16.67% | 18.75% | 68.75% |
| RollSum | 16.67% | 62.50% | 8.33% | 75.00% | 8.33% | 12.50% | 68.75% |
| StoryWriter | 33.33% | 25.00% | 4.17% | 87.50% | 20.83% | 18.75% | 56.25% |
| DOME | 16.67% | 75.00% | 4.17% | 87.50% | 8.33% | 10.42% | 81.25% |
| NstAgent | 12.50% | 62.50% | 4.17% | 87.50% | 8.33% | 8.34% | 75.00% |
| **MOIRAI (Ours)** | **8.33%** | **87.50%** | **0.00%** | **100.00%** | **0.00%** | **4.17%** | **93.75%** |

### 3. Position-Swapped Blind Cross-Family Pairwise Preference & 14-Chapter Scaling

Evaluated blindly under swapped `(A, B)` and `(B, A)` presentation orders (order flips strictly scored as ties) across **GPT-6.1-Sol** and **Claude-Opus-5**:

| Matchup | GPT-6.1-Sol Judge Win / Tie / Loss (Non-Loss) | Claude-Opus-5 Judge Win / Tie / Loss (Non-Loss) |
| --- | ---: | ---: |
| **MOIRAI** vs. NstAgent | **83.30%** / 16.70% / 0.00% (**100.00%**) | **41.70%** / 41.70% / 16.70% (**83.30%**) |
| **MOIRAI** vs. StoryWriter | **75.00%** / 25.00% / 0.00% (**100.00%**) | **16.70%** / 75.00% / 8.30% (**91.70%**) |
| **MOIRAI** vs. RollSum | **91.70%** / 8.30% / 0.00% (**100.00%**) | **41.70%** / 58.30% / 0.00% (**100.00%**) |

At the **14K (14 Ch.)** (`21,009` average generated words) horizon, **MOIRAI** achieves **5.65** Subtype CED, **8.33** Instance CED, and **0.00%** EPLR with linear $\mathcal{O}(L)$ prompt scaling, outperforming `NstAgent` (**11.02**), `StoryWriter` (**13.48**), and `RollSum` (**9.11**).

```bash
# Offline benchmark ledger verification & figure regeneration (no API keys required)
python benchmarks/run_suite.py --offline
python eval/run_narrative_eval.py --offline
python benchmarks/plot_paper_figures.py
```

---

## Editorial Web Studio & Pre-Compiled Showcases

Out of the box, `moirai serve --demo` ships **two complete, multi-chapter bilingual showcase novels** compiled through the MOIRAI pipeline — requiring **zero API keys** to inspect every chapter, epistemic transition, counterfactual branch slate, Merkle hash, and surgical revision diff:

1. ***The Glass Meridian*** (`the-glass-meridian`, English Speculative Orbital Mystery, 4 Chapters): Aboard orbital chronometry station Meridian-IV, apprentice horologist Clara Venn investigates an 11-millisecond phase slip while holding an active `misbelieved` hypothesis about Admiralty Auditor Ivo Draske — including pre-commit Atropos interception and surgical span repair.
2. ***The Tide Astrarium / 《潮汐司天监》*** (`tide-astrarium`, Mandarin Historical Clockwork Suspense, 4 Chapters): On the winter solstice of Yonghui Year 12, astronomical official Shen Yan investigates a three-quarter-hour lag in the imperial water-driven armillary sphere across four chapters of escalating dramatic irony and Chekhov payoff.

<div align="center">
  <img src="docs/studio-surgical-diff.png" alt="Moirai Studio — Atropos Surgical Revision Diff" width="100%" />
</div>

<br />

<div align="center">
  <img src="docs/studio-epistemic-matrix.png" alt="Moirai Studio — Bipartite Epistemic Matrix & Dramatic Irony Time-Travel" width="49%" />
  <img src="docs/studio-lachesis-zh.png" alt="Moirai Studio — Chinese UI & Lachesis Counterfactual Branch Sandbox" width="49%" />
</div>

### Studio & Live Generation Quickstart

Requires **Python 3.11+** and (to rebuild the Editorial Web Studio SPA) **Node.js 22.18+**:

```bash
pip install -e .

# Optional: build the React + Vite Editorial Web Studio frontend
cd frontend
npm ci
npm run build
cd ..

# Launch zero-key Showcase Studio on http://127.0.0.1:8000
moirai serve --demo
```

To run live multi-chapter generation or live benchmark reproduction with OpenAI-compatible or Anthropic endpoints:

```bash
cp .env.example .env
# Set MOIRAI_API_KEY, MOIRAI_BASE_URL, and optional per-role models in .env
moirai serve
```

---

## Unified CLI & Zero-Dependency MCP Server

```bash
# Inspect bundled showcase chronicles without an API key
moirai list --demo
moirai inspect the-glass-meridian --demo
moirai inspect tide-astrarium --demo

# Time-travel world state & epistemic belief matrix at any chapter
moirai state the-glass-meridian --chapter 2 --demo
moirai epistemic tide-astrarium --chapter 3 --demo

# Verify SHA-256 Merkle chain & continuity invariants across all chapters
moirai audit the-glass-meridian --demo
moirai export tide-astrarium --demo -o tide-astrarium.md
```

`moirai/mcp_server.py` also exposes a pure-stdlib JSON-RPC 2.0 Stdio MCP server (`moirai mcp --demo`) providing `moirai_list_novels`, `moirai_world_state`, `moirai_epistemic_matrix`, `moirai_foreshadow_ledger`, `moirai_pack_pov_context`, `moirai_audit_novel`, and `moirai_write_chapter`.

---

## Repository Layout

```text
MOIRAI-Anonymous-Artifact/
├── MOIRAI_Technical_Report.pdf        # Standalone anonymous companion technical report (proofs, tables, transcripts)
├── verify_artifact.py                 # <10s offline CPU executable verification of Propositions 1-2, Merkle & DIVG gates
├── configs/
│   └── optimal_hyperparameters.yaml   # Frozen AESA, OCRP, ESCC, DIVG, and stateless decoding hyperparameters
├── moirai/
│   ├── ir.py                          # Typed Narrative IR (WorldEvent, EpistemicFact, PlotBranch, ChapterRecord)
│   ├── mnemosyne.py                   # AESA event-sourced replay, 4-state belief matrix, Chekhov hazard, Merkle chain
│   ├── lachesis.py                    # OCRP counterfactual rollout scorer & ESCC submodular context compiler
│   ├── clotho.py                      # Limited-POV bilingual literary weaver, surgical span repair, cadence profiler
│   ├── atropos.py                     # DIVG hybrid deterministic + adversarial continuity & leak verification gate
│   ├── engine.py                      # End-to-end autonomous Saga orchestrator & Markdown exporter
│   ├── baselines.py                   # Implementations of Direct, DOC, RollSum, StoryWriter, DOME, NstAgent & ablations
│   ├── providers.py                   # OpenAI & Anthropic async router with retries & scrubbed call traces
│   ├── safe_io.py                     # Secret scrubber, symlink-confined path guard, atomic fsync writer
│   ├── store.py                       # Workspace & pre-compiled showcase ledger persistence
│   ├── server.py                      # FastAPI REST endpoints + Studio SPA host
│   ├── mcp_server.py                  # Zero-dependency JSON-RPC 2.0 Stdio MCP server
│   ├── cli.py                         # Unified `moirai` terminal interface
│   └── showcase/                      # Pre-compiled bilingual 4-chapter showcase novels (EN + ZH)
├── benchmarks/
│   ├── data/                          # ConStory-Bench & WritingBench 100-prompt evaluation dataset (.jsonl)
│   ├── results/paper_numbers.json     # Complete multi-backbone quantitative evidence ledger
│   ├── datasets.py                    # Seed Story Bible compiler & bilingual ToM-LongStory scenario builder
│   ├── evaluators.py                  # ConStory-Checker 19-subtype CED, ToM/irony & position-swapped pairwise judges
│   ├── run_suite.py                   # Checkpoint-resumable full benchmark runner (--offline / --live)
│   └── plot_paper_figures.py          # Pure-white vector figure generator
├── eval/
│   ├── run_narrative_eval.py          # Bilingual controlled epistemic & continuity stress benchmark
│   └── results/narrative_benchmark.json
├── frontend/                          # Bilingual React + Vite Editorial Narrative Studio (source & unit tests)
├── docs/                              # Architecture diagram, Studio screenshots, and developer guide
├── tests/                             # Unit, API, CLI, MCP, and repository-wide zero-secret/style gate tests
├── requirements.txt                   # Runtime & test Python dependencies
├── pyproject.toml                     # Package build & tool configuration
└── SHA256SUMS.txt                     # Cryptographic SHA-256 manifest of all artifact files
```

---

## License

MIT License — see [LICENSE](LICENSE).
