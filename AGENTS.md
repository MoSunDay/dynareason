# DynaReason Repository Engineering Guidelines

## Scope & Architecture
- **Root (`src/dynareason_v2/`, `docs/v2/`, `tests/`, `scripts/`)**: Active **DynaReason v2** development — Frozen CN/EN + Logic + Terminal Agentic + Multimodal reasoning backbone paired with **Hybrid Ontology-MoE** external dynamic weights (`.dkw`/`.dkwp` v2) and **ORLM** `nginx reload`-style zero-downtime hot-reload.
- **Historical Baseline (`legacy/v1/`)**: Immutable archival snapshot of DynaReason v1 (29/29 completed, extracted from `MoSunDay/llm-research-lab@901dc2e`). Do not break or overwrite `legacy/v1/` evidence or tests.

## Hard Engineering Rules
1. **Zero-Gradient Knowledge Updates (`optimizer_steps == 0`)**:
   - Every Ontology compilation, incremental `.dkwp` patch, hot-reload, and rollback must keep Tier-0 base model weights byte-frozen (`core_sha256` immutable).
2. **Pure Functional Style (Zero `class`)**:
   - All Python modules under `src/dynareason_v2/`, `tests/`, and `scripts/` MUST use pure functions, immutable data structures (`NamedTuple` / `TypedDict` / `tuple` / `Mapping`), and explicit state passing — **0 `class` declarations**.
   - Companion Zig modules in `orlm` follow pure data structs + top-level free functions.
3. **File Line Budgets**:
   - Every new file MUST stay `<= 400` lines.
   - Any iterated existing file MUST stay `<= 800` lines; split cleanly by domain responsibility before approaching limits.
4. **Security & Data Safety**:
   - Never hardcode API keys, tokens, secrets, passwords, or fixed server URLs/IPs; inject via CLI flags or environment variables (`OPENCODER_SERVER_URL`, etc.).
   - Never mutate OpenCoder or Ontology databases directly; always use read-only CLI/HTTP APIs.
5. **Anti-Memorization & Zero-Drift Gates**:
   - Every compiler training run MUST enforce Paired Counterfactual Ontology-Swap loss, Abstain Zero-Drift KL regularization, and FM-1 hypersphere router-key collision audit (`max_cos < 0.75`).
