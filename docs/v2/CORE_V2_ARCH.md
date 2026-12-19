# DynaReason-Core-v2 Architecture Blueprint (`< 1B` Multimodal + Bilingual + Agentic + Native Ontology-MoE)

> **Status**: Verified in Initiative `06-1` (`src/dynareason_v2/backbone/*`, live ORLM `dump-hidden` parity green).
> **Hard Constraints**: Total parameters `< 1B` (**`772.61M`**), pure-functional PyTorch (`0 class`), 1:1 ORLM Safetensors/CUDA compatibility, `<= 4 GB` ORLM runtime VRAM, frozen Tier-0 core (`optimizer_steps == 0` on knowledge updates).

---

## 1. Design Thesis: Why a `< 1B` Focused Backbone Beats Generic `0.8B` Models

Generic `0.8B` models (e.g., `Qwen3.5-0.8B`) spend **`~254M` parameters (~30% of the entire model)** on a `248,320`-token multilingual vocabulary spanning 100+ languages, plus capacity memorizing static encyclopedia trivia. By eliminating encyclopedia bloat and shrinking the vocabulary **`6.06x`** to a focused **`40,960`** bilingual CN/EN + Shell/Code + Tool-calling BPE tokenizer, **`DynaReason-Core-v2`** reclaims **`~202M`** embedding parameters and reinvests them into:

1. **Deeper & wider reasoning trunk**: `24` hybrid layers at `d_model = 1280`, `intermediate_size = 4608` (vs `1024 / 3584` on `0.8B`).
2. **Native multimodal vision frontend**: `10`-layer ViT (`dim=576`, `heads=9`, `2x2` spatial merger -> `1280`) for terminal screenshots, UI tables, diagrams, and code snapshots (`49.63M` params).
3. **Optional latent reasoning loop**: Parameter-free recurrent execution over layers `16..24` (`T = 1..4` steps) for multi-step logic/debugging without adding static weights.
4. **Native Ontology-MoE Hook slots**: `6` sparse expert attachment points at layers `(12, 15, 18, 20, 22, 23)` (`0.98M` total static hook params) ready for zero-gradient `.dkw/.dkwp v2` hot-reload in ORLM.

---

## 2. Exact Parameter Budget (`772,605,726` Params = `772.61M < 1B`)

| Component | Configuration | Exact Params | Share | Notes |
| --- | --- | ---: | ---: | --- |
| Token Embeddings (tied `lm_head`) | `vocab=40,960`, `d_model=1280`, `tie=True` | `52,428,800` | `6.79%` | `6.06x` smaller vocab than Qwen3.5 (`248,070`) |
| `18x` GatedDeltaNet (`linear_attention`) | `Hk=8, Hv=16, Dk=Dv=128, conv=4, SwiGLU=4608` | `508,329,792` | `65.79%` | `O(1)` recurrent memory state per layer |
| `6x` Full-Attention (`full_attention`) | `Ha=8, Hkv=2, Hd=256, QK-Norm, OutGate, NeoX RoPE 64` | `161,236,992` | `20.87%` | 3:1 hybrid ratio (`layers 3,7,11,15,19,23`) |
| Final RMSNorm | Zero-centered `(1+w)`, `d=1280` | `1,280` | `0.00%` | Tied with `embed_tokens` for `lm_head` |
| **Text Backbone Subtotal** | `24` layers (`18 GDN + 6 Full-Attn`) | **`721,996,864`** | **`93.45%`** | `0.722B` pure reasoning/tool core |
| Vision Frontend (`model.visual.*`) | `depth=10, dim=576, heads=9, ffn=2304, merge=2x2` | `49,625,408` | `6.42%` | Exact ORLM `src/vision/loader.zig` schema |
| Native Ontology-MoE Hook Slots (`6x`) | Layers `(12,15,18,20,22,23)`, `d_router=64` | `983,454` | `0.13%` | `gamma` zero-initialized (`0.000%` baseline drift) |
| **Grand Total (`DynaReason-Core-v2`)** | Full multimodal + Agentic + Ontology-MoE | **`772,605,726`** | **`100.00%`** | **`227.39M` headroom under `1.0B` cap** |

---

## 3. Compact `40,960` Tokenizer & Compression Benchmark

- **Algorithm**: ByteLevel BPE with Qwen2/ORLM-compatible pre-tokenization regex (`QWEN2_SPLIT_PATTERN`: single-digit splitting, CJK/Latin word isolation, newline/space grouping), trained strictly on eval-free repo source/docs + Python 3.13 stdlib + bilingual technical/shell corpus (`src/dynareason_v2/backbone/tokenizer_train.py`).
- **Reserved Control Tokens (`IDs 0..15`)**:
  - Dialogue & termination: `0:<|endoftext|>`, `1:<|im_start|>`, `2:<|im_end|>`
  - Reasoning trace: `3:<think>`, `4:</think>`
  - Terminal Agentic loop: `5:<tool_call>`, `6:</tool_call>`, `7:<tool_result>`, `8:</tool_result>`
  - Multimodal alignment: `9:<vision_start>`, `10:<vision_end>`, `11:<image_pad>`, `12:<video_pad>`
  - Dynamic Ontology citation/abstention: `13:<kb_cite>`, `14:</kb_cite>`, `15:<kb_abstain>`

### Held-Out Compression Efficiency vs Qwen3.5 (`reports/core_v2_tokenizer_bench.json`)

| Domain | Chars | Core-v2 (`40,960`) Tokens | Core-v2 Chars/Tok | Qwen3.5 (`248,070`) Tokens | Qwen3.5 Chars/Tok | Ratio (`v2 / Qwen`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `zh_logic` (Chinese logic/rules) | `159` | `102` | `1.559` | `102` | `1.559` | **`1.000`** |
| `en_tech` (English systems) | `383` | `71` | `5.394` | `68` | `5.632` | `1.044` |
| `shell_tool` (JSON + Bash CLI) | `393` | `123` | `3.195` | `125` | `3.144` | **`0.984`** |
| `code_multi` (Python + Zig) | `449` | `115` | `3.904` | `134` | `3.351` | **`0.858`** |
| **Overall** | **`1,384`** | **`411`** | **`3.367`** | **`429`** | **`3.226`** | **`0.958` (-4.2% tokens)** |

---

## 4. Layer Topology, Latent Loop & Native Ontology-MoE Hooks

```text
Input Tokens (+ <image_pad> replaced by ViT 2x2-merged tokens [N_vis, 1280])
  |
  v
Layers 0..11   : 3x [GDN, GDN, GDN, Full-Attn]  (syntax, bilingual parsing, visual grounding)
Layers 12..15  : [GDN+Hook0, GDN, GDN, Full-Attn+Hook1]
  |
  v  +--- Optional Latent Loop (T = 1..4 iterations, layers 16..23) ---+
Layers 16..23  : [GDN, GDN, GDN+Hook2, Full-Attn,                      |
                  GDN+Hook3, GDN, GDN+Hook4, Full-Attn+Hook5]          |
  |  +-----------------------------------------------------------------+
  v
Final Zero-Centered RMSNorm -> Tied LM Head (40,960 logits)
```

- **Hybrid Ontology-MoE Hook Formula (at layers `12, 15, 18, 20, 22, 23`)**:
  - `route = topk_softmax(cos(W_router @ h, dynamic_keys_snapshot), k=2)` with abstain gate `max_cos < abstain_threshold`.
  - `h_out = x_post + base_ffn + tanh(gamma) * (delta_rule_lora + delta_fact_kv)`.
  - When no `.dkw` bank is mounted (or `max_cos < abstain_threshold`), `onto_delta == 0` identically (`0.000%` baseline drift).

---

## 5. 1:1 ORLM Safetensors & CUDA Operator Contract

Every architectural dimension strictly satisfies ORLM's existing Zig loader and CUDA kernels without modifying ORLM's trunk math:

| Operator / Constraint | ORLM Kernel Requirement | Core-v2 Exact Setting | Verified Key Prefix |
| --- | --- | --- | --- |
| Full-Attn `head_dim` & RoPE | `head_dim == 256`, `rot_dim == 64` NeoX | `head_dim=256`, `partial_rotary_factor=0.25` | `model.language_model.layers.{i}.self_attn.*` |
| GDN Head & Conv Dims | `Dk == Dv == 128`, `conv == 4`, `Hv % Hk == 0` | `Hk=8, Hv=16, Dk=Dv=128, conv=4` | `model.language_model.layers.{i}.linear_attn.*` |
| Dense Alignment | `d_model % 128 == 0`, `ffn % 128 == 0` | `1280` (`10*128`), `4608` (`36*128`) | `model.language_model.layers.{i}.mlp.*` |
| RMSNorm Conventions | `(1+w)` on layernorm/qk/final; `w` on `linear_attn.norm` | Exact match (`blocks.py:12-26`) | `*.weight` (stored F32) |
| GDN Decay & Conv | `-exp(A_log)`, depthwise causal `conv1d` + SiLU | Exact match (`blocks.py:162-199`) | `linear_attn.{A_log,dt_bias,conv1d.weight}` |
| Vision Frontend | `patch=16, temporal=2, merge=2, GELU-tanh, 2D RoPE` | `depth=10, dim=576, heads=9, out=1280` | `model.visual.{patch_embed,pos_embed,blocks,merger}.*` |
| Paged KV Cache | Unconditional FP8 E4M3 per-head KV (`kv_write.cu`) | Full precision train; FP8-KV parity sim | `orlm_qk_norm_rope_fp8_kv_write` |

### Live ORLM `dump-hidden` Export Parity (`node04` GPU 0)

| Tiny Export Variant (`d=256, ffn=512, Ha=2, Hkv=1, Hd=256`) | Vision Loaded | `max_abs_hidden` | `mean_abs_hidden` | `cos_hidden` | `max_abs_logits` | `cos_logits` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `GDN_3L` (`3x linear_attention`) | No | **`4.48e-5`** (`< 1e-4`) | `1.10e-5` | `0.9999999` | `4.03e-4` | `0.9999999` |
| `HYBRID_4L + ViT` (`3 GDN + 1 Full-Attn + model.visual.*`) | **Yes** | `1.76e-4` (~1.4 FP16 ULP) | **`4.03e-5`** (`< 1e-4`) | **`0.9999993`** | **`9.38e-4`** (`< 1e-3`) | **`0.9999996`** |

---

## 6. Target ORLM Deployment VRAM Budget (`<= 4.0 GB` Cap)

| Memory Pool | BF16 Weights | FP8 Dense (`--fp8-dense`) | Notes |
| --- | ---: | ---: | --- |
| Text Trunk (`722.0M` params) | `1,444 MiB` | `758 MiB` | BF16 embed (`105 MiB`) + FP8/BF16 linear layers |
| Vision Frontend (`49.6M` params) | `100 MiB` | `100 MiB` | BF16 ViT resident for instant multimodal prefill |
| Native Hooks + 128-Shard `.dkw` Bank (2 gens CoW) | `48 MiB` | `48 MiB` | Double-buffered atomic generation slab (`~24 MiB`/gen) |
| FP8 Paged KV Cache (`6` Full-Attn layers, `8K` ctx) + `18` GDN States | `220 MiB` | `220 MiB` | `Hkv=2, Hd=256` FP8 KV (`~64 MiB`) + GDN recurrent states |
| CUDA Activations & Scratch Workspace | `280 MiB` | `280 MiB` | Prefill + ViT + Ontology-MoE fused kernel scratch |
| **Total Resident ORLM VRAM** | **`~2.09 GiB`** | **`~1.41 GiB`** | **Well under `4.0 GiB` ceiling (`~50-65%` headroom)** |

---

## 7. Pure-Functional Module Map

- `src/dynareason_v2/backbone/config.py`: Full/tiny configs, exact parameter accounting, ORLM `config.json` export (`0 class`).
- `src/dynareason_v2/backbone/blocks.py`: Zero-centered/gated RMSNorm, NeoX partial RoPE, SwiGLU, GDN, and Full-Attn (`0 class`).
- `src/dynareason_v2/backbone/vision_frontend.py`: 2D-RoPE ViT + 2x2 patch merger matching ORLM `model.visual.*` (`0 class`).
- `src/dynareason_v2/backbone/model.py`: Unified text + multimodal + loop + Ontology-MoE forward, Safetensors export, live ORLM parity (`0 class`).
- `src/dynareason_v2/backbone/tokenizer_train.py`: Compact `40,960` BPE trainer & Qwen3.5 compression benchmark (`0 class`).
