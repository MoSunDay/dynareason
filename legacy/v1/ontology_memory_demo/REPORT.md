# Ontology Memory Demo Report

This is a synthetic two-hop benchmark, not a general LLM result.
All numbers below were produced by this evaluation run.

- Checkpoint: `/root/llm-research-lab/ontology_memory_demo/artifacts/m1-iso-seed-1234/checkpoint.pt`
- Checkpoint smoke: `False`
- Evaluation smoke: `False`
- Trained steps / train seed: `10000` / `1234`
- Independent test worlds / seeds: `16` / `[100007922513886, 78364585400200, 110535420323195, 42592292199013, 111895873915274, 18256251588681, 33838331184478, 86004591479944, 20042700322838, 65380164113247, 34140300157778, 4370910677940, 81073702148244, 122940524691743, 115657752202619, 130072218543626]`
- Fresh evaluation master seed: `278716054937801`
- M1 validation gate accepted: `True`; weak relations: `0`
- M1 worst validation relation-slot accuracy: `1.0000`
- M1 worst validation global value-read accuracy: `1.0000`
- M1 fresh-seed replications / all accepted: `2` / `True`
- Source SHA256: `25860b4eca027584de1d123259776edb1a978e821ff05d24e1cdcef018ca0c13`
- Parameter SHA256: `23ca37228cc388d7449662f33c616df416126028db6c898499b7525e372ae841`
- Parameters unchanged by all memory updates: `True`

## Memory modes

N/A means the path metric is undefined for empty memory.
Query counts: validation full=64; full=4096; no=4096; oracle=1024; paired counterfactual=256.

| Mode | Queries | Answer | Hop1 object | Hop1 slot | Hop2 object | Hop2 slot | Full path | Slot visits/query |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 4096 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 16.00 |
| oracle | 1024 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2.03 |
| no | 4096 | 0.0620 | N/A | N/A | N/A | N/A | N/A | 0.00 |

Full per-world answer range: 1.0000..1.0000; non-perfect worlds: [].

## Wrong memory and local hot update (one paired trial set)

- Wrong and hot_update use identical queries and pre/post predictions: `True`.
- Paired trials / attempts / skipped (first-hop support would change): 256 / 259 / 3
- Edit target: authoritative gold `(middle, r2)` plus its permutation donor; no claim that a model-selected attention slot was edited.
- Baseline original-answer accuracy: 1.0000 (256/256)
- Wrong original-answer accuracy (post still outputs old): 0.0000 (0/256)
- Counterfactual compliance (post outputs new): 1.0000 (256/256)
- Baseline new-answer rate: 0.0000 (0/256)
- Compliance given baseline did not output new: 1.0000 (256/256)
- Baseline hop-1 accuracy (all trials, errors retained): 1.0000 (256/256)
- Old-to-new flip, conditioned on baseline==old: 1.0000 (256/256)
- Stale post==old, conditioned on baseline==old: 0.0000 (0/256)
- Prediction change rate (all paired trials): 1.0000 (256/256)
- Gold-support-disjoint answer accuracy delta (256 probes): 0.0000
- Local edit: [2] triples/update, optimizer steps=0; median 0.849 ms (range 0.811..1.599).

Slot visits count valid attention slots over both hops, not unique triples. Support-disjoint probes measure final-answer stability, not identical activations.

## Scaling measurements

- PyTorch: `2.7.1+cu126`; device: `cuda:0`
- Raw independent repeats and median/min/max are stored in `results.json`.

| Entities | Triples | Build ms (median) | Inference ms/batch (median) | Slot visits/query |
|---:|---:|---:|---:|---:|
| 64 | 512 | 7.652 | 2.221 | 16 |
| 256 | 2048 | 25.361 | 2.192 | 16 |
| 1024 | 8192 | 92.342 | 2.251 | 16 |
| 4096 | 32768 | 360.240 | 2.163 | 16 |

Scaling timings are measurements, not a proof of constant wall-clock time.
Read shapes stay at batch x 8 x 64 per hop; compiled storage grows with N.
Any smoke flag makes this a non-research run; otherwise interpret only this synthetic benchmark and its actual training/evaluation setup.
