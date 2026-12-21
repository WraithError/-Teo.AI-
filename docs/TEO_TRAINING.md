# Training Teo — safe, editable, manageable

## The workflow (4 commands)
```
python tools/teo_runs.py doctor  --config configs/teo_small_rope.json     # 1. preflight, trains nothing
python ai/training/train_transformer.py --config configs/teo_small_rope.json --run-name rope_v1   # 2. train
python tools/teo_runs.py compare small_baseline rope_v1                    # 3. is it really better? (says when NOT comparable)
python tools/teo_runs.py promote rope_v1                                   # 4. make the app serve it (old model is kept)
```
Interrupted (Kaggle 12h limit)? Same train command + `--resume`. Check files any time: `teo_runs.py verify NAME`.
The run called `transformer` is the **serving slot** (what the app loads). Train in named runs, promote winners into it.

## Editing the model = editing one JSON value (configs/*.json, flags override the file)
`preset` tiny|small|base · `pos_encoding` learned|rope · `norm` layernorm|rmsnorm · `ffn` mlp|swiglu ·
`n_kv_head` (grouped-query) · `attn_impl` manual|sdpa · plus lr, epochs, batch_size, dropout, ...
A different architecture = a different model = a new `--run-name` (resume refuses to mix them). Defaults = the original Toy Teo;
old checkpoints load unchanged.

## What now protects you (each has a test in tests/test_teo_enhancements.py)
| Mistake | What happens |
|---|---|
| Resume with a different lr / epochs / data / tokenizer / any setting | Refused, listing exactly what differs (`--extend-schedule` = deliberate lengthening) |
| Resume after the weights were changed by a bad edit | Refused BEFORE loading weights, so you get words, not a torch crash |
| Training in a folder that already has a model | Refused: `--resume`, `--fresh` (old folder moved aside, never deleted) or a new `--run-name` |
| No validation data | Refused unless `--no-validation` (overfitting would be invisible) |
| Validation split drifting as data grows / same exchange in train and val | Split is by content hash; overlap stops the run |
| Exchanges longer than `--max-seq-len` | Counted and warned (their `<EOS>` is lost), fatal with `--strict` |
| Params >> trained tokens | ATTENTION box at start AND end, saved to `warnings.txt` (can't be hidden by `grep -v Warning`) |
| Half-written / corrupted checkpoint | SHA-256 manifests; damaged resume skipped loudly; damaged best refused on load |
| Crash between saving "best" and "resume" | Best is read back from the best checkpoint's own card; it can never regress |
| NaN loss / gradient | Stops with the epoch and batch number |
| Loaded model fails while generating | Engine says so (`status()["last_error"]`), no more "brain's not trained yet" |
| Typos in a run file | Unknown key / wrong type / bad choice -> stops with the valid options |
| Non-positive grad-clip, negative warmup/decay/patience, bad run name | Refused with an example |

## Speed (all optional, none change the maths except bucketing's batch order)
`--attn-impl sdpa` (fused attention, equal to manual within 1e-5: tested) · length-bucketed batches (default on; `--no-bucket` = old order) ·
`--fused-adamw` (CUDA) · per-stage GPU syncs only with `--profile-timing` · generation uses a KV cache (tested identical to uncached).

## Honest limits
- Not run on a GPU: `--fused-adamw`, CUDA RNG restore, GPU speed-ups. Resume is bit-exact on CPU (tested); GPU kernels may differ in the last bits.
- Bucketing changes batch composition. A run started BEFORE this upgrade has no fingerprint to catch that, so when you `--resume` it, pass `--no-bucket` yourself to keep its original batch order.
- The 22-109 parameters-per-token warnings are real: with ~31k trained tokens the data, not the architecture, is the limit.
- Old checkpoints (no fingerprint) resume with the older, partial checks and say so.
