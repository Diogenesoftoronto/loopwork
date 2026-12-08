# Run data schema (shared by every producer and the dashboard)

Everything the dashboard shows comes from files under `runs/`. Producers are the local lab (`lab/`),
Modal jobs (`modal_jobs/`, synced down from the Modal volume), and eval scripts. Never invent a field
the dashboard needs without adding it here.

```
runs/
  <run_id>/                     # run_id: "<yyyymmdd-hhmm>-<short-name>", unique
    meta.json                   # written once at start, updated at end
    metrics.jsonl               # append-only scalar stream
    evals/<name>.json           # structured eval results (e.g. loop sweeps)
    probes/<name>.json          # tensors for heatmaps (logit lens, KL between passes, expert load)
    samples.jsonl               # optional: generations for side-by-side inspection
```

## meta.json
```json
{
  "run_id": "20261208-0100-e0-modadd-loop4",
  "experiment": "E0",                 // E0..E4, or "smoke"
  "kind": "train" | "eval" | "probe",
  "status": "running" | "done" | "failed",
  "started": "2026-12-08T01:00:00Z", "ended": null,
  "host": "local-rx6950xt" | "modal-H200" | ...,
  "config": { ... free-form hyperparameters ... },
  "tags": ["control:shuffled-labels", "deadfish"],   // controls MUST carry a "control:*" tag
  "gpu_hours": 0.0, "usd": 0.0,                      // cost meter, updated at end (or periodically)
  "notes": "free text"
}
```

## metrics.jsonl
One JSON object per line. Required: `step` (int), `t` (unix seconds). Everything else is a scalar
metric. Use `/` for grouping; per-loop-pass metrics use the suffix `@k<passes>`.
```json
{"step": 120, "t": 1765155600.1, "train/loss": 2.31, "train/lr": 3e-4, "train/grad_norm": 0.9,
 "eval/acc@k1": 0.41, "eval/acc@k2": 0.55, "eval/acc@k3": 0.61, "sys/tokens_per_s": 12000}
```

## evals/<name>.json  (loop sweep and similar)
```json
{
  "name": "loop_sweep",
  "x": "passes",                                  // the swept variable
  "rows": [
    {"task": "arith2", "passes": 1, "layer_calls": 24, "metric": "acc", "value": 0.41,
     "ci_lo": 0.38, "ci_hi": 0.44, "n": 1000, "control": null},
    {"task": "arith2", "passes": 1, "layer_calls": 24, "metric": "acc", "value": 0.25,
     "ci_lo": 0.22, "ci_hi": 0.28, "n": 1000, "control": "shuffled-labels"}
  ]
}
```

## probes/<name>.json  (heatmaps)
```json
{"name": "logit_lens", "x_label": "layer_call", "y_label": "pass", "x": [...], "y": [...],
 "z": [[...], ...], "value_label": "top1 agreement with final"}
```

## samples.jsonl
```json
{"step": 200, "prompt": "...", "target": "...", "outputs": {"k1": "...", "k3": "..."}}
```
