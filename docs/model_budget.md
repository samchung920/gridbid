# Models and API budget

Prices from the course page (https://cs2680.seas.harvard.edu/computing/api, as published
2026-08-22), USD per 1M tokens, input / output. Model ID strings come from Canvas.

## Models to test (one per provider per tier)

| Tier | Model | Price in / out | Role |
|---|---|---|---|
| Cheap | GPT-5.6 Luna | $0.20 / $1.20 | Full-year runs, full ladder, repeated runs |
| Cheap | Gemini 3.5 Flash-Lite | $0.30 / $2.50 | Same |
| Cheap | Claude Haiku 4.5 | $1.00 / $5.00 | Same |
| Frontier | GPT-5.6 Terra | $2.00 / $12.00 | Sampled weeks, L0 and L3 |
| Frontier | Gemini 3.1 Pro (preview) | $2.00 / $12.00 | Same |
| Frontier | Claude Sonnet 5 | $2.00 / $10.00 | Same |
| Optional ceiling | Claude Opus 5 | $5.00 / $25.00 | L3 on a few weeks only, if budget allows |

Excluded: Claude Fable 5 ($10 / $50, too expensive for a year of daily decisions), GPT-5.6 Sol
(promotional price only guaranteed through 2026-11-21), GPT-5.5 (previous generation).

## Token assumptions per simulated day (two decisions: DAM at 10:00, RT at 14:30)

| Operator | Input tokens / day | Output tokens / day (incl. reasoning) |
|---|---|---|
| L0 direct | 10k | 5k |
| L1 / L2 tools | 50k | 8k |
| L3 optimizer tool | 80k | 10k |

These are estimates; the pilot (within the default $1) measures the real numbers first.

## Cost per simulated day

| Model | L0 | L1 / L2 | L3 |
|---|---|---|---|
| GPT-5.6 Luna | $0.008 | $0.020 | $0.028 |
| Gemini 3.5 Flash-Lite | $0.016 | $0.035 | $0.049 |
| Claude Haiku 4.5 | $0.035 | $0.090 | $0.130 |
| GPT-5.6 Terra / Gemini 3.1 Pro | $0.080 | $0.196 | $0.280 |
| Claude Sonnet 5 | $0.070 | $0.180 | $0.260 |

## Experiment budget

| Experiment | Scope | Est. cost |
|---|---|---|
| Pilot | 1 day × 6 models × L0, L3 (measures real token use) | < $1 |
| Tuning (dev) | 2024 weeks, prompt iterations, cheap models | $25 |
| E1 full year | 2025 (338 days) × 3 cheap models × L0, L3 × 1 run | $90 |
| E2 ladder + variance | 8 sampled weeks × 3 cheap models × L0–L3 × 3 runs | $93 |
| E3 frontier | 8 sampled weeks × 3 frontier models × L0, L3 × 1 run | $59 |
| E4 hourly-update ablation | 2 weeks × 2 cheap models × L0 hourly | $5 |
| E5 live paper trading | Dec 3–8 × 2 operators | $5 |
| **Total** | | **≈ $280** (request $300) |

Minimum viable (75% goal): pilot + tuning + E1 on Luna and Flash-Lite + E3 on one frontier
model ≈ $80–100.

## Cost controls

- Hard spend cap in code (`SPEND_CAP_USD`); every call's tokens and cost are logged and the
  run stops at the cap.
- Pilot first, then re-estimate before each experiment.
- Prompt caching on Anthropic models (cache hits cost 10% of input).
- Low reasoning effort by default; higher effort only as an explicit ablation.
