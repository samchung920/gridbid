# Related work (surveyed 2026-12-02)

## Closest systems

| Work | What it does | Gap relative to GridBid |
|---|---|---|
| [esrpy](https://github.com/tonyelhabr/esrpy) ([post](https://tonyelhabr.github.io/openpowersys/posts/esrpy/index.html)) | Python backtester for ERCOT RT battery arbitrage (pre-RTC+B), 5-minute LP with a 55-minute lookahead. One week (Oct 1–7, 2025) at RHESS2_ESS1, 100 MW / 100 MWh: threshold $17.5K, optimizer $18.4K, perfect foresight $31.5K (optimizer ≈ 58% of perfect foresight). | No LLMs; RT only; no DAM; no wear cost in the objective; one node, one week; no license file. |
| [AlphaSearch (KDD 2026)](https://github.com/AgenticsFintekColumbia/agentics-energy-alphasearch) | CrewAI + MCP agent framework (Gemini/Ollama) where the LLM picks a forecaster and a controller (MILP, heuristics, RL). Streamlit app. MIT license. | No public comparison of models or architectures by profit; needs a Gurobi web license; daily energy arbitrage only; market/period not stated in the repo. |
| [Battery-Storage-Dispatch-and-Price-Arbitrage-Agent](https://github.com/Gokul123-git/Battery-Storage-Dispatch-and-Price-Arbitrage-Agent) | LangGraph agent sets policy parameters and calls a PuLP LP as a tool; LightGBM forecaster; rolling backtest; Streamlit. | Synthetic prices only; one model; single-author prototype; no ISO market rules. |
| [Tool-augmented LLM agents on energy analytics (arXiv 2606.26346)](https://arxiv.org/abs/2606.26346) | 243 expert tasks; ReAct agent with GridStatus, RAG, and a battery revenue optimizer tool; 7 models. | One-shot Q&A, not sequential operation; no optimizer baseline for profit. |
| [EnergyAgentBench (arXiv 2605.15230)](https://arxiv.org/abs/2605.15230) | 9 models on live energy data: siting, LCOE, portfolio, grid diagnosis. | Not battery operation or bidding. |
| [Behavioral Generative Agents for Power Dispatch and Auction (arXiv 2603.08477)](https://arxiv.org/abs/2603.08477) | LLM runs a home battery day by day vs. dynamic-programming optimum and a greedy rule. | Synthetic two-price market; one model; no profit-percentage or cost reporting. |
| [LLM in electricity markets paper list](https://github.com/Altrouge7/LLM-in-Electricity-Market-Papers-Datasets-and-Benchmarks) | ~120 papers. LLM bidding work is mostly Australian FCAS, P2P, and VPP simulation. | The list itself names "LLM-native bidding environments scarce" as an open gap. |

Commercial references (not runnable): Modo Energy ERCOT BESS index and methodology, Stem
Athena ERCOT benchmarking whitepaper (2023), Gridmatic backtests, Tesla Autobidder,
Fluence Mosaic. Useful for sanity-checking revenue magnitudes only.

## Gap

No open tool runs different LLM operators (models × agent designs) on the same historical
ERCOT prices under the same market rules and reports the profit each captures relative to a
perfect-foresight bound and a conventional optimizer, together with what the LLM calls cost.

## Product-track comparison plan

Run on our data and battery: esrpy (RT only), the LangGraph prototype (CSV drop-in), a
frontier model given the same inputs in plain chat, and AlphaSearch if a Gurobi license is
obtainable (otherwise reported as attempted). By-hand baseline: time one battery-size
analysis done manually in a spreadsheet or script.
