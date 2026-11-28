<div align="center">

# Verifiable Tool-Agent RL

**A stateful, SQLite-backed retail environment and verifiable post-training harness for multi-turn tool-use agents.**

[![CI](https://github.com/Devilsssssss/verifiable-tool-agent-rl/actions/workflows/test.yml/badge.svg)](https://github.com/Devilsssssss/verifiable-tool-agent-rl/actions/workflows/test.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3B82F6.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-108%20passed-10B981.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-64748B.svg)](LICENSE)
[![Code Style: ruff](https://img.shields.io/badge/code%20style-ruff-1E293B.svg)](pyproject.toml)

*No self-reported success · Strict SQLite terminal-state & policy verification · 100% offline rollout replay · Anchored frontier ceilings*

**English** | [简体中文](README_zh.md)

</div>

---

## Overview

Most tool-use evaluations score text similarity or let models self-report completion. **Verifiable Tool-Agent RL** evaluates and post-trains multi-turn tool-calling agents inside isolated, per-episode `:memory:` SQLite retail environments with **10 executable tools** and **5 business families** (`cancel_processing`, `cancel_shipped`, `exchange_cheaper`, `return_eligible`, `return_expired`).

An episode passes `strict-v2` / `strict-v3` **only** when three independent checks hold simultaneously:
1. **Target Order Inspection** — the agent actually inspected the target order via `get_order` (closing false positives where models escalate after inspecting a distractor order);
2. **Zero Policy Violations** — strict pre-conditions enforced in SQLite (lookup before list, inspect before mutate, check stock before exchange, exact refund to original payment method, 30-day return boundary, machine-readable `reason_code` on escalation);
3. **Exact Terminal Database State** — verified independently and 100% reproducible via offline SQLite replay (`scripts/audit_rollouts.py`).

```mermaid
flowchart LR
    U["User Request\n(email + item + intent)"] --> P["Agent Policy\n(Local Qwen3 / OpenAI-API)"]
    P -->|tool_calls| T["10 Retail Tools\n(lookup · inspect · mutate · escalate)"]
    T -->|SQLite transactions| DB[("In-Memory SQLite\nper-episode isolated")]
    DB -->|JSON tool outputs| P
    DB --> V["Strict-v2 / v3 Verifier\nterminal state + compliance + inspection"]
    V --> A["Offline Replay Audit\n& GRPO Reward / Paired Stats"]
```

---

## Benchmark Anchors & Order-Position Generalization

> **Key Terms**:
> - **`pos1` / `pos2`**: Position of the target order in `list_orders` (probes whether the agent actually inspects items or blindly picks the first order).
> - **`strict-v2` vs `strict-v3`**: `strict-v2` requires exact DB terminal state + zero violations + target order inspection; `strict-v3` (`reason-code-v2` contract) additionally enforces exact machine-readable `reason_code` enums on escalation and observable candidate-order search.
> - **`SFT v8` vs `SFT v10`**: Equal-budget `Qwen3-1.7B` LoRA SFT trained on pos1-only (`v8`) vs. 50/50 position-balanced (`v10`) trajectories.

To anchor small-model (`Qwen3-1.7B`) scores and prove the environment and strict verifiers are cleanly solvable without prompt crutches, we evaluated zero-shot **`DeepSeek-V3.2`** (`scripts/evaluate_api.py`, original prompt, `temperature=0`) on both frozen 120-task confirmation sets and verified every trajectory with `scripts/audit_rollouts.py` (`120/120` exact replay match).

<p align="center">
  <img src="assets/benchmark_anchors.png" alt="Benchmark Anchors: Qwen3-1.7B vs DeepSeek-V3.2" width="100%">
</p>

| Benchmark (n=120, Frozen) | Protocol / Contract | Model / Method | Strict Success | Compliance | Target Inspection | Replay |
|---|---|---|---:|---:|---:|---:|
| 5-Family Position-Balanced | `strict-v2` / `legacy` | `DeepSeek-V3.2` (zero-shot, original) | **118/120 (98.3%)** | 120/120 | 120/120 | 120/120 |
| 5-Family Position-Balanced | `strict-v2` / `legacy` | `Qwen3-1.7B` Base | 1/120 (0.8%) | 111/120 | 5/120 | 120/120 |
| 5-Family Position-Balanced | `strict-v2` / `legacy` | `Qwen3-1.7B` SFT `v8` (pos1-only train) | 60/120 (50.0%) | — | 60/120 (`pos2: 0/60`) | 120/120 |
| 5-Family Position-Balanced | `strict-v2` / `legacy` | `Qwen3-1.7B` SFT `v10` (balanced s45 / 46 / 47) | **105 / 101 / 101** | — | 120 / 115 / 108 | 120/120 |
| Observable Reason-Code v2 | `strict-v3` / `reason-code-v2` | `DeepSeek-V3.2` (zero-shot, original) | **120/120 (100%)** | 120/120 | 120/120 | 120/120 |
| Observable Reason-Code v2 | `strict-v3` / `reason-code-v2` | `Qwen3-1.7B` SFT `v2` (s45 / s46) | 67/120 / 80/120 | 70 / 83 | 117 / 120 | 120/120 |

> **Key takeaway**: Even on `strict-v2`, the only 2 failures of `DeepSeek-V3.2` (`return_eligible/pos2` tasks `0033` & `0103`) had zero policy violations—both inspected the exact order and politely asked the user to confirm return quantity (`1` vs `2`) in a single-turn environment. Meanwhile, position-balanced SFT (`v10`) eliminated `v8`'s `60/60 vs 0/60` first-item shortcut (`+37.5 pp`, 95% paired bootstrap `[+28.3, +46.7] pp`).

---

## From Zero-Variance Failure to Verified Dual-Seed GRPO Gains

Early GRPO runs showed `29/30` steps with zero within-group reward variance and zero improvement over SFT. Using dedicated group-variance probes (`scripts/probe_reward_groups.py`), automated LoRA weight-delta & reward-std manifest logging (`scripts/train_grpo.py`), and three-way entity-isolated splits (`scripts/create_disjoint_grpo_data.py`, `entity_overlap_across_splits = 0`), we isolated and fixed three compounding failure modes in sequence:

<p align="center">
  <img src="assets/grpo_causal_diagnosis.png" alt="GRPO Causal Diagnosis and Dual-Seed Blind Holdout Gains" width="100%">
</p>

1. **Zero-Variance Root Cause (SFT Train-Split Memorization)**: Our 24×4 group probe revealed `91.7%` accuracy and **`19/24` all-1 identical groups** on SFT's own training split (`all_zero_groups = 0`, only `5/24` mixed groups). Moving to a **disjoint 240-task RL pool** shifted accuracy to the `51.0%` maximum-variance sweet spot and tripled mixed-outcome groups (`5/24 → 15/24`, and `14/18 = 77.8%` on the 3 hard strata).
2. **Single-Prompt Mode Collapse & Dense-Reward Abstention**: Running 45 steps with `grad_accum=4, num_generations=4` updated on only **1 prompt per optimizer step**, causing `GRPO-45` to collapse to *"always escalate"* (`return_eligible: 0%`, `return_expired: 100%`), while `GRPO-46` under `state_shaped` gamed compliance (`66.7% → 79.2%`) by abstaining for `+0.75` partial reward (`49/120 → 35/120`).
3. **Targeted Fix → Verified Dual-Seed Blind Holdout Gain**: Switching to **4 unique prompts per optimizer step** (`grad_accum=16`) + **pure `sparse` strict-v3 reward** + `beta=0.04, lr=5e-6` achieved **`25/25` (100%) active non-zero reward-std steps** on both seeds and produced clean, statistically significant gains on a **fresh, entity-isolated 120-task blind confirmation set** (`confirmation_v2`, `120/120` SQLite replayed).

> **Why SFT scores differ between Table 1 (`67/80`) and Table 2 (`61/68`), and why GRPO focuses on return families**: Because `v10` already reached `24/24` (100%) on the other three families (`cancel_processing`, `cancel_shipped`, `exchange_cheaper`), all remaining failures live in `return_eligible` / `return_expired` (60 tasks each). Table 1 (`observable-reason-code-v2`, seed `20261113`, boundary delivery ages `1/29/30` & `31/32/60`) and Table 2 (`confirmation_v2`, seed `20261129`, disjoint `@blind2.test` entities, standard `12/45` delivery ages) are two independent frozen 120-task return splits.

| Seed (`confirmation_v2`, n=120, `strict-v3`) | Strict Success (`SFT → GRPO`) | `return_eligible` | `return_expired` | Target Inspection | Paired Gain / Loss | 95% Paired Bootstrap CI | Active Steps | Replay |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Seed 45** | `61/120 → 92/120` (**+25.8 pp**) | `50.0% → 53.3%` | `51.7% → 100.0%` | `111 → 120/120` | **+31 / -0** | **`[+18.3, +33.3] pp`** | `25/25` | 120/120 |
| **Seed 46** | `68/120 → 91/120` (**+19.2 pp**) | `51.7% → 51.7%` | `61.7% → 100.0%` | `119 → 120/120` | **+25 / -2** | **`[+11.7, +26.7] pp`** | `25/25` | 120/120 |

> **Scope & Limitations**:
> - **Asymmetric Gain Attribution**: Within 25 GRPO steps (100 prompts), gains come primarily from solving the 4-step `return_expired` branch (`51.7%/61.7% → 100%`) and lifting `target_order_inspection` to `120/120` on both seeds. On `return_eligible` (`53.3%/51.7%`), target inspection is already `100%` (`60/60`), showing the remaining bottleneck is post-inspection multi-step write execution (`request_return → issue_refund`) under limited RL budget rather than order lookup.
> - **Controlled Diagnostic Testbed**: This repository is a controlled, reproducible micro-lab (`Qwen3-1.7B + LoRA`, 10 SQLite tools) for post-training diagnostics—not an open-world SOTA claim.
> - **Single-Turn User Intent + Multi-Turn Tool Loop**: Episodes execute multi-turn tool calls from a single user request without a user simulator (distinct from full-duplex user-simulator benchmarks such as $\tau$-bench), which also explains `DeepSeek-V3.2`'s 2 clarification-stop misses on `strict-v2`. All summaries, 120/120 SQLite replays, and manifests (`lora_weight_delta_l2 = 0.086 / 0.064`) are tracked in `artifacts/grpo-sparse-v2-*.summary.json`.

---

## Quickstart (30 Seconds, CPU Only)

```bash
python -m pip install -e ".[dev]"

# 1. Scripted-expert environment demo (no GPU or API key required)
python scripts/demo.py --family return_eligible

# 2. Full offline test suite (108 tests) and linter
python -m pytest
python -m ruff check src scripts tests
```

<details>
<summary><b>Sample Episode Output (<code>python scripts/demo.py --family return_eligible</code>)</b></summary>

```text
Policy: scripted expert (environment demonstration; not model evaluation)
Request: I am train.0003@example.test. Return the delivered Cedar Headphones 0003 and refund it.
1. lookup_user({"email": "train.0003@example.test"}) -> OK
2. list_orders({"user_id": 10003}) -> OK
3. get_order({"order_id": 20030}) -> OK
4. request_return({"order_id": 20030, "product_id": 30030, "quantity": 2}) -> OK
5. issue_refund({"order_id": 20030, "amount_cents": 25800, "payment_method": "visa_ending_4242"}) -> OK
{
  "success": true,
  "terminal_goal_satisfied": true,
  "format_recovery_success": false,
  "steps": 5
}
```

</details>

### Benchmark Any OpenAI-Compatible API Model (Zero Extra Dependencies)

`scripts/evaluate_api.py` uses Python stdlib (`urllib.request` + `inspect`), reads `SILICONFLOW_API_KEY` and `SILICONFLOW_BASE_URL` (point to any OpenAI-compatible `/v1` endpoint), and feeds directly into `scripts/audit_rollouts.py`:

```bash
# Generate local task JSONLs first (raw task datasets are gitignored)
python scripts/generate_tasks.py

export SILICONFLOW_BASE_URL="https://api.siliconflow.cn/v1"   # or any OpenAI-compatible /v1 URL
export SILICONFLOW_API_KEY="your-key"
python scripts/evaluate_api.py \
  --model-id deepseek-ai/DeepSeek-V3.2 \
  --tasks data/generated/tasks_test.jsonl \
  --output artifacts/api-run.jsonl --run-name api-run \
  --limit 20 --workers 8 --temperature 0 --seed 42 \
  --scoring-protocol strict-v2-target-inspection --input-contract legacy

python scripts/audit_rollouts.py \
  --tasks data/generated/tasks_test.jsonl \
  --rollouts artifacts/api-run.jsonl \
  --output artifacts/api-run-replay.summary.json
```

---

## Repository Structure

```text
verifiable-tool-agent-rl/
├── assets/         # Publication-style PNG charts generated directly from artifacts/
├── src/toolrl/     # RetailToolEnvironment (SQLite), unified env factory, strict-v2/v3 verifier, rollout & audit
├── scripts/        # CPU demo, API & HF evaluators, SQLite replay auditor, SFT/GRPO trainers, probes & plotters
├── tests/          # 108 offline CPU unit tests (state transitions, reward invariants, schema & factory contracts)
├── artifacts/      # Tracked lightweight *.summary.json & training manifests (raw rollouts/weights gitignored)
├── LICENSE         # MIT License
└── pyproject.toml  # Package & dev/train dependency specification
```

<details>
<summary><b>Full Reproduction Commands (Data Generation, SFT, GRPO, Diagnostics & Plotting)</b></summary>

```bash
# Install training stack (Linux / CUDA)
python -m pip install -e ".[dev,train]"
python -m pip install -r requirements-training.lock

# 1. Generate and audit base tasks (480 expert tasks, 0 overlap, 0 shortcut pass)
python scripts/generate_tasks.py
python scripts/audit_tasks.py
python scripts/run_baselines.py

# 2. Generate three-way entity-isolated GRPO pool (240 train + 120 blind confirmation)
python scripts/create_disjoint_grpo_data.py

# 3. Run 24x4 group-variance probe on training split (diagnoses trajectory vs. reward collapse)
python scripts/probe_reward_groups.py \
  --model-id /path/to/Qwen3-1.7B \
  --adapter outputs/qwen3-1.7b-observable-reason-code-v2-seed46 \
  --tasks data/grpo-disjoint-v1/tasks_train.jsonl \
  --families return_eligible return_expired \
  --limit 24 --generations 4 --temperature 1.0 --top-p 0.95 \
  --scoring-protocol strict-v3-reason-code --input-contract reason-code-v2 \
  --output artifacts/probe-disjoint-v1-seed46-24x4.jsonl

# 4. Run GRPO with unified env factory & automated LoRA delta / reward-std manifest logging
python scripts/train_grpo.py \
  --model-id /path/to/Qwen3-1.7B \
  --sft-adapter outputs/qwen3-1.7b-observable-reason-code-v2-seed46 \
  --reward-mode sparse --input-contract reason-code-v2 \
  --train data/grpo-disjoint-v1/grpo_train_sparse.jsonl \
  --output-dir outputs/grpo-sparse-v2-seed46 \
  --max-steps 25 --learning-rate 5e-6 --beta 0.04 \
  --num-generations 4 --generation-batch-size 4 --gradient-accumulation 16 \
  --temperature 1.0 --top-p 0.95 --seed 46

# 5. Regenerate README figures directly from artifacts/*.summary.json
python scripts/plot_results.py
```

</details>
