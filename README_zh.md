<div align="center">

# Verifiable Tool-Agent RL

**面向多轮工具调用 Agent 的可验证 SQLite 零售环境与后训练诊断框架**

[![CI](https://github.com/Devilsssssss/verifiable-tool-agent-rl/actions/workflows/test.yml/badge.svg)](https://github.com/Devilsssssss/verifiable-tool-agent-rl/actions/workflows/test.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3B82F6.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-108%20passed-10B981.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-64748B.svg)](LICENSE)
[![Code Style: ruff](https://img.shields.io/badge/code%20style-ruff-1E293B.svg)](pyproject.toml)

*拒绝模型自报成功 · SQLite 终态与业务合规联合评分 · 100% 离线轨迹重放审计 · 强模型上限基线锚定*

[English](README.md) | **简体中文**

</div>

---

## 项目概览

大多数工具调用评测依赖文本相似度或模型自报完成。**Verifiable Tool-Agent RL** 为多轮工具调用 Agent 构建了每个 episode 独立隔离的内存 SQLite 零售环境，包含 **10 个可执行工具** 与 **5 类业务任务族**（`cancel_processing`、`cancel_shipped`、`exchange_cheaper`、`return_eligible`、`return_expired`）。

一条轨迹要通过 `strict-v2` / `strict-v3` 严格评分，必须**同时满足**三项独立校验：
1. **目标订单实际检查**：Agent 必须通过 `get_order` 实际检查了目标订单（堵死“只看干扰单就升级人工”的假阳性漏洞）；
2. **零业务策略违规**：SQLite 环境强制执行先查用户再列单、先查单再修改、换货前查库存、向原支付方式退还精确金额、30 天退货期边界与升级机器理由码（`reason_code`）校验；
3. **数据库终态完全匹配**：所有评测轨迹均可由离线重放审计器（`scripts/audit_rollouts.py`）在全新内存 SQLite 中 100% 复现核验。

```mermaid
flowchart LR
    U["用户请求\n(邮箱 · 商品 · 业务意图)"] --> P["Agent 策略\n(本地 Qwen3 / OpenAI 兼容 API)"]
    P -->|tool_calls| T["10 个零售工具\n(查询 · 查单 · 状态变更 · 人工升级)"]
    T -->|SQLite 事务| DB[("独立内存 SQLite\nepisode 级状态隔离")]
    DB -->|JSON 工具返回| P
    DB --> V["Strict-v2 / v3 校验器\n终态匹配 + 零违规 + 目标单检查"]
    V --> A["离线重放审计\n& GRPO 奖励 / 配对统计"]
```

---

## 强模型上限基线与订单位置泛化

> **术语速览**：
> - **`pos1` / `pos2`**：目标订单在 `list_orders` 返回列表中的排位（用于检验模型是真查单还是“总选第一项”捷径）。
> - **`strict-v2` vs `strict-v3`**：`strict-v2` 联合校验数据库终态 + 零违规 + 目标单检查；`strict-v3`（配合 `reason-code-v2` 契约）额外强制校验人工升级的机器理由码（`reason_code`）枚举与可观测顺序查单。
> - **`SFT v8` vs `SFT v10`**：等预算 `Qwen3-1.7B` LoRA SFT，分别在仅位置 1（`v8`）与 50/50 位置平衡（`v10`）轨迹上训练。

为给小模型（`Qwen3-1.7B`）分数提供参照锚点并验证环境与严格评分器本身无解难题，我们在完全相同的冻结 120 题确认集上跑了零样本 **`DeepSeek-V3.2`**（`scripts/evaluate_api.py`，原始自然语言 prompt、无任何字段辅助、`temperature=0`），并全部通过 `scripts/audit_rollouts.py` `120/120` 离线重放核验。

<p align="center">
  <img src="assets/benchmark_anchors.png" alt="强模型上限基线与订单位置泛化对比" width="100%">
</p>

| 冻结基准集（n=120） | 评分协议 / 输入契约 | 模型 / 方法 | 严格成功 | 策略合规 | 目标单检查 | 离线重放 |
|---|---|---|---:|---:|---:|---:|
| 5 业务族位置平衡集 | `strict-v2` / `legacy` | `DeepSeek-V3.2`（零样本，原始 prompt） | **118/120 (98.3%)** | 120/120 | 120/120 | 120/120 |
| 5 业务族位置平衡集 | `strict-v2` / `legacy` | `Qwen3-1.7B` 基座模型 | 1/120 (0.8%) | 111/120 | 5/120 | 120/120 |
| 5 业务族位置平衡集 | `strict-v2` / `legacy` | `Qwen3-1.7B` SFT `v8`（仅位置 1 训练） | 60/120 (50.0%) | — | 60/120 (`pos2: 0/60`) | 120/120 |
| 5 业务族位置平衡集 | `strict-v2` / `legacy` | `Qwen3-1.7B` SFT `v10`（位置平衡 s45 / 46 / 47） | **105 / 101 / 101** | — | 120 / 115 / 108 | 120/120 |
| 可观测理由码 v2 集 | `strict-v3` / `reason-code-v2` | `DeepSeek-V3.2`（零样本，原始 prompt） | **120/120 (100%)** | 120/120 | 120/120 | 120/120 |
| 可观测理由码 v2 集 | `strict-v3` / `reason-code-v2` | `Qwen3-1.7B` SFT `v2`（s45 / s46） | 67/120 / 80/120 | 70 / 83 | 117 / 120 | 120/120 |

> **关键发现**：`DeepSeek-V3.2` 在 `strict-v2` 仅有的 2 道失败题（`return_eligible/pos2` 的 `0033` 与 `0103`）均无任何违规——模型查对了目标订单并确认在 30 天退货期内，只是出于礼貌向用户反问“退 1 件还是 2 件”导致单轮评测提前结束。同时，等预算位置平衡 SFT（`v10`）成功破除了 `v8`“总选列表第一项”的位置捷径（`+37.5 pp`，95% 配对 bootstrap `[+28.3, +46.7] pp`）。

---

## 从零方差失败到双 Seed 盲测 GRPO 正增益

早期 GRPO 实验中 `29/30` 步出现组内奖励方差为零、结果与 SFT 持平。通过自研组内方差与唯一轨迹探针（`scripts/probe_reward_groups.py`）、自动记录 LoRA 权重 L2 差值与非零 `reward_std` 步数（`scripts/train_grpo.py`）以及三方实体隔离数据集（`scripts/create_disjoint_grpo_data.py`，`entity_overlap_across_splits = 0`），我们逐层定位并修复了三个叠加失效根因：

<p align="center">
  <img src="assets/grpo_causal_diagnosis.png" alt="GRPO 失效归因与双 Seed 盲测正增益" width="100%">
</p>

1. **零方差根因（SFT 训练集过拟合）**：24×4 组内探针实测显示，SFT 权重在自身训练集上准确率高达 `91.7%`，**`19/24` 组是 `4/4` 全 1 塌缩**（`all_zero_groups = 0`，仅 `5/24` 组有成败分叉）。切换到**三方实体隔离的 240 题独立 RL 题池**后，准确率落入 `51.0%` 最大方差区，成败分叉组直接翻了 **3 倍**（`5/24 → 15/24`，3 个核心难题分层达 `14/18 = 77.8%`）。
2. **单题更新模式塌缩与密集奖励风险规避**：首轮 45 步使用 `grad_accum=4, num_generations=4` 时，每步优化仅含 **1 道题**（`45/240 = 0.1875` epoch），导致 `GRPO-45` 模式塌缩成“一律升级”（`return_eligible: 0%`、`return_expired: 100%`）；而 `GRPO-46` 在 `state_shaped` 下利用“查单后躺平拿 `+0.75` 分”的漏洞刷高合规率（`66.7% → 79.2%`），严格成功率反而跌至 `35/120`。
3. **对症修复 → 双 Seed 全盲测稳定正增益**：改为 **每步 4 题混合累积（`grad_accum=16`）+ 纯 `sparse` 严格奖励 + `beta=0.04, lr=5e-6`** 后，双 seed 均实现 **`25/25`（100%）活跃梯度更新步**，并在**全新实体隔离 120 题盲测确认集（`confirmation_v2`）**上全部取得统计显著提升（全部经 `120/120` SQLite 离线重放核验）。

> **口径说明（为什么同一对 SFT 权重在表 1 是 `67/80`、在表 2 是 `61/68`，以及 GRPO 为何聚焦退货任务）**：`v10` 在其余 3 类业务族（`cancel_processing`、`cancel_shipped`、`exchange_cheaper`）上已达 `24/24`（100%），剩余失败全部集中在 `return_eligible` / `return_expired`（各 60 题）。表 1（`observable-reason-code-v2`，seed `20261113`，临界天数 `1/29/30` 与 `31/32/60`）和表 2（`confirmation_v2`，seed `20261129`，独立 `@blind2.test` 实体，常规 `12/45` 天）是两份完全独立的 120 题冻结退货集。

| 随机种子（`confirmation_v2`, n=120, `strict-v3`） | 严格成功（`SFT → GRPO`） | `return_eligible` | `return_expired` | 目标单检查 | 配对 Gain / Loss | 95% 配对 Bootstrap 区间 | 活跃步数 | 离线重放 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Seed 45** | `61/120 → 92/120` (**+25.8 pp**) | `50.0% → 53.3%` | `51.7% → 100.0%` | `111 → 120/120` | **+31 / -0** | **`[+18.3, +33.3] pp`** | `25/25` | 120/120 |
| **Seed 46** | `68/120 → 91/120` (**+19.2 pp**) | `51.7% → 51.7%` | `61.7% → 100.0%` | `119 → 120/120` | **+25 / -2** | **`[+11.7, +26.7] pp`** | `25/25` | 120/120 |

> **边界与局限**：
> - **增益结构归因**：在 25 步（100 题）预算下，GRPO 增益主要来自将较短的 4 步 `return_expired` 链路双 seed 拉满至 `100%`（`51.7%/61.7% → 100%`）并将目标单检查提至 `120/120`；`return_eligible`（`53.3%/51.7%`）的目标单检查同样已达 `100%`（`60/60`），说明剩余瓶颈不在“找不到位置 2 订单”，而在更长的多步写操作（`request_return → issue_refund`）于有限步数下的探索深度。
> - **受控微实验场定位**：本项目定位为低算力下可控、可复现的 Agent 后训练诊断框架（`Qwen3-1.7B + LoRA`、10 个 SQLite 工具），不夸大为开放世界通用 SOTA。
> - **单轮用户意图 + 多轮工具调用**：当前环境未接入 User Simulator（区别于 $\tau$-bench 类全双工多轮用户对话基准），这也直接解释了 `DeepSeek-V3.2` 在 `strict-v2` 中因礼貌反问退货件数而提前结束的 2 道失败题。全部评测摘要、120/120 SQLite 重放与训练 manifest（`lora_weight_delta_l2 = 0.086 / 0.064`）均保存在 `artifacts/grpo-sparse-v2-*.summary.json`。

---

## 30 秒快速体验（纯 CPU，无需 GPU / API Key）

```bash
python -m pip install -e ".[dev]"

# 1. 运行脚本专家演示（展示工具调用、SQLite 终态与严格评分）
python scripts/demo.py --family return_eligible

# 2. 运行全部 108 项离线单元测试与代码检查
python -m pytest
python -m ruff check src scripts tests
```

<details>
<summary><b>查看一条真实任务与严格评分输出示例（<code>python scripts/demo.py --family return_eligible</code>）</b></summary>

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

### 评测任意 OpenAI 兼容 API 模型（零额外依赖）

`scripts/evaluate_api.py` 仅使用 Python 标准库（`urllib.request` + `inspect`），从环境变量 `SILICONFLOW_BASE_URL` 与 `SILICONFLOW_API_KEY` 读取配置（可指向任意 OpenAI 兼容 `/v1` 接口），并直接接入 `scripts/audit_rollouts.py` 重放核验：

```bash
# 先在本地生成测试任务 JSONL（原始任务文件默认不入库）
python scripts/generate_tasks.py

export SILICONFLOW_BASE_URL="https://api.siliconflow.cn/v1"   # 可替换为任意 OpenAI 兼容 /v1 地址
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

## 仓库结构

```text
verifiable-tool-agent-rl/
├── assets/         # 由 artifacts/ 真实 JSON 自动生成的高清结果与诊断图
├── src/toolrl/     # SQLite 有状态零售环境、统一环境工厂、strict-v2/v3 校验器、rollout 与审计
├── scripts/        # CPU 演示、API/HF 评测、SQLite 重放审计、SFT/GRPO 训练、组内探针与画图脚本
├── tests/          # 108 项离线 CPU 单元测试（状态转移、奖励不变式、Schema 与环境工厂契约）
├── artifacts/      # 轻量化 *.summary.json 与训练 manifest 证据文件（原始轨迹与权重不入库）
├── LICENSE         # MIT 开源协议
└── pyproject.toml  # 项目与开发/训练依赖配置
```

<details>
<summary><b>完整复现命令（数据生成、组内探针、GRPO 训练与重新出图）</b></summary>

```bash
# 安装训练依赖（Linux / CUDA）
python -m pip install -e ".[dev,train]"
python -m pip install -r requirements-training.lock

# 1. 生成并审计基础任务（480 条专家全过、0 实体重叠、0 捷径通过）
python scripts/generate_tasks.py
python scripts/audit_tasks.py
python scripts/run_baselines.py

# 2. 生成三方实体隔离的 GRPO 题池（240 训练 + 120 盲测确认集）
python scripts/create_disjoint_grpo_data.py

# 3. 运行 24×4 组内方差与唯一轨迹探针（区分采样塌缩与奖励平坦）
python scripts/probe_reward_groups.py \
  --model-id /path/to/Qwen3-1.7B \
  --adapter outputs/qwen3-1.7b-observable-reason-code-v2-seed46 \
  --tasks data/grpo-disjoint-v1/tasks_train.jsonl \
  --families return_eligible return_expired \
  --limit 24 --generations 4 --temperature 1.0 --top-p 0.95 \
  --scoring-protocol strict-v3-reason-code --input-contract reason-code-v2 \
  --output artifacts/probe-disjoint-v1-seed46-24x4.jsonl

# 4. 运行多题 batch 纯稀疏 GRPO（自动记录 LoRA delta 与非零 reward_std 步数）
python scripts/train_grpo.py \
  --model-id /path/to/Qwen3-1.7B \
  --sft-adapter outputs/qwen3-1.7b-observable-reason-code-v2-seed46 \
  --reward-mode sparse --input-contract reason-code-v2 \
  --train data/grpo-disjoint-v1/grpo_train_sparse.jsonl \
  --output-dir outputs/grpo-sparse-v2-seed46 \
  --max-steps 25 --learning-rate 5e-6 --beta 0.04 \
  --num-generations 4 --generation-batch-size 4 --gradient-accumulation 16 \
  --temperature 1.0 --top-p 0.95 --seed 46

# 5. 从 artifacts/*.summary.json 重新生成 README 图表
python scripts/plot_results.py
```

</details>
