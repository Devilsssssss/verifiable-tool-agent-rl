# reason-code-grpo-v1 探索协议

状态：两个匹配 reason-code SFT seed 已完成新冻结集评测、逐条 rollout 重放和分层诊断，但都未通过预注册门槛；**GRPO 未启动，RL 增益仍未证实**。

## 目的

最终 GRPO 的主要失败来自 strict-v3 的理由码动作契约未被旧 SFT 看到。本轮先把同一契约贯穿到：

1. SFT 训练数据；
2. GRPO 训练数据；
3. 原生 TRL 工具 schema；
4. strict-v3 评分和独立盲测。

这是一项输入/动作契约修复后的 RL 探索，不是对历史 GRPO 结果的重命名。

## 固定变量

| 变量 | 本轮设置 |
| --- | --- |
| 基座 | `models/Qwen3-1.7B` |
| SFT 数据 | `data/reason-code-sft-v1/`，300 个训练任务、900 个训练视图 |
| GRPO 数据 | `data/reason-code-grpo-v1/train.jsonl`，300 个任务 |
| 评分 | `strict-v3-reason-code` |
| 输入契约 | `reason-code-v1` |
| GRPO 奖励 | `strict_shaped` |
| 输入格式 | `canonical-v4` |
| SFT 预算 | 1 epoch、学习率 `2e-4`、batch 1、梯度累积 8、max length 4096 |
| GRPO 默认预算 | 30 steps、4 generations、generation batch 4 |

训练和评测都保留 seed45/46，不按结果挑选 seed。

## 新冻结盲测

`data/reason-code-grpo-v1/holdout/tasks_test.jsonl` 在候选 adapter 评估前生成，使用 seed `20261031`、ID offset `60000000`，包含：

- `return_eligible` 60 条、`return_expired` 60 条；
- 目标订单第一位 60 条、第二位 60 条；
- 新实体、ID 和措辞；
- strict-v3 理由码已经写入任务目标和专家轨迹；
- 与开发/训练划分的实体重叠为 0，专家严格成功 120/120。

生成摘要：`artifacts/reason-code-grpo-v1-holdout-audit.summary.json`。

## 运行顺序

1. 运行 reason-code SFT 数据契约审计。
2. 运行真实 SFT mask 审计，要求所有 mismatch、空监督和截断为 0。
3. 训练匹配 SFT seed45/46。
4. 在新盲测上评估两个 SFT，并保存逐条 rollout。
5. 只有两个 SFT 都达到预注册门槛（严格成功至少 108/120，即 90%；目标订单检查率 100%；政策合规率 100%），才运行短 GRPO pilot。
6. pilot 只有在原生 GRPO 日志显示组内奖励有变化、且没有格式/契约错误时，才运行完整双 seed。
7. 完整 GRPO 必须与同 seed SFT 在同一盲测上逐条配对比较，并重放全部轨迹。

训练前的固定数据命令：

```bash
python scripts/create_reason_code_sft_data.py
python scripts/audit_reason_code_data.py \
  --data data/reason-code-sft-v1/sft_train.jsonl \
        data/reason-code-sft-v1/sft_repair_train.jsonl \
        data/reason-code-sft-v1/sft_lookup_train.jsonl \
        data/reason-code-sft-v1/sft_repair_lookup_train.jsonl \
        data/reason-code-sft-v1/sft_validation.jsonl \
        data/reason-code-sft-v1/sft_repair_validation.jsonl \
  --output artifacts/reason-code-sft-v1-contract-audit.summary.json
python scripts/create_reason_code_grpo_data.py
python scripts/create_reason_code_grpo_holdout.py
```

GRPO 训练必须显式传入：

```bash
--train data/reason-code-grpo-v1/train.jsonl \
--input-contract reason-code-v1 \
--reward-mode strict_shaped
```

`train_grpo.py` 在 `reason-code-v1` 下使用 `ReasonCodeRetailToolEnvironment`，其 `escalate_to_human.reason_code` schema 是必填枚举；历史 GRPO 默认仍使用原来的 `RetailToolEnvironment`，不会被改写。

## 成功门槛

进入 pilot 前，两个匹配 SFT seed 必须分别满足：严格成功至少 `108/120`，目标订单检查
率 `120/120`，政策合规率 `120/120`。这是继续做 RL 的阻断门槛，不是事后挑选模型
的标准。

只有同时满足以下条件，才可以写“RL 增益得到支持”：

1. 两个 GRPO seed 的严格成功率都高于匹配 SFT；
2. 配对 gained/lost 方向一致，且不是只由单一任务族或单一订单位置贡献；
3. 目标订单检查率和政策合规率达到预先固定的门槛；
4. strict-v3 理由码缺失、错配和退货工具重复调用不再是主要失败模式；
5. 所有 rollout 可重放，数据哈希、输入契约、奖励模式和解码设置一致。

任一条件失败，就报告“契约修复或 RL 探索未形成稳定增益”，不挑 checkpoint、不只报告 shaped reward、不删除 strict-v3。

## 已完成的基线门槛检查

2026-10-29，两个 reason-code-v1 SFT adapter 在上文冻结的新 holdout 上完成全量
120 条评测。两次评测使用相同任务哈希
`c50ce7692d3439de72b4eae64f71c9f1de118c1fc93fe49181bb831242db77c0`、
`strict-v3-reason-code`、`reason-code-v1`、`canonical-v4`、greedy 解码和
`shaped` 评测奖励。按预注册规则逐 seed 核验：

| seed | 严格成功 | 目标订单已检查 | 政策合规 | 终态完成 | 结果 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 45 | 73/120 (60.8%) | 96/120 (80.0%) | 81/120 (67.5%) | 102/120 (85.0%) | 阻断 |
| 46 | 76/120 (63.3%) | 103/120 (85.8%) | 81/120 (67.5%) | 76/120 (63.3%) | 阻断 |

失败并非只差一个边缘阈值：seed45 距最低严格成功线差 35 条、目标检查差
24 条、合规差 39 条；seed46 分别差 32、17、39 条。按业务族汇总，seed45
的 eligible/expired 严格成功为 42/60、31/60，目标检查为 42/60、54/60；
seed46 严格成功为 44/60、32/60，目标检查为 44/60、59/60。合规数分别为
seed45 的 48/60、33/60 和 seed46 的 49/60、32/60。两 seed 的严重缺口都覆盖
目标订单检查和策略合规，不能靠启动 GRPO 来“补”一个尚未成立的 SFT baseline。

汇总评测记录计划保存为
`artifacts/reason-code-grpo-v1-sft-seed45-holdout.summary.json` 和
`artifacts/reason-code-grpo-v1-sft-seed46-holdout.summary.json`。本地 gate 汇总为
`artifacts/reason-code-grpo-v1-sft-gate.summary.json`。独立重放各核验 120/120 条，
均与原始分数一致，记录在 `artifacts/reason-code-grpo-v1-sft-seed45-holdout-replay.summary.json`
和 `artifacts/reason-code-grpo-v1-sft-seed46-holdout-replay.summary.json`。

按任务中 `list_orders` 的真实排序位置和退货状态分层如下。每格 30 条，指标顺序为
“严格成功 / 目标订单已检查 / 政策合规”：

| 分层 | seed45 | seed46 |
| --- | ---: | ---: |
| 期限内退货，目标位置 1 | 25 / 25 / 25 | 25 / 25 / 25 |
| 期限内退货，目标位置 2 | 17 / 17 / 23 | 19 / 19 / 24 |
| 过期退货，目标位置 1 | 21 / 29 / 21 | 17 / 29 / 17 |
| 过期退货，目标位置 2 | 10 / 25 / 12 | 15 / 30 / 15 |

过期退货位置 2 是 seed45 最弱单元；两个 seed 在该单元都只有一半或更低的严格成功。
位置 2 的期限内退货也持续低于位置 1。过期任务中部分轨迹达成终态却违反策略，
说明仅优化终态或 shaped reward 不足以解决问题。两 seed 的逐任务严格成功配对为：
共同失败 37、共同成功 66、仅 seed45 成功 7、仅 seed46 成功 10；seed46 净多 3 条，
不足以改变两个 seed 均远低于门槛的结论。按违规 episode 计数，理由码错配为 12/10，
对已关闭退货重复请求为 28/28，step-limit 为 12/39（seed45/seed46）。这些是含该违规
的 episode 数，不是重复工具调用总次数。

确认集结果现已被用于分层失败分析，之后不得再称为盲测，也不得据此选择 checkpoint、
改训练数据或调解码参数。当前实验按预注册门槛阻断，不开展 pilot 或 GRPO 训练。若继续
修订 SFT，必须另立协议，并重新冻结一份完全未参与开发决策的确认集。

## 当前阻断

历史 reason-code SFT 确认集 seed45 为 `91/120`、seed46 为 `112/120`；seed45 未达到门槛。新 reason-code-grpo-v1 holdout 上两个 SFT seed 又分别只有 `73/120` 和 `76/120`，并且检查/合规门槛均失败。因此该协议明确不启动 GRPO。若未来重新修复 SFT，需另立版本和确认集；不能把本次 holdout 用作再训练或选模型依据。
