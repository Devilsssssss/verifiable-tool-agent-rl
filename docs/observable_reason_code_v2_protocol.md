# observable-reason-code-v2 SFT 对照协议

状态（2026-11-23 核验）：v2 数据、冻结确认集和云端真实 mask 审计均已完成。seed45 SFT 已完成；云端 manifest 记录 900 个训练视图、1 epoch、113 个 optimizer steps，且四份训练/验证数据的 SHA-256 与冻结数据一致。seed46 尚无输出目录或训练日志；两个 seed 的冻结确认集评测均未完成。核验时两张云端 GPU 正由其他任务高负载使用，因此未启动 seed46 或评测。该协议是针对 SFT 数据可观测性缺口的监督对照，不是 RL 结果。

## 为什么需要 v2

reason-code-v1 的专家轨迹虽然补齐了 `reason_code`，但 `get_order` 仍直接使用任务内部的目标订单 ID。模型在 `list_orders` 看到的是候选订单元数据，训练标签却跳过了“逐个检查候选订单并按商品名匹配”的过程。位置 2/过期退货失败因此不能只归因于奖励或 GRPO。

v2 固定同一业务环境、strict-v3 评分和 300/60 任务规模，只改变两点：

- 输入契约 `reason-code-v2` 明确禁止从隐藏任务结构或列表位置猜订单 ID；
- 专家轨迹按 `list_orders` 返回顺序调用 `get_order`，直到检查到目标订单，再执行退款或升级。

`scripts/create_reason_code_sft_data.py --input-contract reason-code-v2 --observable-order-search` 会拒绝不匹配的开关组合，并审计每条轨迹的候选检查序列。v1 数据和结果不被覆盖。

## 训练前审计

云端 v2 数据摘要：

- 训练 300 条任务、900 个视图；验证 60 条任务、120 个视图；
- 可观测搜索专家重放 360/360 条训练视图对应任务、60/60 条验证任务通过；
- 新确认集 120 条，期限内/过期各 60，目标位置 1/2 各 60；实体与既有训练、验证、测试和 v1 holdout 无重叠；专家 strict-v3 成功 120/120；
- 训练前契约审计和真实 TRL mask 审计均通过。mask 审计 900 条样本中：空监督、未屏蔽 prompt、token/schema/推理前缀不一致、截断均为 0。

确认集由 `scripts/create_observable_reason_code_holdout.py` 使用 seed `20261113`、ID offset `80000000` 冻结，摘要为 `artifacts/observable-reason-code-v2-confirmation-audit.summary.json`。在任何候选 adapter 评测前冻结，禁止用结果返调。

## 固定训练与门槛

seed45/46 使用相同 Qwen3-1.7B、900 训练视图、1 epoch、学习率 `2e-4`、batch 1、梯度累积 8、max length 4096、LoRA 配置和 `canonical-v4`。仅替换 seed 与输出目录。

评测必须使用新 v2 确认集、`strict-v3-reason-code`、`reason-code-v2`、temperature 0，并保存逐条 rollout；之后运行 `scripts/audit_rollouts.py` 重放。沿用进入 RL 的阻断门槛：每个 seed 严格成功至少 108/120，目标订单检查 120/120，政策合规 120/120。任一 seed 不过，停止该协议的 GRPO，不把 shaped reward 或终态完成替代严格成功。

即使 v2 SFT 通过，也只能说明“可观测监督契约”改善了基线；只有另立 GRPO 协议、匹配 SFT、全新确认集和双 seed 配对均满足预注册条件，才可讨论 RL 增益。

## 云端命令

```bash
cd /data/qianketong/projects/verifiable-tool-agent-rl/observable-reason-code-v2-20261030
PYTHON=/data/qianketong/projects/verifiable-tool-agent-rl/.venv/bin/python

$PYTHON scripts/train_sft.py \
  --model-id /data/qianketong/projects/verifiable-tool-agent-rl/models/Qwen3-1.7B \
  --train data/observable-reason-code-v2/sft_train.jsonl \
  --train-extra data/observable-reason-code-v2/sft_repair_lookup_train.jsonl \
  --validation data/observable-reason-code-v2/sft_validation.jsonl \
  --validation-extra data/observable-reason-code-v2/sft_repair_validation.jsonl \
  --output-dir outputs/qwen3-1.7b-observable-reason-code-v2-seed45 \
  --epochs 1 --learning-rate 2e-4 --max-length 4096 --batch-size 1 \
  --gradient-accumulation 8 --seed 45 --input-contract reason-code-v2
```

seed46 仅替换 seed 和 output-dir。当前云端 seed45 已存在完整 manifest，不应重跑；后续在 GPU 空闲时只补 seed46。两个 seed 均完成后，先核验 manifest 和 mask，再在冻结确认集上评测；未通过门槛不得启动 GRPO。

服务器恢复后的只读核验顺序见 [服务器恢复 Runbook](server_recovery_runbook.md)；项目学习和面试讲解见 [学习与面试 Runbook](learning_and_interview_runbook.md)。
