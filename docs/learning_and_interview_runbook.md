# 学习与面试 Runbook

目标不是背命令，而是能从任务定义一路解释到结果可信度。

## 学习顺序

1. src/toolrl/schemas.py：理解 AgentTask 的 prompt、state、goal 和 expert plan。
2. src/toolrl/environment.py：理解 SQLite 状态、工具前置条件、违规记录和终态奖励。
3. src/toolrl/expert.py：理解专家如何重放任务，以及 SFT 样本如何从轨迹生成。
4. src/toolrl/rollout.py：理解模型如何生成工具调用、接收工具结果并继续循环。
5. src/toolrl/metrics.py 与 scripts/audit_rollouts.py：理解严格成功、终态完成、合规和轨迹重放。
6. scripts/train_sft.py：理解 LoRA、assistant-only loss、mask 和多 seed。
7. scripts/train_grpo.py：理解 GRPO 的训练行、环境工厂、组内奖励和 manifest。
8. 两份 reason-code 协议：理解为什么先修 SFT 契约，再决定是否进入 RL。

## 必须会解释的三个数字

- v1 新 holdout：seed45 为 73/120，seed46 为 76/120，进入 RL 的前置门槛失败。
- 两组 rollout：各 120/120 条独立重放一致，说明结果不是汇总脚本算错。
- v2 mask audit：900 条训练样本，prompt、token、schema 和截断错误均为 0。

## 3 分钟项目叙述

我构建了一个带 SQLite 状态的零售 Tool-Agent 环境，模型需要通过工具完成取消、换货和退货。成功不是文本相似度，而是数据库终态、目标订单检查、工具顺序和业务策略共同决定。最初模型在订单位置上出现捷径，随后在 strict-v3 评测中暴露理由码和过期退货重复调用问题。多 seed SFT 与 GRPO 对照没有证明稳定 RL 增益，所以我设置了进入 GRPO 的阻断门槛。进一步的轨迹审计发现，专家标签直接使用隐藏目标订单 ID，没有示范可见候选搜索，于是新增 reason-code-v2，改为按 list_orders 顺序检查候选订单。当前先验证这个监督修复，不把未完成的云端结果包装成收益。

## 面试追问

**为什么不用成功率直接判断？**

模型可能检查错误订单或违反退货策略，但终态碰巧正确。因此同时报告 strict success、target inspection、policy compliance 和 terminal completion，并重放每条轨迹。

**为什么 RL 没有带来提升？**

当前环境确定性强、合法路径少，且 SFT baseline 仍存在可观测性和契约问题。GRPO 不能替代错误的监督标签；baseline 未过门槛时继续调 RL 会混淆原因。

**这算不算 RL 项目？**

算。项目实现了状态环境、奖励、GRPO 训练入口、多 seed 对照和严格评测；结论是当前任务和配方没有显示稳定 RL 增益，而不是声称 RL 理论上无效。
