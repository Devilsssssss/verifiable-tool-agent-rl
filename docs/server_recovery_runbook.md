# 服务器恢复 Runbook

这份 runbook 用于云端暂时断连后的恢复。它不包含账号密码，也不自动删除、停止或覆盖任何作业。2026-11-24 已完成恢复：先确认此前占满 GPU 的 `qtcls` 进程不属于本项目，待两卡空闲后仅补跑 seed46；随后完成双 seed 确认集评测、轨迹重放和门槛分析。seed45/46 均未过门槛，因此不启动 GRPO。

## 1. 先检查，不要重跑

恢复 SSH 后进入隔离目录，并运行只读检查器：

    cd /data/qianketong/projects/verifiable-tool-agent-rl/observable-reason-code-v2-20261030
    PYTHON=/data/qianketong/projects/verifiable-tool-agent-rl/.venv/bin/python
    $PYTHON scripts/check_observable_reason_code_v2.py --root . --seed 45 46

同时查看 GPU、进程和日志：

    nvidia-smi
    ps -eo pid,etime,cmd | grep '[o]bservable-reason-code-v2'
    tail -50 logs/observable-reason-code-v2-seed45-train.log
    tail -50 logs/observable-reason-code-v2-seed46-train.log

判断规则：

- 有训练进程：只观察，不启动第二个相同 seed；
- 有 training_manifest.json 且字段、数据哈希检查通过：训练完成，可以进入评测；
- 没有 manifest 且日志以异常结束：先保存日志和目录列表，再决定是否重训；
- seed45 完成、seed46 不存在：不要重跑 seed45；确认 GPU 空闲后只启动 seed46；
- 两个 manifest 都存在：不要重训，直接做确认集评测。

## 2. 评测前检查

训练前真实 mask 审计已经覆盖 900 个训练样本并全部通过。每个最终 adapter 还必须存在完整 training_manifest.json，其数据哈希、输入契约、训练预算和依赖版本必须与协议一致。

## 3. 只在两个 SFT 都完成后评测

确认集为 data/observable-reason-code-v2/confirmation/tasks_test.jsonl。评测固定使用 strict-v3-reason-code、reason-code-v2、canonical-v4、temperature 0、max new tokens 256。每个 seed 保存 JSONL rollout 和 summary，之后运行 scripts/audit_rollouts.py 重放。

## 4. 决策门槛

每个 seed 都必须达到：strict success 至少 108/120、target order inspection 120/120、policy compliance 120/120。任何一个 seed 不通过，就停止该协议的 GRPO。

即使两个 seed 通过，也只能说明 v2 SFT 建立了合格 baseline；启动 GRPO 前仍需另立协议、匹配 SFT 和全新确认集。

## 5. 面试解释

当前证据已闭环：seed45/46 训练成功且数据哈希匹配；确认集严格成功为 `67/120`、`80/120`，两份轨迹均 `120/120` 重放一致。正确说法是“可观测监督对照仍未建立达到门槛的 SFT baseline，GRPO 按协议阻断”，而不是把 GPU 忙碌或断连当作实验结论。
