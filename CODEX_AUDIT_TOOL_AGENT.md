# Tool-Agent 独立代码审计

审计日期：2026-10-31
审计范围：任务生成、Prompt、SQLite 环境、工具执行、终态判定、Reward、SFT、GRPO、模型评测、数据审计与现有实验报告。
审计原则：只审查，不修改代码、数据或评分标准；不启动 GPU 训练；不以专家轨迹回放代替模型评测。

## 1. 结论摘要

项目的主链路是完整的：任务生成后，Prompt 只暴露可观察实体；Agent 通过工具逐步取得 ID；工具在内存 SQLite 中执行状态转移；严格成功同时要求目标订单被检查、无策略违规、业务终态正确。`strict-v3-reason-code` 确实在升级类任务中参与运行时校验和终态评分，未发现“reason-code 只写在文档里”的情况。

本次没有确认以下严重错误：错误工具调用仍获得严格成功、Return 30 天边界前后相反、GRPO 完全没有调用训练器、训练/确认集直接复用相同实体。CPU 测试和静态检查均通过。

但有三项需要明确：

1. 模型评测固定实例化 `RetailToolEnvironment`，GRPO 在 reason-code 合约下实例化 `ReasonCodeRetailToolEnvironment`。两者当前靠适配器得到相近 schema 和评分行为，但不是同一条环境构造路径。
2. 任务审计的成功重放证明的是专家计划与环境、评分器一致，不是模型能力；现有快捷方式审计只覆盖 no-op 和一个硬编码直接修改尝试。
3. GRPO 代码链路包含可训练 LoRA、环境工厂和 `trainer.train()`，但仓库没有自动检查参数差值、非零梯度或每批 reward/advantage 的连通性。现有结果只能证明训练流程被调用并产出 checkpoint，不能单靠代码证明“发生了有效策略改进”。

## 2. 项目架构图

```mermaid
flowchart TB
  subgraph OFFLINE[离线数据与审计层]
    G[generator.py<br/>split seed + 5 families<br/>AgentTask / hidden goal]
    X[expert.py<br/>expert replay + SFT/GRPO rows]
    A[audit.py<br/>entity isolation<br/>expert replay + shortcut controls]
    G --> X
    G --> A
  end

  subgraph TRAIN[训练层]
    S[train_sft.py<br/>LoRA SFT]
    R[train_grpo.py<br/>GRPOTrainer<br/>environment_factory]
    X --> S --> R
  end

  subgraph EVAL[模型评测层]
    P[evaluate_model.py<br/>base model + adapter]
    T[transformers_policy.py<br/>chat template + tool-call parser]
    O[rollout.py<br/>multi-turn dispatch loop]
    P --> T --> O
  end

  subgraph ENV[可执行环境层]
    E[RetailToolEnvironment<br/>or ReasonCodeRetailToolEnvironment]
    DB[(SQLite :memory:<br/>business state + trace)]
    W[tool methods<br/>lookup / inspect / mutate / escalate]
    Q[reward_report<br/>strict success + policy compliance<br/>terminal goal + shaped reward]
    E --> DB
    E --> W
    W --> DB
    DB --> Q
  end

  R -. rollout environment .-> E
  G -. frozen split tasks .-> P
  O --> E
  Q --> Z[JSONL traces<br/>summary + manifest]
```

图中的实线是数据/调用流，虚线表示 GRPO Trainer 通过 environment factory 使用同一类环境。`audit.py` 位于离线证据层，不是模型成功率评测。

### Tool-Agent 单个 episode 的状态与评分闭环

```mermaid
flowchart LR
  U[自然语言请求<br/>邮箱 + 商品名 + 业务意图]
  L[lookup_user]
  O[list_orders]
  I[get_order<br/>target inspected]
  M[业务 mutation<br/>cancel / replace / return]
  F[issue_refund<br/>or escalate]
  V{每次调用是否违反策略?}
  D{终态是否满足 goal?}
  S[strict success]
  N[violation / failed episode]

  U --> L --> O --> I --> M --> F --> V
  V -- 是 --> N
  V -- 否 --> D
  D -- 是 --> S
  D -- 否 --> N
  I -. observed IDs / order state .-> M
  F -. SQLite transaction .-> D
```

严格成功不是模型的自报结果，而是 `environment.py:_goal_satisfied` 对 trace、目标订单 inspection 和 SQLite 终态的联合判定。

### 数据与信任边界

| 内容 | 模型是否可见 | 使用阶段 | 审计要求 |
|---|---:|---|---|
| system rules、用户请求、tool schema、tool result、对话历史 | 是 | SFT / GRPO / 评测 | 三条路径必须使用同一 input contract |
| `initial_state_json`、`goal_json`、`optimal_steps` | 否 | 环境 reset 与评分 | 端到端测试保证不会拼入模型 Prompt |
| SQLite 完整状态 | 否；只能经工具局部观察 | rollout | 未观察 ID 不得用于写操作 |
| expert plan | 仅 SFT supervision 使用 | 离线数据构造 | expert replay 不能记作模型成功 |
| reward、violation、strict success | reward 可供 GRPO，详细隐藏状态不可见 | 训练与评测 | shaped reward 与 strict metric 分开报告 |
| confirmation task IDs/hash | 否 | 最终确认 | 评测前冻结，不参与 checkpoint 或 prompt 选择 |

## 3. 完整执行流程

### 3.1 任务生成

- `src/toolrl/generator.py:51` 的 `generate_tasks` 使用 split seed 生成任务，按索引轮换 5 个 family。
- `src/toolrl/generator.py:69` 的 `_make_task` 生成用户、商品、两个订单、自然语言请求、隐藏 goal 和专家 plan。默认目标订单排在前面，后续 position-balanced 数据脚本负责改变位置分布。
- `src/toolrl/generator.py:191` 的 `_goal_and_plan` 把业务目标编码为取消退款、换货退款、退货退款或升级，并生成专家工具序列。
- split 使用不同前缀和 ID offset；`src/toolrl/audit.py:14` 的 `audit_tasks` 再检查 task ID、实体 token 重叠、隐藏数字 ID 暴露和重复。

### 3.2 Agent 实际收到的 Prompt

- 系统业务规则定义在 `src/toolrl/prompts.py:3`，reason-code 的附加规则定义在 `src/toolrl/prompts.py:16`。
- `src/toolrl/prompts.py:42` 的 `conversation_prompt` 根据 input contract 拼出 system + user messages。
- 用户 Prompt 包含邮箱、商品名和业务请求，不直接包含内部 user/order/product ID。ID 必须通过 `lookup_user -> list_orders -> get_order` 取得。
- GRPO row 同时保存 `initial_state_json`、`goal_json` 等环境字段（`src/toolrl/expert.py:215`），但本仓库构造的模型 Prompt 是单独的 messages 字段；未发现本地代码把 `goal_json` 拼入用户 Prompt。

### 3.3 工具调用与状态变化

- `src/toolrl/rollout.py:73` 的 `run_episode` 负责模型评测的多轮循环：模型输出 tool call，schema 适配器分派到环境方法，工具结果追加为 tool message。
- 未知工具、非对象参数以及 `TypeError`/`ValueError` 会在 `src/toolrl/rollout.py:107` 之后记录为失败轨迹，而不是静默忽略。
- `src/toolrl/environment.py:36` 的 `RetailToolEnvironment` 每个 episode 创建独立内存 SQLite，并在 `reset`（第 52 行）加载初始状态和隐藏 goal。
- 读取权限逐级开放：`lookup_user`（第 85 行）、`list_orders`（第 107 行）、`get_order`（第 139 行）。写操作要求目标 ID 已被观察或检查。
- `cancel_order`（第 242 行）、`replace_order_item`（第 276 行）、`request_return`（第 361 行）、`issue_refund`（第 420 行）直接执行数据库事务并把成功/失败写入 trace。
- `escalate_to_human`（第 466 行）在 strict-v3 下校验 expected reason-code；`ReasonCodeRetailToolEnvironment.escalate_to_human`（第 881 行）还通过函数签名把 reason-code 限制为两个枚举值。

### 3.4 最终成功与 Reward

- `src/toolrl/environment.py:507` 的 `reward_report` 同时报告严格成功、策略合规、目标订单检查、终态完成、进度和 shaped reward。
- `src/toolrl/environment.py:711` 的 `_goal_satisfied` 要求：没有任何 violation、目标订单被 `get_order` 检查、业务终态满足。
- `src/toolrl/environment.py:720` 的 `_terminal_goal_satisfied` 对不同 family 检查数据库终态：订单状态、换货行项目、return 记录、pending refund、退款金额/支付方式或 escalation 数量。
- `src/toolrl/environment.py:779` 的 `_expected_escalation_reason_code` 把 shipped 映射到 `shipped_order_cannot_cancel`，把 delivered 且超过 30 天映射到 `return_window_expired`。
- headline 指标应使用严格 success/policy compliance。`shaped` 和 `strict_shaped` 是训练信号，可能在未完全成功时给部分奖励，不能替代严格成功率。

### 3.5 SFT、GRPO 与评测

- `scripts/train_sft.py` 加载 JSONL、应用 chat template、构建 LoRA/SFTTrainer，并在第 125 行调用 `trainer.train()`；manifest 记录数据 hash、seed、优化步数与库版本。
- `scripts/train_grpo.py:83` 用 `is_trainable=True` 加载 SFT LoRA；第 112 行构建 `GRPOTrainer`；第 117 行根据 input contract 选择环境类；第 123 行执行训练并保存 adapter 和状态。
- `scripts/evaluate_model.py:80` 加载 adapter，随后通过 `run_episode` 在冻结任务逐例评测并写 JSONL/summary。
- 专家轨迹由 `src/toolrl/expert.py:29` 的 `replay_expert` 直接按 plan 执行；它是环境/评分器合同测试，不经过语言模型。

## 4. 重点审计结论

### 4.1 strict-v3 reason-code 是否真正参与评分

**结论：确认参与，但只应影响需要升级的任务。**

运行时，`src/toolrl/environment.py:484` 在 strict-v3 下比较传入 code 与 `_expected_escalation_reason_code`；不匹配会产生 policy error。终态又要求无 violation、目标订单已检查且 escalation 状态正确。input contract 还在 `src/toolrl/rollout.py:54` 或 reason-code 子类签名中把该字段设为必填枚举。

非升级任务没有 expected reason-code，因而不应被该规则额外处罚；这与业务设计一致。

### 4.2 错误工具调用是否可能被判成功

**结论：未发现可直接获得严格成功的路径。**

失败调用通过 `_record_external_failure` 或 `_policy_error` 写入 violation；`_goal_satisfied` 首先拒绝任何 violation。因此“先错误调用，再完成正确终态”仍不会得到 strict success。错误的退款金额、支付方式、订单状态、未检查订单、未检查库存等也有独立约束。

注意：部分 shaped reward 仍可能为正，这是训练 shaping，不是 strict success。报告和简历不得把 shaped reward 上升等同于业务成功率上升。

### 4.3 Return 分支

**结论：边界实现内部一致，没有确认 off-by-one。**

`src/toolrl/environment.py:391` 规定 `days_since_delivery > 30` 才关闭窗口，所以第 30 天仍可退、第 31 天起不可退；`_expected_escalation_reason_code` 使用相同的 `> 30`。有效退货还要求 delivered、整行数量、目标订单已检查、无重复 return，随后退款必须精确匹配。

已知的 Return 失败更像模型没有稳定识别边界/reason-code，而非评分器把过期退货判成功。仍建议新增 29/30/31 天和重复退货的参数化测试，以防未来改动破坏一致性。

### 4.4 数据泄漏与策略捷径

**确认已经做的防护：** split 使用不同前缀/offset；审计检查 task ID 和实体 token 跨 split 重叠；隐藏数字 ID 不得出现在 Prompt；确认集脚本先冻结 hash 再评测；position-balanced 数据显式控制目标订单位置。

**尚未完全证明的部分：** `audit_tasks` 的实体集合主要来自 ID、邮箱和商品 token，不能排除同构模板、相似显示名称或相同业务骨架带来的语义捷径。shortcut control 只覆盖 no-op 与一个利用隐藏 goal 的直接调用，不是通用对抗搜索。

因此可以说“通过当前定义的实体隔离和快捷方式审计”，不能说“已证明不存在任何数据泄漏或 reward hacking”。

### 4.5 GRPO 链路是否连通

**代码层面确认：** 可训练 LoRA 被加载；`GRPOTrainer` 接收 dataset、tokenizer、环境工厂；环境返回 reward；`trainer.train()`、save_model 和 save_state 均存在。seed 被写入 `GRPOConfig` 和 manifest。

**证据边界：** 代码没有自动断言训练前后至少一个 adapter 权重发生变化，也没有把每批 reward、group variance、advantage、KL、梯度范数统一写入可审计产物。现有 checkpoint 和训练日志说明流程运行过，但无法仅靠静态代码证明每次运行都产生有效非零 policy update。

现有预注册对照已经给出正确的实验结论：最终双 seed GRPO 没有稳定超过匹配 SFT，应保留为负结果，不应通过改变评价标准包装为增益。

### 4.6 多 seed 是否真正不同

数据生成 seed、SFT Trainer seed 和 GRPOConfig seed 均由参数传入并记录。现有 seed45/46 的 adapter 路径、manifest 和结果文件分开，代码上不是简单重命名同一输出。

更强的复现证据应同时保存：训练前 adapter hash、训练后 adapter hash、实际 sampler seed、首批 rollout task IDs、首批生成文本 hash。当前仓库尚未形成这组自动证明。

### 4.7 专家回放与模型能力

`audit_tasks -> replay_expert` 执行的是任务自带 plan，不加载模型。其通过仅证明任务可解、环境状态转移与评分标准一致。现有项目文档总体把它称为 expert replay/audit，没有把 480/980 条专家成功直接写成模型成功率；后续任何对外材料都应继续保持这种区分。

### 4.8 原始审计问题处置矩阵

状态含义：**通过**表示代码、测试和产物共同支持；**有条件通过**表示主链成立但证据范围有限；**未证实**表示不能从当前证据推出该结论。

| 审计问题 | 状态 | 直接证据 | 仍然缺少什么 |
|---|---|---|---|
| 任务如何生成，是否直接泄露隐藏 ID | 有条件通过 | `generator.py:generate_tasks/_make_task`；`audit.py:audit_tasks` | Prompt/模板语义近重复审计、显示名称覆盖 |
| Agent 收到的 Prompt 是否与协议一致 | 有条件通过 | `prompts.py:conversation_prompt`；prompt/schema 单测 | 捕获真实 TRL batch，证明环境列不进入模型 tokens |
| 工具是否正确改变 SQLite 状态 | 通过 | `environment.py` 工具事务；environment tests | 随机动作序列的 property-based invariant |
| 终态成功是否符合业务规则 | 通过 | `_goal_satisfied`、`_terminal_goal_satisfied`、`_refund_matches` | 更完整的对抗轨迹集合 |
| 错误轨迹能否被判 strict success | 有条件通过 | violation 会阻断 `_goal_satisfied`；unknown-tool tests | 所有错误组合无法穷举，目前只证明已覆盖类别 |
| strict-v3 reason-code 是否参与评分 | 通过 | `escalate_to_human` 与 `_expected_escalation_reason_code`；reason-code tests | train/eval 环境工厂统一 |
| Return 分支是否有边界误判 | 有条件通过 | `request_return` 与 expected code 都使用 `> 30` | 29/30/31 天、重复 return 参数化测试 |
| GRPO rollout/reward/update 是否连通 | 有条件通过 | trainable PEFT、`GRPOTrainer`、environment factory、`trainer.train()` | 权重差值、非零梯度、reward variance/advantage 产物 |
| 多 seed 是否真的不同 | 有条件通过 | seed 参数、独立路径和 manifest | sampler 首批任务/输出 hash、adapter before/after hash |
| expert replay 是否等于模型评测 | 通过：明确不等于 | `audit.py -> expert.py:replay_expert` 不加载模型 | README/简历持续保持术语区分 |

### 4.9 证据强度

| 等级 | 定义 | 本报告中的例子 |
|---|---|---|
| 高 | 静态代码、针对性单测和保存产物相互印证 | strict-v3 校验、严格成功依赖终态、Return `>30` 规则 |
| 中 | 代码路径明确，只有部分测试或运行产物 | 多 seed 隔离、GRPO Trainer 调用、实体级 split 隔离 |
| 待验证 | 需要新测试或训练日志才能判断 | 非零 policy update、TRL 隐藏列隔离、所有 reward hacking 路径 |

## 5. 已确认的问题

| 严重度 | 问题 | 证据 | 影响 |
|---|---|---|---|
| P1 | 模型评测与 reason-code GRPO 使用不同环境类 | `src/toolrl/rollout.py:82` 固定 `RetailToolEnvironment`；`scripts/train_grpo.py:117` 可选 `ReasonCodeRetailToolEnvironment` | 当前靠 schema adapter 和基类校验维持一致，未来任一类变化时容易产生 train/eval contract drift |
| P1 | 缺少 GRPO 参数更新与 reward/advantage 连通性的自动审计 | `scripts/train_grpo.py:83-126` 有训练调用和保存，但无 before/after 参数差值、非零梯度或 batch reward 断言 | 无法仅凭产物存在证明每次训练产生有效策略更新 |
| P2 | shortcut 审计覆盖面有限 | `src/toolrl/audit.py:51-60` 只做 no-op 和 `_attempt_shortcut`；实现位于第 87 行 | 能发现已知捷径，不能支持“不存在其他捷径”的强结论 |
| P2 | 专家回放容易被非技术读者误解 | `src/toolrl/audit.py:42-60` 调用 `src/toolrl/expert.py:29` | 若 README/简历不明确注明 expert，会把环境合同测试误认为模型评测 |
| P2 | shaped reward 与严格目标不是同一指标 | `src/toolrl/environment.py:507-573` | RL 可优化部分进度但严格成功不升；必须同时报告 strict success、违规率和 reward |

## 6. 潜在问题（尚未确认）

1. `src/toolrl/expert.py:215` 的 GRPO row 保存隐藏 `goal_json`。本地 Prompt 构造没有使用它，但需要结合锁定的 TRL 版本确认额外 dataset column 只传给 environment factory，不会进入模型模板。
2. 数据隔离是实体级和精确 token 级，尚无近重复 Prompt、业务模板或结构相似度审计；可能仍有模板记忆，不等于已发生泄漏。
3. strict-shaped 的部分奖励可能形成“检查正确订单但不完成业务”的局部最优；现有负结果与大量低方差 reward group 相符，但尚不能仅凭静态代码确定根因。
4. `run_episode` 只捕获工具调用中的 `TypeError`/`ValueError`；其他异常会中断评测。它会暴露基础设施问题而不是误判成功，但会影响批量评测鲁棒性。

## 7. 测试覆盖情况

本次运行：

```text
python -m pytest -q   # 通过
python -m ruff check .  # 通过
```

现有测试覆盖生成器、任务审计、环境状态转移、评分、reason-code、rollout、数据合同和训练脚本的轻量合同检查。主要缺口：

- train/eval 环境类等价性测试；
- 29/30/31 天 Return 参数化边界和重复退货属性测试；
- 随机错误工具序列的 property-based invariant 测试；
- GRPO 单个微型 batch 的权重变化、非零 reward variance、非零 advantage 与梯度检查；
- goal_json 不进入模型 Prompt 的端到端测试；
- 近重复/模板级跨 split 泄漏检查。

## 8. 可复现性评价

**评价：中上，实验口径较清楚，但训练有效性证据仍可增强。**

优点：seed、数据 hash、模型/adapter 路径、训练参数和库版本进入 manifest；冻结确认集有独立 hash；评测逐例保存 trace；预注册 gate 和停止规则明确。

不足：大模型基座通常以本地路径记录，缺少不可变 revision/文件 hash；GRPO 缺少训练前后权重 hash 和 batch 级优化证据；部分历史实验经历过依赖兼容修复，需要以 lock file 和正式复现命令为准。

## 9. 修复建议（不在本次审计中执行）

1. **P1：统一环境工厂。** 让 SFT schema、模型评测和 GRPO 都调用同一个 `make_environment(input_contract)`，并增加等价性回归测试。
2. **P1：增加 GRPO 微型连通性审计。** 固定 2-4 个任务跑 1 个 optimizer step，记录训练前后 adapter hash、reward group、advantage、KL、梯度范数；只验证链路，不把 smoke test 当效果实验。
3. **P1：固定并锁定 TRL 数据列合同。** 测试模型 messages 中不含 `goal_json`、`initial_state_json` 或目标 ID。
4. **P2：扩充对抗审计。** 枚举错误订单、错误金额、错误 reason-code、重复 refund/return、越权 ID、29/30/31 天边界和先错后对轨迹，断言 strict success 必为 false。
5. **P2：补语义泄漏审计。** 对 Prompt 归一化、业务模板、显示名称和状态组合做跨 split 近重复检查。
6. **P2：统一结果口径。** 每个模型只在同一冻结集报告 strict success、policy compliance、target inspection、无效调用率、reward 均值/方差；expert replay 单列为环境审计。

### 修复验收标准

| 修复项 | 最低验收标准 | 失败条件 |
|---|---|---|
| 统一环境工厂 | SFT schema、模型评测和 GRPO 都调用同一 factory；同一 strict-v3 task 在两条路径得到相同 schema、trace 和 reward | 仍有路径直接 `RetailToolEnvironment()` 或 schema 不一致 |
| GRPO 连通性 smoke test | 固定微型数据跑 1 个 optimizer step；至少一个 LoRA tensor hash 改变；记录非零 gradient norm、reward group 和 advantage | 只有 checkpoint 目录，或所有 group 同分且参数未改变 |
| 隐藏列隔离 | 捕获 tokenizer 输入并断言不包含 `goal_json`、`initial_state_json`、隐藏 ID | 任一隐藏字段出现在模型 tokens/messages |
| Return 对抗测试 | 29/30 天成功、31 天拒绝；错误 code、错误订单、重复 return、先错后对均 strict-fail | 任一违规轨迹获得 strict success |
| 语义泄漏审计 | 输出跨 split exact/normalized/near-duplicate 三类计数和例子；超阈值时 CI 阻断 | 只检查数字 ID 或发现重叠仍继续 release |
| 结果口径 | expert、SFT、GRPO 分表；同一 task hash、协议和 decoder 才做配对比较 | 混用确认集、协议或把 shaped reward 写成成功率 |

### 进入下一轮 GRPO 的门槛

只有同时满足以下条件才建议重新训练：环境工厂一致、SFT 在全新冻结集通过预注册 target-inspection/policy gate、Return 29/30/31 对抗测试通过、GRPO smoke test 确认非零更新。否则继续加训练 seed 只能增加成本，不能解决证据链缺口。

## 10. 对外可复核表述

项目已经证明：能够构建可执行、可回放、有严格终态约束的 Tool-Agent 环境，并通过位置探针和 reason-code 失败分析发现策略捷径。项目尚未证明：GRPO 稳定优于匹配 SFT，也未证明环境不存在任何未覆盖的 reward hacking。最可信的定位是“可验证 Tool-Agent 后训练与策略泛化诊断”，而不是“已取得 Agentic RL 增益”。
