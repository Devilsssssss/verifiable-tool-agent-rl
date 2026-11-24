# 15 技术面试手册：50 个项目特定问题

本章不是通用概念题库。每道题都要求把答案落到本仓库的真实模块，并包含：参考答案、考察意图、代码位置和可能追问。回答时先给结论，再解释证据边界；不知道的第三方内部细节不要假装是本项目手写实现。

## A. 项目定位与架构

### Q1：这个项目解决什么问题？

- **参考答案**：它研究 LLM 如何在有状态零售环境中，通过多轮工具调用完成取消、换货、退货和人工升级。成功不是文本匹配，而是目标订单检查、零策略违规和 SQLite 终态共同满足。
- **考察意图**：能否用一句话讲清任务、方法和验证方式。
- **代码位置**：`src/toolrl/environment.py::RetailToolEnvironment`、`src/toolrl/rollout.py::run_episode`。
- **可能追问**：为什么自然语言答案不能作为成功依据？

### Q2：项目为什么使用 SQLite，而不是普通 Python 字典？

- **参考答案**：用户、订单、库存、退款和退货有关系型约束；SQLite 便于执行原子状态变更、查询终态和保存可审计记录。每个 episode 使用独立内存数据库，隔离成本低。
- **考察意图**：是否理解环境状态设计，而非只会调用模型。
- **代码位置**：`environment.py::reset`、`_create_schema`、`_load_state`。
- **可能追问**：并行 rollout 时如何隔离连接？

### Q3：完整执行链是什么？

- **参考答案**：生成器构造 AgentTask；Prompt/formatting 产生模型输入；Transformers policy 生成工具调用；rollout 调度环境工具；环境修改 SQLite 并记录轨迹；reward_report 判断终态、检查目标检查和违规；评测脚本汇总结果。
- **考察意图**：能否从任务一直追到指标。
- **代码位置**：`generator.py`、`prompts.py`、`transformers_policy.py`、`rollout.py`、`environment.py`。
- **可能追问**：哪一步最容易产生答案泄漏？

### Q4：项目有哪些任务家族？

- **参考答案**：processing 取消、shipped 取消阻断、更便宜换货、期限内退货、过期退货，共五类；后两类重点考察 30 天边界，两个阻断类考察人工升级 reason code。
- **考察意图**：是否真正读过任务生成器。
- **代码位置**：`src/toolrl/generator.py::FAMILIES`、`_target_status`、`_goal_and_plan`。
- **可能追问**：哪两个家族最终 goal 都是 escalate_unchanged？

### Q5：为什么项目不能被描述成“已成功证明 RL 增益”？

- **参考答案**：最终受控 GRPO 对照中，一个 seed 与匹配 SFT 持平，另一个略低，且关键目标检查/合规门槛未稳定通过。因此可信结论是 GRPO 增益未证实。
- **考察意图**：是否诚实处理负结果。
- **代码位置**：`docs/project_summary.md`、`docs/grpo_final_protocol.md`。
- **可能追问**：负结果对项目还有什么价值？

## B. 数据结构与任务生成

### Q6：AgentTask 为什么使用 frozen dataclass？

- **参考答案**：任务是实验样本，不应在训练或评测中被原地修改；frozen 能减少意外污染。但它不是深不可变，字段中的字典和列表仍需谨慎复制。
- **考察意图**：Python 工程基础和可复现意识。
- **代码位置**：`src/toolrl/schemas.py::AgentTask`。
- **可能追问**：如何实现真正的深不可变？

### Q7：AgentTask 中哪些字段不能直接给模型？

- **参考答案**：initial_state、goal、expert_plan 通常不能整体暴露；模型只应看到 prompt、工具 schema 和已执行工具返回。否则目标 ID、评分答案或正确轨迹会泄漏。
- **考察意图**：是否理解模型可见边界。
- **代码位置**：`schemas.py::AgentTask`、`prompts.py::conversation_prompt`、`expert.py::grpo_row`。
- **可能追问**：任务 JSON 同时包含这些字段是否本身就是泄漏？

### Q8：任务生成如何保证可重复？

- **参考答案**：`generate_tasks` 使用显式 seed、split 偏移和确定性家族轮换；同一版本、参数和 seed 应产生相同任务。测试会检查这种确定性。
- **考察意图**：能否区分“可重复”与“所有 seed 相同”。
- **代码位置**：`generator.py::generate_tasks`、`tests/test_generator.py`。
- **可能追问**：还需要记录哪些版本信息？

### Q9：为什么生成至少两个订单？

- **参考答案**：只有一个订单时，模型不需根据用户请求和订单内容选择目标；加入干扰订单才能检验搜索能力并暴露目标位置捷径。
- **考察意图**：是否理解任务难度来自选择而非格式。
- **代码位置**：`generator.py::_make_task`。
- **可能追问**：两个订单是否足以消除捷径？

### Q10：goal 与 expert_plan 有什么区别？

- **参考答案**：goal 定义允许多种正确路径共享的终态约束；expert_plan 是生成器给出的一条 oracle 工具序列，用于重放和监督。专家计划不是评分器，也不应被认为是唯一合法轨迹。
- **考察意图**：能否区分结果规范和示范轨迹。
- **代码位置**：`generator.py::_goal_and_plan`、`expert.py::replay_expert`。
- **可能追问**：怎样允许另一条更短的正确轨迹？

## C. 环境、工具与状态转移

### Q11：环境为什么同时维护数据库状态和观察集合？

- **参考答案**：数据库记录业务事实；observed/listed/inspected 集合记录 Agent 是否按合法顺序获得信息。严格成功要求目标被检查，避免模型拿隐藏 ID 直接修改数据库。
- **考察意图**：是否理解过程合规。
- **代码位置**：`environment.py::reset`、`lookup_user`、`list_orders`、`get_order`。
- **可能追问**：观察集合是否需要持久化到数据库？

### Q12：lookup_user、list_orders、get_order 为什么必须按顺序？

- **参考答案**：这是可观察搜索协议：先由邮箱得到用户，再列该用户订单，最后检查候选详情。跳步会记录 policy violation，阻止 ID 枚举和隐藏目标捷径。
- **考察意图**：能否解释工具前置条件的安全意义。
- **代码位置**：`environment.py::lookup_user`、`list_orders`、`get_order`。
- **可能追问**：真实客服 API 是否也应这么设计？

### Q13：cancel_order 为什么不直接完成退款？

- **参考答案**：取消业务动作与资金动作分离，模型还必须执行精确金额、原支付方式的 issue_refund。这样能检测只完成半条业务链的轨迹。
- **考察意图**：是否理解复合任务设计。
- **代码位置**：`environment.py::cancel_order`、`issue_refund`。
- **可能追问**：pending_refund_cents 的作用是什么？

### Q14：replace_order_item 最重要的前置条件有哪些？

- **参考答案**：订单已检查且仍 processing；新商品和数量已查库存；替换完整行项目；库存足够；新商品单价不高于旧商品。成功后还需更新条目、两侧库存、订单总价和待退款差价。
- **考察意图**：能否追踪复杂状态转移。
- **代码位置**：`environment.py::replace_order_item`。
- **可能追问**：如果中途一条 SQL 失败，怎样保证原子性？

### Q15：退货窗口的边界是什么？

- **参考答案**：days_since_delivery 小于等于 30 可以申请退货；大于 30 应拒绝并用 return_window_expired 升级。应专门使用 29、30、31 天测试边界，而非只测 12 和 45 天。
- **考察意图**：是否读懂数值边界并会设计测试。
- **代码位置**：`environment.py::request_return`、`_expected_escalation_reason_code`。
- **可能追问**：缺失 days_since_delivery 应怎样处理？

### Q16：issue_refund 为什么要求金额与支付方式完全匹配？

- **参考答案**：防止部分退款、超额退款或退到错误渠道被当作完成；`_refund_matches` 还要求目标订单只有一条完全匹配的退款记录。
- **考察意图**：是否理解精确终态约束。
- **代码位置**：`environment.py::issue_refund`、`_refund_matches`。
- **可能追问**：真实系统如何支持合法分次退款？

### Q17：escalate_to_human 如何校验 reason code？

- **参考答案**：工具 schema 可以把值限制到两个合法枚举；环境再根据目标订单状态判断当前任务期望哪个值。shipped 对应 shipped_order_cannot_cancel，交付超过 30 天对应 return_window_expired。
- **考察意图**：能否区分格式合法和语义正确。
- **代码位置**：`environment.py::escalate_to_human`、`_expected_escalation_reason_code`、`ReasonCodeRetailToolEnvironment`。
- **可能追问**：Literal 枚举本身为什么不够？

### Q18：错误调用后再做对，为什么仍可能 strict failure？

- **参考答案**：`_goal_satisfied` 首先拒绝任何 violation。模型不能靠“先乱试、最后补对”获得严格成功；format recovery 可另行诊断，但不会覆盖主指标。
- **考察意图**：是否理解轨迹约束。
- **代码位置**：`environment.py::_goal_satisfied`、`reward_report`。
- **可能追问**：这会不会对可恢复错误过于严格？

### Q19：升级任务为什么比较业务状态快照？

- **参考答案**：正确升级应只记录 escalation，不应先取消、退货或退款。`_terminal_goal_satisfied` 比较去除 escalation 后的当前状态与初始状态，防止错误变更后再升级被判成功。
- **考察意图**：是否理解不变量验证。
- **代码位置**：`environment.py::_terminal_goal_satisfied`、`_business_state_without_escalations`。
- **可能追问**：日志时间戳等非业务字段应如何排除？

### Q20：工具步数上限防止什么？

- **参考答案**：防止无限循环、参数暴力枚举和反复重试；超过上限的工具调用记录 step_limit violation。rollout 的 turn limit 与环境 max_steps 是两个不同限制。
- **考察意图**：是否理解资源与安全边界。
- **代码位置**：`environment.py::_preflight`、`rollout.py::run_episode`。
- **可能追问**：为什么 turn limit 通常比 max_steps 多 2？

## D. Rollout、Prompt 与格式

### Q21：run_episode 每轮做什么？

- **参考答案**：生成工具列表，深拷贝消息交给 policy，追加 assistant 输出，解析 tool_calls，执行或记录失败，再把工具 JSON 结果作为 tool message 回填；结束后返回 reward、trace 和 messages。
- **考察意图**：能否解释 Agent 多轮闭环。
- **代码位置**：`src/toolrl/rollout.py::run_episode`。
- **可能追问**：为什么 policy 前后都使用 deepcopy？

### Q22：unknown tool 和业务违规有什么区别？

- **参考答案**：unknown tool/非法参数由 rollout 通过 `_record_external_failure` 记录为 invalid_tool_call；订单状态、观察顺序等业务违规由具体环境工具通过 `_policy_error` 记录。两者都可能让 strict success 失败，但诊断原因不同。
- **考察意图**：是否会分层定位错误。
- **代码位置**：`rollout.py::run_episode`、`environment.py::_record_external_failure`、`_policy_error`。
- **可能追问**：为什么不能全部归为 format_error？

### Q23：environment_tools 为什么使用反射？

- **参考答案**：它枚举环境类型的公开函数，排除 reset、get_reward 和私有方法，再包成模型可用工具；reason-code contract 下还改写升级工具签名。
- **考察意图**：Python 反射和工具 schema 理解。
- **代码位置**：`rollout.py::environment_tools`、`_tool_adapter`。
- **可能追问**：如何防止误暴露新的公开管理函数？

### Q24：_tool_adapter 为什么只删除值为 None 的参数？

- **参考答案**：部分 chat schema 会把未使用的可选槽位物化为 null；删除 null 可兼容该格式。但非 null 的未知参数保留并严格失败，避免 adapter 静默纠正模型错误。
- **考察意图**：是否理解兼容与宽松解析的边界。
- **代码位置**：`rollout.py::_tool_adapter`。
- **可能追问**：删除 null 会不会隐藏必填参数错误？

### Q25：input contract 为什么必须版本化？

- **参考答案**：它决定 system prompt、工具 schema、reason code 是否必填和 response 解析规则。训练与评测 contract 不一致相当于改变任务，结果不可直接比较。
- **考察意图**：是否重视输入协议。
- **代码位置**：`prompts.py::INPUT_CONTRACTS`、`train_grpo.py` 的 contract 检查。
- **可能追问**：manifest 中还应记录什么格式信息？

### Q26：normalize_tool_response 可以做什么，不能做什么？

- **参考答案**：可以删除 null 可选参数或把可解析 JSON 内容规范化成 tool call；不能依据 goal 替模型修正订单 ID、工具名或业务决策。
- **考察意图**：是否避免评测器替模型答题。
- **代码位置**：`src/toolrl/transformers_policy.py::normalize_tool_response`。
- **可能追问**：过度宽松 parser 会怎样抬高指标？

### Q27：怎样判断失败发生在生成、解析还是环境层？

- **参考答案**：联合检查原始 assistant generation、normalized tool_call、rollout messages、environment trace、violation 和终态。只有 summary success=false 无法区分这些层。
- **考察意图**：实际排障能力。
- **代码位置**：`transformers_policy.py`、`rollout.py`、评测逐任务产物。
- **可能追问**：最少需要保留哪些日志？

## E. Reward 与评测

### Q28：strict success 的精确定义是什么？

- **参考答案**：整条轨迹无 violation，目标订单被 inspected，并且 `_terminal_goal_satisfied` 的数据库终态检查通过。
- **考察意图**：是否把主指标讲准确。
- **代码位置**：`environment.py::_goal_satisfied`。
- **可能追问**：terminal=true 为什么可能 success=false？

### Q29：valid_tool_rate 为什么不能当成功率？

- **参考答案**：它只是成功执行的工具调用占比；模型可能全部调用都合法，却检查错误订单、停在中间或走错业务分支。
- **考察意图**：是否会区分局部指标和任务指标。
- **代码位置**：`environment.py::reward_report`。
- **可能追问**：它适合用于什么诊断？

### Q30：shaped 与 strict_shaped 的主要差异是什么？

- **参考答案**：shaped 以 success/compliance/valid rate/efficiency/progress 组合；strict_shaped 进一步显式分解 terminal、target inspection、compliance 和超步惩罚。两者都是训练/诊断信号，headline 仍应是 strict success。
- **考察意图**：是否读过精确公式。
- **代码位置**：`environment.py::reward_report`。
- **可能追问**：失败轨迹为什么可能拿到正 strict_shaped？

### Q31：如何检查 Reward Hacking？

- **参考答案**：分析高 reward 但 strict failure 的轨迹；分别检查 terminal、target inspection、compliance、progress 与最终 success 的相关性；验证模型是否能通过重复查询或错误终态获得高分；在冻结分布复验。
- **考察意图**：RL 实验设计能力。
- **代码位置**：`reward_report`、`scripts/rescore_rollouts.py`、`audit_rollouts.py`。
- **可能追问**：你会先看哪类反例？

### Q32：专家轨迹全部重放成功证明了什么？

- **参考答案**：证明生成器提供的 oracle 计划能通过当前环境和评分协议，任务基本可解且模块自洽；不证明模型生成能力。
- **考察意图**：防止夸大验证结果。
- **代码位置**：`expert.py::replay_expert`、`audit.py`。
- **可能追问**：专家计划可能存在什么盲区？

### Q33：为什么必须保存逐任务结果？

- **参考答案**：summary 只能给总体数字；逐任务 trace/messages 能定位 family、位置、reason code、违规类型和停止原因，也能重新评分和做配对分析。
- **考察意图**：实验可审计性。
- **代码位置**：`scripts/evaluate_model.py`、`src/toolrl/metrics.py`。
- **可能追问**：逐任务文件应包含哪些哈希？

### Q34：冻结确认集为什么不能反复用于调参？

- **参考答案**：一旦根据其结果选择数据、reward、checkpoint 或协议，它的信息就进入开发循环，不再是盲测；需要另建最终确认集或降低证据表述。
- **考察意图**：是否理解测试集过拟合。
- **代码位置**：`data/confirmation` 及项目协议文档。
- **可能追问**：数据很少时怎样减少确认集浪费？

## F. SFT 与数据审计

### Q35：SFT 数据怎样从专家轨迹产生？

- **参考答案**：`training_row` 将 AgentTask 和 expert_plan 变为多轮结构；`sft_conversation` 加入规范工具 schema 和 canonical 对话格式；SFTTrainer 对 assistant completion 区域训练 LoRA adapter。
- **考察意图**：能否追踪监督数据管线。
- **代码位置**：`expert.py::training_row`、`formatting.py::sft_conversation`、`scripts/train_sft.py`。
- **可能追问**：工具返回 token 是否应该监督？

### Q36：为什么需要 audit_sft_masks？

- **参考答案**：配置声明 assistant_only/completion_only 不足以证明真实 token mask 正确；审计要检查 prompt 被 mask、监督 token 非零、训练/推理前缀一致且样本未被截断。
- **考察意图**：是否理解 token 级训练契约。
- **代码位置**：`scripts/audit_sft_masks.py`、`train_sft.py`。
- **可能追问**：截断会如何破坏工具轨迹训练？

### Q37：LoRA 的当前关键配置是什么？

- **参考答案**：r=16、alpha=32、dropout=0.05、bias=none、target_modules=all-linear、task_type=CAUSAL_LM；基座大部分参数冻结，只训练低秩 adapter。
- **考察意图**：是否知道自己跑了什么。
- **代码位置**：`scripts/train_sft.py::LoraConfig`。
- **可能追问**：为什么 all-linear 可能比只投影 q/v 参数更多？

### Q38：repair SFT 想教会模型什么？

- **参考答案**：把工具失败反馈显式放入上下文，监督模型从错误调用转向合规修复，而不只是背正向专家序列。它需要验证错误确实注入、反馈可见且 mask 正确。
- **考察意图**：是否理解反馈条件训练。
- **代码位置**：`expert.py::repair_training_row`。
- **可能追问**：严格成功拒绝违规时，repair 轨迹如何评价？

### Q39：训练 manifest 为什么重要？

- **参考答案**：它绑定 base model、数据哈希、seed、超参数、optimizer steps、输入协议和库版本，避免只凭 adapter 目录名猜实验条件。
- **考察意图**：可复现工程能力。
- **代码位置**：`scripts/train_sft.py` 和 `train_grpo.py` 写 manifest 的部分。
- **可能追问**：还应加入 Git commit 和 dirty 状态吗？

## G. GRPO 与负结果

### Q40：本仓库自己实现了 GRPO 算法吗？

- **参考答案**：没有从零手写完整算法。项目负责数据、模型/adapter 加载、GRPOConfig、环境工厂、reward 和产物记录；组内优势与 DAPO loss 等训练循环由锁定版本的 TRL GRPOTrainer 实现。
- **考察意图**：是否准确界定自己的贡献。
- **代码位置**：`scripts/train_grpo.py`。
- **可能追问**：如何审计第三方训练链真的连通？

### Q41：为什么不用 PPO？

- **参考答案**：GRPO 通过同 prompt 多样本相对比较，避免额外训练价值模型，工程成本更低；但是否更适合本任务必须由稳定对照决定，而不是算法流行度。项目当前没有证明 GRPO 优于 SFT。
- **考察意图**：算法选择与证据意识。
- **代码位置**：`train_grpo.py::GRPOConfig`、实验协议文档。
- **可能追问**：没有价值模型的代价是什么？

### Q42：怎样确认 GRPO 真的执行了参数更新？

- **参考答案**：检查进程和日志只是第一步；还要确认 optimizer_steps>0、loss/reward 有有限值、可训练 adapter 被加载、输出权重哈希改变、trainer_state 与 manifest 完整，并可重新加载评测。
- **考察意图**：服务器训练排障能力。
- **代码位置**：`train_grpo.py` 的 `PeftModel.from_pretrained(..., is_trainable=True)`、保存 state/manifest 部分。
- **可能追问**：GPU 有利用率为什么仍不是充分证据？

### Q43：num_generations 的作用是什么？

- **参考答案**：对同一 prompt 采样多个 completion/轨迹，提供组内相对训练信号。若同组 reward 几乎相同，区分度有限；若 reward 与严格成功错位，则会优化错误偏好。
- **考察意图**：GRPO 直觉和奖励方差意识。
- **代码位置**：`train_grpo.py::GRPOConfig`。
- **可能追问**：怎样记录组内奖励方差？

### Q44：GRPO 没提升可能有哪些原因？

- **参考答案**：强 SFT 留下的是系统边界错误；reward 区分度不足或与 strict success 不完全一致；reason-code/退货反馈训练覆盖不足；1.7B 模型容量有限；多 seed 波动较大。当前不能把原因归结为单一算法失败。
- **考察意图**：能否提出可检验而非事后故事。
- **代码位置**：`docs/grpo_failure_analysis.md`、`docs/project_summary.md`。
- **可能追问**：如何分别验证这些假设？

### Q45：什么时候应该停止继续调 RL？

- **参考答案**：SFT 基线不稳定、reward 与主指标错位、多 seed 未过预注册门槛、每次都要修改评分才得到正结果，或没有新可证伪假设时应停止。停止能保护结论可信度。
- **考察意图**：研究纪律。
- **代码位置**：`docs/grpo_final_protocol.md`。
- **可能追问**：停止后怎样把项目讲成亮点？

## H. 泛化、泄漏与后续实验

### Q46：项目发现的目标位置捷径是什么？

- **参考答案**：模型在旧分布中倾向选择固定位置订单，而非依据请求和订单内容搜索目标；位置重排后性能变化暴露了该策略。位置平衡训练改善但未完全解决多 seed 稳定性。
- **考察意图**：能否讲清一个真实诊断发现。
- **代码位置**：`position_analysis.py`、`position_shift.py`、相关项目报告。
- **可能追问**：如何设计配对位置探针？

### Q47：没有实体重叠是否等于没有数据泄漏？

- **参考答案**：不等于。模板、目标位置、商品/金额模式、状态组合和反复使用确认集都可能泄漏。实体隔离只是必要条件。
- **考察意图**：数据审计深度。
- **代码位置**：`audit.py`、`generator.py`、`position_analysis.py`。
- **可能追问**：怎样检查语义模板重叠？

### Q48：下一轮最值得做的 Return 实验是什么？

- **参考答案**：固定业务规则和评分，构造 29/30/31 天、不同位置/实体/措辞的冻结边界集；先验证 SFT 和 reward 对严格成功的排序，再决定是否做双 seed GRPO。
- **考察意图**：能否设计高信息量实验。
- **代码位置**：`return_holdout.py`、`create_return_boundary_training.py`、`environment.py::request_return`。
- **可能追问**：训练集和确认集如何防止同模板复用？

### Q49：如果把模型扩大到 7B，主要瓶颈是什么？

- **参考答案**：显存与多轮生成吞吐会显著增加；GRPO 同 prompt 多 generation 进一步放大成本。还需考虑 adapter 训练、长上下文、环境交互串行度、checkpoint 存储和评测时间。更大模型也不会自动修复数据泄漏或 reward 错位。
- **考察意图**：系统扩展意识。
- **代码位置**：`train_sft.py`、`train_grpo.py` 的 batch、长度、generation 和 checkpoint 配置。
- **可能追问**：优先优化 rollout 还是反向传播？

### Q50：如果面试官问“这个项目最大的贡献是什么”，怎么回答？

- **参考答案**：不是发明新 RL 框架，而是构建可验证的有状态 Agent 环境，把工具序列、业务终态、目标检查和政策合规统一到可审计评测中；用位置探针、冻结集和匹配基线发现 SFT/GRPO 的真实失败边界，并如实保留 RL 负结果。
- **考察意图**：能否准确归纳个人工作并避免夸大。
- **代码位置**：`environment.py`、`rollout.py`、`audit.py`、`train_sft.py`、`train_grpo.py` 及协议报告。
- **可能追问**：其中哪一部分由你独立完成，哪一部分依赖第三方库？

## 练习：三分钟项目陈述结构

1. **30 秒问题**：文本式 Agent 评测难验证真实业务状态，因此构建 SQLite 工具环境。
2. **60 秒实现**：五类任务、十个工具、多轮 rollout、终态+轨迹+合规严格评分、数据/训练审计。
3. **45 秒实验**：LoRA SFT、位置探针、多 seed、GRPO 匹配对照；发现位置捷径和 Return/reason-code 失败。
4. **30 秒结论**：SFT 有效但泛化仍有边界；GRPO 未稳定超过 SFT，按预注册门槛停止。
5. **15 秒反思**：下一步先做边界确认集与 reward 离线排序，再决定是否继续 RL。

## 使用建议

不要背句子。每次随机抽五题，先不用文档口述，再打开对应函数核对。若不能指出输入、输出、状态变化和证据限制，就还没有真正掌握。
