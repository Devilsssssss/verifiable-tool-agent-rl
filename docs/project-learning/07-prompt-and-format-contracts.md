# 07 Prompt、格式协议与模型可见信息

## 1. Prompt 分层

`src/toolrl/prompts.py` 把对话规则分成几类：

- SYSTEM_PROMPT：通用业务原则与工具顺序。
- REASON_CODE_PROMPT：阻断任务必须填写正确 reason code。
- OBSERVABLE_ORDER_SEARCH_PROMPT：候选订单要按可见信息检查，不可依赖隐藏位置。
- conversation_prompt：根据 input_contract 组合 system 与 user 消息。

分析实验时要记录 input_contract，因为相同模型与 adapter 在不同 Prompt 协议下不是同一个评测条件。

## 2. 模型可见信息 vs 评分器隐藏信息

模型可见：

- 用户自然语言请求。
- 工具 schema。
- 已执行工具返回的信息。
- 系统业务规则。

评分器/环境隐藏：

- 真实目标订单 ID。
- goal.kind、期望退款金额/新商品等答案。
- expert_plan。
- 任务 split 和标签。

判断是否泄漏时，不能只看任务 JSON，而要看最终传入 policy 的 messages。任务文件同时包含可见和隐藏字段是正常的；关键是格式化函数是否只选出允许字段。

## 3. Input contract

Input contract 是输入/输出规则的版本化名称，例如 legacy、canonical、reason-code 协议。它影响：

- system prompt 片段。
- 工具参数 schema。
- reason_code 是否必填。
- chat template 是否有匹配的 response schema。

训练、生成训练数据和评测必须使用同一个 contract。`train_grpo.py` 会检查 JSONL 行中的 contract 与命令行参数一致；这是防止无声混用的重要门槛。

## 4. canonical-v4 格式

`src/toolrl/formatting.py` 负责生成规范化工具 schema 与 SFT conversation。`sort_template_json` 让模板中的 JSON schema 顺序稳定，减少训练/推理格式漂移。

格式兼容要解决的是模型输出能否被解析；它不应该替模型改正业务选择。例如 parser 可以从 assistant 消息中解析 tool_call，但不能把 wrong_order_id 自动改成目标订单。

## 5. reason-code 是怎样参与评分的

要区分三层：

1. Prompt 告诉模型何时需要 reason code。
2. Schema 可以把参数限制到合法 Literal 值。
3. Environment 根据目标订单隐藏状态确认值是否是本任务正确原因。

只满足第 2 层不够。对于一个合法的 reason code，如果它不适用于当前订单，strict-v3 仍会拒绝。

## 6. 可观察搜索与位置捷径

OBSERVABLE_ORDER_SEARCH 约束模型遍历 list_orders 返回的候选，检查可见订单信息，再决定目标。其研究动机是阻止“第一条订单就是目标”这种位置捷径。

但写进 system prompt 不等于模型已遵守。必须用位置平移、候选重排、全新实体的冻结集进行实证检查。

## 7. 三个格式失败层

- 模型生成层：输出不符合目标 schema。
- parser/adapter 层：无法把输出解析成结构化调用。
- 环境业务层：结构正确，但工具参数/行为违反规则。

评测报告需要区分格式错误、invalid tool call、policy violation 和业务终态失败；不能把它们混成一个“模型答错”。

## 8. 自测题

问：工具 schema 将 reason_code 限定为两个枚举，是否足以确保 reason code 正确？

答：否。枚举只确保值属于合法集合；environment 还要验证它和当前目标状态匹配。

问：把 goal 放进 tools 参数描述是否安全？

答：通常不安全，因为模型会直接看到评分答案。需要检查实际序列化后的 schema 和 messages，而非只检查任务原始 JSON。

## 9. 面试追问

问：怎么证明训练与推理的 chat template 一致？

答：比较训练样本的实际序列化、推理 tokenizer template、工具 schema 顺序和 response schema；运行 mask/format 审计，并保存 template/contract 标识与哈希。只比较 Python 字典语义还不够，token 序列也可能不同。
