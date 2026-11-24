# 09 Transformers 策略与多轮推理

## 1. Policy 的输入输出协议

`src/toolrl/transformers_policy.py::TransformersToolPolicy` 接收：

- 当前完整对话 messages。
- 环境导出的工具函数/schema。

输出是 assistant message，可能包含自然语言内容，也可能包含结构化 tool_calls。rollout 再负责实际执行工具。

Policy 不应该持有环境数据库连接。它只负责把模型输出转换为结构化响应。

## 2. 一轮推理的步骤

核心逻辑可概括为：

1. 使用 tokenizer 的 chat template，把 messages 和 tools 序列化。
2. 对输入编码并移动到模型设备。
3. 调用 model.generate。
4. 从生成序列中截掉输入 prompt token。
5. 使用 TRL chat compatibility helper 解析 response。
6. 对工具参数执行 normalize_tool_response。
7. 返回 assistant message 给 rollout。

具体模型加载参数（dtype、device_map、attention backend）以当前构造函数实现为准；在没有对应源码/配置时，不应从服务器截图猜测。

## 3. normalize_tool_response 的边界

`normalize_tool_response` 处理两种兼容情况：

- structured tool arguments 里删除模型 schema 物化出的 null optional slots。
- 从 assistant content 中提取可解析的 JSON 对象。

它是格式归一化，不是策略纠错。遇到两个候选订单时，它不应把模型选择的 ID 改成 goal 里的目标 ID。

## 4. 多轮上下文如何闭环

每轮结束后，rollout 把 tool result 追加成：

- role=tool。
- name=实际工具名称。
- tool_call_id=对应调用 ID。
- content=环境 JSON 返回值。

下一轮 policy 的输入包含这条反馈。工具结果是模型进行下一步决策的可观察证据。

## 5. 结束与截断

如果模型返回不含 tool_calls 的 assistant 消息，stopped_reason 记为 assistant_final。若消耗 turn limit，默认是 turn_limit。

评测时还需要区分：

- 模型主动结束但任务未完成。
- rollout 到达 turn limit。
- 工具步数到达环境 max_steps。
- 生成 token 被截断。

这些原因可能产生相同的 success=false，但修复方向不同。

## 6. 轻量本地推理测试

没有基座模型时可以用 fake policy 测试 rollout：

- 第一次返回 lookup_user 工具调用。
- 第二次返回 list_orders。
- 返回后续工具调用并检查 message 里出现工具结果。

`tests/test_rollout.py` 用假的 policy 或构造响应验证调度器边界，这能隔离测试 rollout，不必每次下载模型。

## 7. 评测与训练 Prompt 对齐

以下内容需要保持一致：

- input contract。
- system prompt 规则。
- 工具 schema 和顺序。
- chat template。
- reason code 是否必填。
- parser 版本。

否则即使 adapter 相同，推理任务也变了。评测 manifest 应记录这些信息。

## 8. 自测题

问：Policy 解析成功但工具调用错了，错在哪层？

答：格式解析成功，业务决策错；环境会记录实际调用和终态，不能把 parser 成功算作任务成功。

问：为什么要截掉输入 token，只解析生成后缀？

答：输入上下文不是模型新生成内容；若把 prompt 一并解析，可能把旧的 tool call 当作本轮输出。

## 9. 面试追问

问：如何定位一个评测任务失败在 parser 还是 policy？

答：查看原始 generation/messages、normalized tool call、environment trace、violation 和终态字段。如果没有原始响应，仅看汇总 success 就无法稳定区分这几类根因。
