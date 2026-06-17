# System Prompts 使用说明

## 概述

`recipe/rllm/system_prompts.py` 中定义的 prompt **不是**在运行 sh 脚本时传入的，而是在代码中通过 Python import 直接使用的。

## 不同类型的 Prompt 及其用途

### 1. ORM_PROMPT（用于 Reward Function）

**用途**：用于奖励函数中的 LLM Judge（ORM - Output Reward Model）来评估答案正确性

**使用位置**：
- `recipe/rllm/rewards/math_reward.py` (第14行导入，第89行和第99行使用)

**工作流程**：
```python
# 在 math_reward.py 中
from system_prompts import ORM_PROMPT

# 当 use_math_orm=True 时，使用 LLM 来判断答案是否正确
if self.config.use_math_orm:
    orm_response = call_gemini_llm(
        system_prompt=ORM_PROMPT,  # 这里传入 ORM_PROMPT
        prompt=ORM_USER_TEMPLATE.format(...),
        temperature=0.0,
    )
```

**关键点**：
- ❌ **不是**传给训练模型的 system prompt
- ✅ **是**传给 reward function 中 LLM judge 的 system prompt
- 用于在训练过程中评估模型生成答案的正确性

### 2. DEEPSEEK_MATH_SYSTEM_PROMPT（用于数据预处理）

**用途**：数学任务的 system prompt，用于数据预处理时添加到用户问题中

**使用位置**：
- `examples/data_preprocess/math_dataset.py` (第60行，但这里是硬编码的)
- 实际上 `system_prompts.py` 中定义的这个 prompt 可能没有被直接使用

**数据预处理示例**：
```python
# 在 math_dataset.py 中
instruction_following = "Let's think step by step and output the final answer within \\boxed{}."

def process_fn(example, idx):
    question = example.pop("problem")
    question = question + " " + instruction_following  # 添加到用户问题中
    # ...
    data = {
        "prompt": [{"role": "user", "content": question}],  # 作为用户消息的一部分
        # ...
    }
```

### 3. LCB_SYSTEM_MESSAGE_GENERIC（用于代码生成）

**用途**：代码生成任务的 system prompt

**使用位置**：
- `recipe/rllm/data/utils.py` (第9-11行导入，第72行使用)

**使用方式**：
```python
from rllm.system_prompts import LCB_SYSTEM_MESSAGE_GENERIC

def fetch_live_code_bench_system_prompt(prompt: str, starter_code: str = None):
    prompt = LCB_SYSTEM_MESSAGE_GENERIC + "\n\n" + prompt  # 添加到prompt前面
    # ...
```

## 完整流程说明

### 训练时的 Prompt 传递流程

```
1. 数据预处理阶段（可选）
   └─> 在数据文件中添加 instruction（如 "Let's think step by step..."）
       └─> 这些 instruction 作为用户消息的一部分存储在数据文件中

2. 数据加载阶段（RLHFDataset）
   └─> 从 parquet 文件读取数据
       └─> prompt 字段包含消息列表：[{"role": "user", "content": "..."}]
       └─> 如果使用自定义数据集类，可以在这里添加 system prompt

3. 训练阶段（Rollout）
   └─> tokenizer.apply_chat_template() 将消息列表转换为模型输入
       └─> 如果消息列表中有 system 消息，chat template 会处理它
       └─> 生成的 prompt 传给模型进行推理

4. Reward 计算阶段（Reward Function）
   └─> 如果使用 LLM-based reward（如 use_math_orm=True）
       └─> ORM_PROMPT 被传给 LLM judge 来评估答案正确性
       └─> 这个 LLM judge 是独立的模型，不是训练中的 actor 模型
```

## 关键区别

| Prompt 类型 | 传给谁 | 何时使用 | 是否在 sh 脚本中配置 |
|------------|--------|---------|-------------------|
| **ORM_PROMPT** | Reward Function 中的 LLM Judge | 评估答案正确性时 | ❌ 否，代码中硬编码 |
| **DEEPSEEK_MATH_SYSTEM_PROMPT** | 训练模型（作为 system message） | 数据预处理或数据加载时 | ❌ 否，代码中硬编码 |
| **LCB_SYSTEM_MESSAGE_GENERIC** | 训练模型（添加到 prompt） | 数据预处理时 | ❌ 否，代码中硬编码 |

## 如何修改这些 Prompt

### 方法1：直接修改 `system_prompts.py`

```python
# recipe/rllm/system_prompts.py
ORM_PROMPT = """你的自定义 prompt..."""
```

### 方法2：在数据预处理时添加（推荐用于训练模型的 system prompt）

参考 `examples/add_system_prompt_example.py`，创建自定义数据集类：

```python
class CustomRLHFDataset(RLHFDataset):
    def __getitem__(self, item):
        row_dict = self.dataframe[item]
        # 添加 system prompt
        row_dict[self.prompt_key] = [
            {"role": "system", "content": "你的 system prompt"},
            *row_dict[self.prompt_key]
        ]
        # ...
```

### 方法3：在 Reward Function 中自定义

```python
# 在你的 reward function 文件中
from recipe.rllm.system_prompts import ORM_PROMPT

# 或者定义自己的
MY_CUSTOM_ORM_PROMPT = """..."""

def my_reward_fn(...):
    if use_orm:
        response = call_llm(
            system_prompt=MY_CUSTOM_ORM_PROMPT,  # 使用自定义的
            prompt=...
        )
```

## 总结

1. **这些 prompt 不是在 sh 脚本运行时传入的**，而是在代码中通过 import 直接使用的
2. **ORM_PROMPT** 是传给 reward function 中的 LLM judge，不是传给训练模型
3. **训练模型的 system prompt** 需要在数据预处理或数据加载时添加（参考之前的指南）
4. 如果要修改这些 prompt，直接编辑 `system_prompts.py` 文件即可



