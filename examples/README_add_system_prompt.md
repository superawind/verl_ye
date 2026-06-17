# 在RL训练中添加System Prompt指南

本指南说明如何在VERL仓库的RL训练中添加system prompt。

## 方法概述

有两种主要方法可以在RL训练时添加system prompt：

1. **创建自定义数据集类（推荐）**：在数据加载时动态添加system prompt
2. **数据预处理时添加**：在准备数据时就包含system prompt

## 方法1：创建自定义数据集类（推荐）

### 步骤1：创建自定义数据集类

参考 `examples/add_system_prompt_example.py`，创建一个继承自 `RLHFDataset` 的自定义类：

```python
from verl.utils.dataset.rl_dataset import RLHFDataset

class CustomRLHFDatasetWithSystemPrompt(RLHFDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.system_prompt = self.config.get("system_prompt", "You are a helpful assistant.")
    
    def __getitem__(self, item):
        row_dict = self.dataframe[item]
        original_messages = row_dict[self.prompt_key]
        
        # 检查是否已有system消息
        has_system = len(original_messages) > 0 and original_messages[0].get("role") == "system"
        
        if not has_system:
            # 添加system prompt
            row_dict[self.prompt_key] = [
                {"role": "system", "content": self.system_prompt},
                *original_messages
            ]
        
        # 调用父类方法处理
        messages = self._build_messages(row_dict)
        # ... 其余处理逻辑
```

### 步骤2：在配置文件中指定

在训练配置文件中添加 `custom_cls` 配置：

```yaml
data:
  custom_cls:
    path: "path/to/your/custom_dataset.py"
    name: CustomRLHFDatasetWithSystemPrompt
  
  # 可选：传递system prompt内容
  system_prompt: "You are an expert Python programmer..."
```

### 步骤3：运行训练

正常启动训练，system prompt会自动添加到每个样本中。

## 方法2：数据预处理时添加

在准备数据时就添加system prompt，这样数据文件中已经包含了system消息：

```python
from datasets import Dataset

def add_system_prompt_to_data(data_file, output_file, system_prompt):
    dataset = Dataset.from_parquet(data_file)
    
    def add_system_message(example):
        prompt = example["prompt"]
        if not (len(prompt) > 0 and prompt[0].get("role") == "system"):
            example["prompt"] = [
                {"role": "system", "content": system_prompt},
                *prompt
            ]
        return example
    
    dataset = dataset.map(add_system_message)
    dataset.to_parquet(output_file)
```

## 数据格式要求

数据文件中的 `prompt` 字段应该是消息列表格式：

```json
{
  "prompt": [
    {"role": "user", "content": "问题内容..."}
  ],
  "reward_model": {...},
  ...
}
```

添加system prompt后：

```json
{
  "prompt": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "问题内容..."}
  ],
  "reward_model": {...},
  ...
}
```

## 实际示例

### 示例1：数学问题训练

```python
# custom_dataset.py
class MathRLHFDataset(RLHFDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.system_prompt = "Let's think step by step and output the final answer within \\boxed{}."
```

### 示例2：代码生成训练

```python
# custom_dataset.py
class CodeRLHFDataset(RLHFDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.system_prompt = (
            "You are an expert Python programmer. "
            "You will be given a question and will generate a correct Python program "
            "that matches the specification and passes all tests."
        )
```

## 参考实现

仓库中已有的实现示例：

- `recipe/deepeyes/deepeyes.py` - 添加了工具调用的system prompt
- `recipe/rllm/system_prompts.py` - 包含各种任务的system prompt定义
- `recipe/rllm/data/utils.py` - 展示了如何在数据加载时处理system prompt

## 注意事项

1. **Chat Template兼容性**：确保你的tokenizer支持system消息的chat template
2. **长度限制**：添加system prompt会增加prompt长度，注意 `max_prompt_length` 设置
3. **多轮对话**：如果是多轮对话，system prompt通常只在第一轮添加
4. **已有system消息**：如果数据中已有system消息，自定义类可以选择替换或保留

## 常见问题

**Q: 如何为不同的数据源使用不同的system prompt？**

A: 可以在自定义数据集类中根据 `row_dict` 中的信息（如 `data_source` 字段）动态选择system prompt。

**Q: system prompt会影响训练效果吗？**

A: 是的，system prompt会影响模型的行为。建议根据任务特点精心设计system prompt。

**Q: 可以在配置文件中动态修改system prompt吗？**

A: 可以，只要你的自定义数据集类从 `self.config` 中读取 `system_prompt` 配置项即可。



