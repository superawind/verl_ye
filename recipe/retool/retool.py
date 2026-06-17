# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import json
import logging
import re
import traceback
from typing import Any

import datasets

from verl.tools.base_tool import BaseTool, OpenAIFunctionToolSchema
from verl.tools.sandbox_fusion_tools import SandboxFusionTool
from verl.tools.schemas import ToolResponse
from verl.utils.dataset import RLHFDataset
from verl.utils.reward_score import math_dapo
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__name__)


class CustomSandboxFusionTool(SandboxFusionTool):
    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self.code_pattern = re.compile(r"```python(.*?)```", re.DOTALL)

    async def create(self, instance_id: str | None = None, ground_truth: str | None = None, **kwargs):
        """Store create_kwargs (e.g., per-sample env) for later execute."""
        create_kwargs = kwargs.get("create_kwargs", {})
        instance_id, resp = await super().create(instance_id=instance_id, ground_truth=ground_truth)
        # Persist extra metadata so execute can prepend env or other context.
        if isinstance(self._instance_dict.get(instance_id), dict):
            self._instance_dict[instance_id]["create_kwargs"] = create_kwargs
        return instance_id, resp

    @rollout_trace_op
    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[str, float, dict]:
        code = parameters["code"]
        matches = self.code_pattern.findall(code)
        if matches:
            code = matches[0].strip()

        # prepend per-sample environment if provided via create_kwargs
        instance_state = self._instance_dict.get(instance_id, {})
        if isinstance(instance_state, dict):
            env_preamble = instance_state.get("create_kwargs", {}).get("env")
            if env_preamble:
                code = f"{env_preamble.rstrip()}\n\n{code}"

        # NOTE: some script may not explicitly print result, we need to add a print statement to the end of the script
        lines = code.split("\n")
        for i, line in reversed(list(enumerate(lines))):
            if line == "":
                continue
            if not lines[i].startswith("print"):
                lines[i] = f"print({line})"
            break
        code = "\n".join(lines)

        timeout = parameters.get("timeout", self.default_timeout)
        language = parameters.get("language", self.default_language)
        if not isinstance(code, str):
            code = str(code)

        result = await self.execution_pool.execute.remote(self.execute_code, instance_id, code, timeout, language)
        # sandbox has no score or metrics, use Nones
        return result, None, None


class LocalFunctionTool(BaseTool):
    """执行 extra_info.env 中定义的函数，支持多轮工具调用。"""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self._instance_dict = {}

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return self.tool_schema

    async def create(
        self, instance_id: str | None = None, ground_truth: str | None = None, **kwargs
    ) -> tuple[str, ToolResponse]:
        if instance_id is None:
            instance_id = f"local-func-{id(self)}-{len(self._instance_dict)}"
        create_kwargs = kwargs.get("create_kwargs", {}) or {}
        env_code = create_kwargs.get("env", "")
        self._instance_dict[instance_id] = {"env": env_code}
        return instance_id, ToolResponse()

    @rollout_trace_op
    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        state = self._instance_dict.get(instance_id, {})
        env_code: str = state.get("env", "")

        fn_name = parameters.pop("function_name", None) or parameters.get("function") or parameters.get("name") or self.name
        fn_args = parameters.get("arguments") or parameters.get("args") or parameters

        if not fn_name:
            return ToolResponse(text="Error: function_name is required"), 0.0, {}

        # 构建执行环境
        local_env: dict[str, Any] = {}
        try:
            exec(env_code, local_env, local_env)
        except Exception as e:
            msg = f"Error when loading env: {e}\n{traceback.format_exc()}"
            return ToolResponse(text=msg), 0.0, {}

        target_fn = local_env.get(fn_name)
        if not callable(target_fn):
            return ToolResponse(text=f"Error: function '{fn_name}' not found"), 0.0, {}

        try:
            result = target_fn(**fn_args) if isinstance(fn_args, dict) else target_fn(fn_args)
            return ToolResponse(text=str(result)), None, {}
        except Exception as e:
            msg = f"Error when executing '{fn_name}': {e}\n{traceback.format_exc()}"
            return ToolResponse(text=msg), 0.0, {}

    async def release(self, instance_id: str, **kwargs) -> None:
        if instance_id in self._instance_dict:
            del self._instance_dict[instance_id]


answer_format = """\nThe answer format must be: \\boxed{'The final answer goes here.'}"""


class CustomRLHFDataset(RLHFDataset):
    """Custom dataset class to process Maxwell-Jia/AIME_2024, yentinglin/aime_2025 datasets."""

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.data_files:
            # read parquet files and cache
            dataframe = datasets.load_dataset(parquet_file)["train"]
            data_source = "/".join(parquet_file.split("/")[-2:])
            if data_source in ["Maxwell-Jia/AIME_2024", "yentinglin/aime_2025"]:
                dataframe = dataframe.map(
                    self.map_fn, fn_kwargs={"data_source": data_source}, remove_columns=dataframe.column_names
                )
            else:
                dataframe = dataframe.map(self.map_fn2, num_proc=16)
            dataframes.append(dataframe)
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)

        print(f"dataset len: {len(self.dataframe)}")

    def map_fn(self, row: dict, *, data_source: str = None):
        if data_source == "Maxwell-Jia/AIME_2024":
            problem, answer = row["Problem"], row["Answer"]
        elif data_source == "yentinglin/aime_2025":
            problem, answer = row["problem"], row["answer"]

        prompt = problem + answer_format
        data = {
            "data_source": data_source.split("/")[1].lower(),  # aime_2024, aime_2025
            "prompt": [{"role": "user", "content": prompt}],
            "ability": "MATH",
            "reward_model": {"ground_truth": str(answer)},
            "agent_name": "tool_agent",
        }
        return data

    def map_fn2(self, row: dict):
        content = row["prompt"][0]["content"]
        row["prompt"][0]["content"] = content + answer_format
        row["agent_name"] = "tool_agent"
        return row


class SyntoolRLHFDataset(RLHFDataset):
    """将合成工具调用数据集转换为 RL 训练所需格式。"""

    @staticmethod
    def _normalize_func_schemas(func_schemas_raw):
        """
        统一把 func_schemas 变成 list，避免同一列中混用 list / dict / 标量导致 ArrowInvalid。
        """
        if func_schemas_raw is None:
            return []

        # 字符串：尝试 json 解析
        if isinstance(func_schemas_raw, str):
            try:
                value = json.loads(func_schemas_raw)
            except Exception:
                return []
            if isinstance(value, list):
                return value
            else:
                # dict / 标量 一律包成 list
                return [value]

        # 已经是 list
        if isinstance(func_schemas_raw, list):
            return func_schemas_raw

        # 其它（dict / int / float 等）包成 list
        return [func_schemas_raw]

    @staticmethod
    def _load_json_rows(file_path: str):
        """优先从本地 json/jsonl 读取，避免依赖 Arrow/DataFrame。"""
        file_path = str(file_path)

        # jsonl 按行解析
        if file_path.endswith(".jsonl"):
            rows = []
            with open(file_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except Exception as e:  # pragma: no cover - 仅日志告警
                        logger.warning("跳过无法解析的 jsonl 行 %s: %s", file_path, e)
            return rows

        # 普通 json：支持 list / dict 包裹
        if file_path.endswith(".json"):
            try:
                with open(file_path, "r", encoding="utf-8") as fh:
                    content = json.load(fh)
            except Exception as e:  # pragma: no cover - 仅日志告警
                logger.warning("读取 json 失败 %s: %s", file_path, e)
                return []

            if isinstance(content, list):
                return content

            if isinstance(content, dict):
                for key in ("data", "train", "examples", "items", "rows", "records"):
                    if isinstance(content.get(key), list):
                        return content[key]
                return [content]

        # 其它格式返回 None，后续 fallback 到 datasets.load_dataset
        return None

    def _read_files_and_tokenize(self):
        """改为直接使用 json/list，避免构造 Arrow DataFrame。"""
        processed_rows = []

        for parquet_file in self.data_files:
            # 1) 优先尝试本地 json/jsonl
            raw_rows = self._load_json_rows(parquet_file)

            # 2) 回退到 datasets.load_dataset（兼容 HF Hub / 脚本路径）
            if raw_rows is None:
                try:
                    print(parquet_file)
                    raw_ds = datasets.load_dataset(parquet_file, split="train")
                    raw_rows = list(raw_ds)
                except Exception as e:  # pragma: no cover - 仅日志告警
                    logger.error("加载数据集失败 %s: %s", parquet_file, e)
                    raise

            if raw_rows:
                print("raw dataset example from", parquet_file, ":", raw_rows[0])
            else:
                print("raw dataset example from", parquet_file, ": <empty>")

            for row in raw_rows:
                new_row = self.map_fn(row, len(processed_rows))
                processed_rows.append(new_row)

        # 直接存为 python list（天然 json 兼容），后续 __getitem__ 会做拷贝避免被修改
        self.dataframe = processed_rows
        print(f"syntool dataset len: {len(self.dataframe)}")

    def map_fn(self, row: dict, idx: int):
        data_source = row.get("data_source") or row.get("data") or "syntool"
        data_source = str(data_source)

        question = row.get("question") or row.get("prompt") or ""
        question = str(question)

        ability = row.get("ability", "tool_use")
        ability = str(ability)

        reward_model = row.get("reward_model", {})
        # 为了避免 reward_model 列类型乱掉，强制保持 dict，如果不是 dict 就包一层
        if not isinstance(reward_model, dict):
            reward_model = {"value": reward_model}

        extra_info = row.get("extra_info") or {}
        # extra_info 可能是字符串
        if isinstance(extra_info, str):
            try:
                extra_info = json.loads(extra_info)
            except Exception:
                extra_info = {}
        if not isinstance(extra_info, dict):
            # 极端情况下，统一成 dict
            extra_info = {"raw": extra_info}

        env = extra_info.get("env", "")
        env = str(env)

        func_schemas_raw = extra_info.get("func_schemas", "[]")
        func_schemas = self._normalize_func_schemas(func_schemas_raw)

        system_prefix = (
            "You are a helpful assistant that solves the task by calling the local_function_executor "
            "tool. Always read the function schemas and environment below, then invoke the function "
            "with the correct arguments. You may need multiple tool calls; wait for the tool response "
            "before continuing."
        )
        system_prompt = (
            f"{system_prefix}\n\n"
            f"Function schemas:\n{json.dumps(func_schemas, ensure_ascii=False, indent=2)}\n\n"
            f"Environment:\n```python\n{env}\n```"
        )

        # prompt 一律为 list[dict]
        prompt = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]

        # 复制一份 extra_info，避免直接在原 dict 上改（以防外部复用）
        extra_info_clean = dict(extra_info)

        # 统一覆写 / 填充我们需要的字段
        extra_info_clean["index"] = extra_info_clean.get("index", idx)
        extra_info_clean["env"] = env

        # 关键：func_schemas 在 extra_info 里统一成字符串，避免这里再混类型
        extra_info_clean["func_schemas"] = json.dumps(
            func_schemas, ensure_ascii=False
        )

        # tool_schemas 是我们已经规范好的 list
        extra_info_clean["tool_schemas"] = func_schemas

        extra_info_clean["need_tools_kwargs"] = True
        extra_info_clean["tools_kwargs"] = {
            "local_function_executor": {
                "create_kwargs": {
                    "env": env,
                }
            }
        }

        return {
            "data_source": data_source,        # str
            "prompt": prompt,                  # list[dict]
            "ability": ability,                # str
            "reward_model": reward_model,      # dict（统一封装过）
            "extra_info": extra_info_clean,    # dict，内部关键字段已规范
            "tool_schemas": func_schemas,      # list
            "agent_name": "tool_agent",        # str
        }




def compute_score(data_source, solution_str, ground_truth, extra_info):
    # use \\boxed{...} answer
    result = math_dapo.compute_score(solution_str, ground_truth, strict_box_verify=True)

    # encourage model to call tools
    num_turns = extra_info["num_turns"]
    if result["score"] < 0:
        tool_call_reward = (num_turns - 2) / 2 * 0.1
        result["score"] = min(-0.6, result["score"] + tool_call_reward)

    if result["pred"] is None:
        result["pred"] = ""

    return result


def compute_syntool_score(data_source: str, solution_str: str, ground_truth, extra_info=None):
    """简单的字符串包含匹配，命中任意 ground_truth 即给 1 分，否则 0 分。"""

    def _norm(text: str) -> str:
        return str(text).strip().lower()

    if isinstance(ground_truth, (list, tuple)):
        targets = [_norm(t) for t in ground_truth]
    else:
        targets = [_norm(ground_truth) if ground_truth is not None else ""]

    sol = _norm(solution_str)
    hit = any(t and t in sol for t in targets)
    score = 1.0 if hit else 0.0
    first_target = targets[0] if targets else ""
    return {"score": score, "target": first_target, "pred": solution_str}
