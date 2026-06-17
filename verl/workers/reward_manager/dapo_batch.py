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

from collections import defaultdict

import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager
import json
# from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import ProcessPoolExecutor, as_completed
import os

def _score_one_record(args):
    # 子进程执行的纯函数：只依赖轻量字段，避免大对象/状态
    compute_score_fn, record = args
    data_source = record["data_source"]
    result = compute_score_fn(
        data_source=data_source,
        solution_str=record["response_str"],
        ground_truth=record["ground_truth"],
        extra_info=record["extra_info"],
    )
    per_item_kv = {}
    if isinstance(result, dict):
        score = result.get("score", 0.0)
        per_item_kv.update(result)
    else:
        score = float(result)
        per_item_kv["acc"] = score
    return (record["i"], record["vlen"], float(score), per_item_kv, record)

@register("dapo_batch")
class DAPO_Batch_RewardManager(AbstractRewardManager):
    """The reward manager (multithreaded)."""

    def __init__(
        self,
        tokenizer,
        num_examine,
        compute_score=None,
        reward_fn_key="data_source",
        max_resp_len=None,
        overlong_buffer_cfg=None,
        num_workers: int | None = None,   # 新增：并发线程数
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key
        self.overlong_buffer_cfg = overlong_buffer_cfg
        self.max_resp_len = max_resp_len
        self.num_workers = num_workers or max(4, (os.cpu_count() or 8))  # 经验默认值

        if self.overlong_buffer_cfg is not None:
            assert self.max_resp_len is not None, (
                f"max_resp_len must be provided if {overlong_buffer_cfg=}, but got None"
            )
            assert self.max_resp_len >= self.overlong_buffer_cfg.len, (
                "max_resp_len must be larger than overlong_buffer.len"
            )

    def __call__(self, data: DataProto, return_dict: bool = False):
        if "rm_scores" in data.batch.keys():
            if return_dict:
                reward_extra_keys = data.meta_info.get("reward_extra_keys", [])
                reward_extra_info = {key: data.non_tensor_batch[key] for key in reward_extra_keys}
                return {"reward_tensor": data.batch["rm_scores"], "reward_extra_info": reward_extra_info}
            else:
                return data.batch["rm_scores"]

        # 防止内部库多线程与外层进程池过订阅
        try:
            import torch
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        # === 1) 预计算有效长度（向量化） ===
        # prompts/responses/attention_mask 通常是 [B, T]，这里逐条取长度，然后组批 decode
        items = []
        for i in range(len(data)):
            it = data[i]
            prompt_ids = it.batch["prompts"]
            attn = it.batch["attention_mask"]
            resp_ids = it.batch["responses"]

            prompt_len = prompt_ids.shape[-1]
            v_prompt_len = int(attn[:prompt_len].sum().item())
            v_resp_len = int(attn[prompt_len:].sum().item())

            # 仅保留有效 token 段，转 list 以便 batch_decode
            valid_prompt_ids = prompt_ids[-v_prompt_len:].tolist()
            valid_resp_ids = resp_ids[:v_resp_len].tolist()

            # ground truth & extra_info
            gt = self._extract_ground_truth(it)
            data_source = it.non_tensor_batch[self.reward_fn_key]
            extra_info = it.non_tensor_batch.get("extra_info", {})
            if isinstance(extra_info, str):
                try:
                    extra_info = json.loads(extra_info)
                except Exception:
                    extra_info = {}
            rollout_reward_scores = it.non_tensor_batch.get("reward_scores", {})
            extra_info = dict(extra_info)
            extra_info["rollout_reward_scores"] = rollout_reward_scores

            items.append({
                "i": i,
                "data_source": data_source,
                "valid_prompt_ids": valid_prompt_ids,
                "valid_resp_ids": valid_resp_ids,
                "ground_truth": gt,
                "extra_info": extra_info,
                "vlen": v_resp_len
            })

        # === 2) 批量解码（大幅减少 Python 循环开销） ===
        # 只解码 response 即可（多数评分仅依赖 response）；如果需要 prompt 也可以同法批量
        # 这里按长度分桶再 batch_decode，避免 O(N) 次 decode 的调度开销
        def batch_decode_by_buckets(list_of_idseqs, bucket_size=1024):
            texts = [None] * len(list_of_idseqs)
            # 简单分桶（也可按长度排序后再还原索引）
            for start in range(0, len(list_of_idseqs), bucket_size):
                sub = list_of_idseqs[start:start+bucket_size]
                texts_sub = self.tokenizer.batch_decode(sub, skip_special_tokens=True)
                texts[start:start+bucket_size] = texts_sub
            return texts

        response_idseqs = [r["valid_resp_ids"] for r in items]
        response_texts = batch_decode_by_buckets(response_idseqs, bucket_size=2048)

        # 可选：如果 compute_score 需要 prompt，一并批量解码
        # prompt_idseqs = [r["valid_prompt_ids"] for r in items]
        # prompt_texts = batch_decode_by_buckets(prompt_idseqs, bucket_size=2048)

        # 填回文本
        for rec, resp_str in zip(items, response_texts):
            # 去掉末尾 eos
            eos_token = getattr(self.tokenizer, "eos_token", None)
            if eos_token and isinstance(resp_str, str) and resp_str.endswith(eos_token):
                resp_str = resp_str[:-len(eos_token)]
            rec["response_str"] = resp_str
            # 如果需要打印 prompt 再解：rec["prompt_str"] = 对应的 prompt_texts[idx]

        # === 3) 进程池并行 compute_score（真正绕过 GIL） ===
        # 进程数建议与物理核相当：os.cpu_count() 或略少
        max_workers = self.num_workers or (os.cpu_count() or 8)
        futures = []
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            # 注意：把 self.compute_score 作为可序列化的可调用传给子进程；若闭包/绑定方法不可 picklable，需要改为顶层函数或 functools.partial
            args_iter = ((self.compute_score, {
                "i": r["i"],
                "vlen": r["vlen"],
                "data_source": r["data_source"],
                "response_str": r["response_str"],
                "ground_truth": r["ground_truth"],
                "extra_info": r["extra_info"],
            }) for r in items)
            futures = [ex.submit(_score_one_record, args) for args in args_iter]
            results = [f.result() for f in as_completed(futures)]

        # === 4) 聚合 & 限量打印（只在主进程做 I/O） ===
        results.sort(key=lambda x: x[0])  # 仍按 i 排序
        already_print = defaultdict(int)
        for i, vlen, score, per_item_kv, record in results:
            reward = score
            # 超长惩罚（在主进程做，避免传更多配置给子进程）
            if self.overlong_buffer_cfg and getattr(self.overlong_buffer_cfg, "enable", False):
                overlong_buffer_len = self.overlong_buffer_cfg.len
                expected_len = self.max_resp_len - overlong_buffer_len
                exceed_len = vlen - expected_len
                penalty_factor = self.overlong_buffer_cfg.penalty_factor
                overlong_reward = min(-exceed_len / overlong_buffer_len * penalty_factor, 0) if overlong_buffer_len > 0 else 0
                reward += overlong_reward
                if getattr(self.overlong_buffer_cfg, "log", False):
                    per_item_kv = dict(per_item_kv)
                    per_item_kv["overlong_reward"] = overlong_reward
                    per_item_kv["overlong"] = (overlong_reward < 0)

            if vlen > 0:
                reward_tensor[i, vlen - 1] = reward

            for k, v in per_item_kv.items():
                reward_extra_info[k].append(v)

            ds = record["data_source"]
            if already_print[ds] < self.num_examine:
                already_print[ds] += 1
                # 需要 prompt 时再批量解并打印；这里仅打印 response/gt/score
                print("[response]", record["response_str"])
                print("[ground_truth]", record["ground_truth"])
                if per_item_kv:
                    for key, value in per_item_kv.items():
                        print(f"[{key}]", value)
                else:
                    print("[score]", reward)

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        else:
            return reward_tensor

    def _safe_get_reward_ground_truth(self, reward_model_field):
        """
        从 reward_model_field 中安全提取 ground_truth：
        - 如果是 str，尝试 json.loads； 若解析为 dict 则取 dict.get("ground_truth")
        - 如果是 dict，直接取 dict.get("ground_truth")
        - 其它情况返回 None
        """
        if isinstance(reward_model_field, str):
            try:
                parsed = json.loads(reward_model_field)
            except Exception:
                return None
            if isinstance(parsed, dict):
                return parsed.get("ground_truth", None)
            return parsed
        elif isinstance(reward_model_field, dict):
            return reward_model_field.get("ground_truth", None)
        else:
            return None

    def _extract_ground_truth(self, item):
        """
        从 DataProto item 的 non_tensor_batch 中提取 reward_model.ground_truth（安全处理 str）
        """
        rm = item.non_tensor_batch.get("reward_model", None)
        return self._safe_get_reward_ground_truth(rm)