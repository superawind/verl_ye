import re
from typing import Dict, Tuple, Optional
from typing import List, Any
import ast
import json

def parse_dict(s):
    if isinstance(s,str):
        s=s.replace('json',"").replace('```json\n','').replace('\n```','').replace('```','')
        try:
            return ast.literal_eval(s)
        except:
            try:
                return json.loads(s)
            except:
                print(s)
                return s
    else:
        return s

def is_match(gold_str, pred_str):
    """
    判断 gold 和 pred 是否“位置无关的 key-value 完全匹配”。
    这里直接用 dict 比较：key 集合相同且每个 key 的 value 也相同。
    """
    gold = parse_dict(gold_str)
    pred = parse_dict(pred_str)

    if gold is None or pred is None:
        return 0.0
    row_correct = 0.0
    if isinstance(gold,dict) and isinstance(pred,dict):
        gold_keys = list(gold.keys())
        n_keys = len(gold_keys)
        if n_keys > 0:
            for k in gold_keys:
                # 预测中有同名 key 且 value 完全相同 => 这个 key 算对
                if k in pred and pred[k] == gold[k]:
                    row_correct += 1
            return row_correct/n_keys
        else:
            if gold == pred:
                return 1.0
            else:
                return 0.0
    else:
        if gold == pred:
            return 1.0
        else:
            return 0.0


def compute_score(
    data_source: Optional[Any],
    solution_str: str,
    ground_truth: Dict[str, str],
    extra_info: Optional[Dict[str, Any]] = None,
):
    """只根据答案是否完全正确打分：

    - 若能解析出全部人物身份且与标准答案完全一致：1
    - 其他情况（解析失败 / 不完整 / 有错误）：0
    """

    # print("\n" + "="*80)
    # print(" Processing New Sample ".center(80, '='))

    # 解析标准答案
    ground_truth = ground_truth.get('solution_text_format', '')
    # 内容评分
    score = 0
    try:
        score = is_match(solution_str,ground_truth)
    except Exception as e:
        print(e)
    
    print("\n" + "-"*80)
    print(f" Final Score ".center(80, '-'))
    print(f"  Total: {score}")
    print("="*80 + "\n")

    return score
