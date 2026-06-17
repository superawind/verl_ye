import re
from typing import Dict, Tuple, Optional
from typing import List, Any
import json
import ast

def extract_solution(solution_str: str) -> Tuple[Optional[str], str]:
    """从模型输出中抽取 <answer>...</answer> 的内容。
    （当前版本只用于打印和调试，并不参与打分逻辑）

    Args:
        solution_str: 模型原始输出字符串
    Returns:
        (最终答案文本或None, 原始字符串)
    """
    answer_pattern = r'<answer>(.*?)</answer>'
    matches = list(re.finditer(answer_pattern, solution_str, re.DOTALL))

    if not matches:
        print("[Error] No valid <answer>...</answer> tags found")
        return None, solution_str

    # 取最后一个 <answer>...</answer>
    final_answer = matches[-1].group(1).strip()
    return final_answer, solution_str


def validate_response_structure(processed_str: str) -> bool:
    """校验是否存在且仅存在一对 <answer>...</answer>，并检查顺序与配对。"""
    print("\n[Structure Validation]")
    validation_passed = True

    count_answer_start = processed_str.count('<answer>')
    count_answer_end = processed_str.count('</answer>')
    first_start = processed_str.find('<answer>')
    first_end = processed_str.find('</answer>')

    print(f"  <answer>: count={count_answer_start}, position={first_start}")
    print(f"  </answer>: count={count_answer_end}, position={first_end}")

    # 要求：恰好一对 <answer> 和 </answer>
    if count_answer_start != 1 or count_answer_end != 1:
        print("  [Error] There must be exactly one pair of <answer> and </answer>.")
        validation_passed = False

    # 顺序检查
    if first_start == -1 or first_end == -1 or first_start > first_end:
        print("  [Error] Incorrect order or missing tags for <answer>...</answer>.")
        validation_passed = False

    if validation_passed:
        print("  Answer tag validation passed")

    return validation_passed


def has_content_before_answer(processed_str: str) -> bool:
    """检查 <answer> 之前是否有非空白内容。"""
    idx = processed_str.find('<answer>')
    if idx == -1:
        # 连 <answer> 都没有，结构本身就错误了，这里直接返回 False
        return False

    prefix = processed_str[:idx]
    # 去掉空白字符后，必须还剩下东西
    has_content = prefix.strip() != ""
    print(f"\n[Pre-answer Content Check]")
    print(f"  Prefix before <answer>: {repr(prefix)}")
    print(f"  Has non-whitespace content before <answer>? {'YES' if has_content else 'NO'}")
    return has_content


def remove_answer_tags(processed_str: str) -> str:
    """去掉字符串中的 <answer> 和 </answer> 标签。"""
    no_tags = processed_str.replace('<answer>', '').replace('</answer>', '')
    return no_tags


def _strip_code_fence(s: str) -> str:
    if not s:
        return s

    s = s.strip()

    # 去掉前面的 ```json / ``` / '''json / ''' / """json / """
    s = re.sub(r"^(```|'''|\"\"\")(json)?\s*", "", s, flags=re.IGNORECASE)

    # 去掉末尾的 ``` / ''' / """
    s = re.sub(r"\s*(```|'''|\"\"\")$", "", s)

    return s.strip()


def compute_score(
    data_source: Optional[Any],
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Optional[Dict[str, Any]] = None,
):
    """根据格式 + 最终整体字符串是否与标准答案一致打分。"""

    print("\n" + "=" * 80)
    print(" Processing New Sample ".center(80, '='))

    # 打印一下模型原始输出 & 抽取的 answer 内容（仅用于调试）
    answer_text, processed_str = extract_solution(solution_str)
    print(f"\n[Model Response]\n{processed_str}")
    print(f"\n[Extracted <answer> Content]\n{answer_text}")

    # 1. 结构验证（只有一对 <answer>...</answer> 且顺序正确）
    format_correct = validate_response_structure(processed_str)

    # 2. 检查 <answer> 前是否有非空白内容
    pre_content_ok = has_content_before_answer(processed_str)

    format_reward = 0.0
    if not format_correct:
        print("  -> FAIL: invalid <answer> tag structure.")
    else:
        format_reward += 0.1

    if not pre_content_ok:
        print("  -> FAIL: no content before <answer> tag.")
    else:
        format_reward += 0.2
    
    # 3. 去掉所有 <answer> 和 </answer> 标签
    try:
        detag_str = remove_answer_tags(answer_text).strip()
    except:
        return format_reward
    
    gt_text = ground_truth.get('solution_text_format', '')
    gt_text = gt_text.strip()

    # 新增：去掉可能的 ```json / '''json 等代码块包裹
    detag_str_clean = _strip_code_fence(detag_str)

    print("\n[Detagged Comparison]")
    print("  Detagged model output (raw):")
    print(f"  >>> {repr(detag_str)}")
    print("  Detagged model output (cleaned):")
    print(f"  >>> {repr(detag_str_clean)}")
    print("  Ground truth:")
    print(f"  >>> {repr(gt_text)}")
    
    gt_json = json.loads(gt_text)

    correctness_reward = 0.0

    # 先用 json.loads 尝试解析 cleaned 之后的字符串
    try:
        pred_json = json.loads(detag_str_clean)
    except Exception:
        # 如果失败，再尝试 ast.literal_eval
        try:
            pred_json = ast.literal_eval(detag_str_clean)
        except Exception:
            # 仍然失败，则不给正确性奖励，只返回格式奖励
            return format_reward
    
    if gt_json == pred_json:
        correctness_reward = 0.7

    reward = correctness_reward + format_reward

    print(f"  Reward: {reward}")
    print("=" * 80 + "\n")

    return reward
