import sys
sys.path.append('/mnt/code/yehangcheng/verl/recipe')
sys.path.append('/mnt/code/yehangcheng/verl/recipe/code_r1_reward')
sys.path.append('/mnt/code/yehangcheng/verl/recipe/logic_rl')
sys.path.append('/mnt/code/yehangcheng/verl/recipe/insturct_following')
sys.path.append('/mnt/code/yehangcheng/verl/recipe/math_dapo')
from insturct_following.reward_function import instruction_following_reward_function as if_reward_func
from logic_rl.reward_fn import compute_score as logic_reward_func
from math_dapo.math_dapo_func import compute_score as math_reward_func
from code_r1_reward.rllm_code_reward import rllm_reward_fn_code as code_reward_func
from typing import Dict, List, Any, Optional



def compute_score(
    data_source: Optional[Any],
    solution_str: str,
    ground_truth: Optional[Any] = None,
    extra_info: Optional[Dict[str, Any]] = None,
    **kwargs
) -> float:
    if data_source == 'math_dapo':
        reward = math_reward_func(data_source,solution_str,ground_truth,extra_info, **kwargs)['score']
    elif data_source == 'instruction_following':
        reward = if_reward_func(data_source,solution_str,ground_truth,extra_info, **kwargs)
    elif  data_source == 'logic_rl':
        reward = logic_reward_func(data_source,solution_str,ground_truth,extra_info, **kwargs)
    elif  data_source in ['livecodebench','primeintellect','taco']:
        reward = code_reward_func(data_source,solution_str,ground_truth,extra_info, **kwargs)
    else:
        raise NotImplementedError(f"Reward function is not implemented for {data_source=}")
    return reward