set -x

export WANDB_MODE="online"
export CUDA_LAUNCH_BLOCKING=1
export WANDB_KEY="04b01529fb630482bdf2f363456479f197ac5694"
export WANDB_BASE_URL="https://api.bandw.top"
export HF_DATASETS_CACHE='/mnt/code/yehangcheng/cache_file/HF_DATASETS_CACHE'

# gsm8k_train_path=$HOME/data/gsm8k/train.parquet
# gsm8k_test_path=$HOME/data/gsm8k/test.parquet
# math_train_path=$HOME/data/math/train.parquet
# math_test_path=$HOME/data/math/test.parquet

# train_files="['$gsm8k_train_path', '$math_train_path']"
# test_files="['$gsm8k_test_path', '$math_test_path']"

# gsm8k_train_path=/mnt/code/yehangcheng/verl/examples/data_preprocess/gsm8k/train.parquet
# gsm8k_test_path=/mnt/code/yehangcheng/verl/examples/data_preprocess/gsm8k/test.parquet
# train_files="['$gsm8k_train_path']"
# test_files="['$gsm8k_test_path']"

math_train_path=/mnt/code/yehangcheng/sft_data/DAPO-Math-17k/data/dapo-math-17k-dup.parquet
math_test_path=/mnt/code/yehangcheng/sft_data/AIME-2024/data/aime-2024-dup.parquet

train_files="['$math_train_path']"
test_files="['$math_test_path']"


python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=512 \
    data.max_prompt_length=1536 \
    data.max_response_length=8192 \
    actor_rollout_ref.rollout.max_model_len=9728 \
    actor_rollout_ref.rollout.max_num_batched_tokens=9728 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=/opt/users/models/Qwen3-30B-A3B-Instruct-2507 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='verl_grpo_example_gsm8k_math' \
    trainer.experiment_name='qwen2_7b_function_rm' \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=20000 \
    trainer.test_freq=10 \
    trainer.total_epochs=15 $@