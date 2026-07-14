"""
Hyperparameters for HAPFL (Heterogeneity-aware Personalized FL).
Keep method-specific configs outside the global config.py.
"""

config = {
    # Model size candidates (scale hidden dim)
    "hapfl_model_rates": [0.5, 1.0],
    # Relative training time ratios per model size (align with model rates)
    "hapfl_model_time_ratios": [0.6, 1.0],
    # LiteModel size scale
    "hapfl_lite_rate": 0.5,
    # Total training intensity per round (sum of epochs across clients)
    "hapfl_total_intensity": 20,
    # Minimum local epochs per client
    "hapfl_min_epochs": 1,
    # Performance assessment epochs for LiteModel
    "hapfl_assess_epochs": 1,

    # Mutual learning (knowledge distillation) weights
    "hapfl_lambda1": 0.4,
    "hapfl_lambda2": 0.6,
    "hapfl_lambda3": 0.5,
    "hapfl_lambda4": 0.5,
    "hapfl_temperature": 2.0,

    # PPO-like controller settings
    "hapfl_gamma": 0.95,
    "hapfl_clip_eps": 0.2,
    "hapfl_actor_lr": 3e-4,
    "hapfl_critic_lr": 3e-4,
    "hapfl_buffer_size": 10,
    "hapfl_batch_size": 5,

    # Reward shaping
    "hapfl_md_max": 10.0,
    "hapfl_reward_smoothing": 0.0,
}


def get_param(args, name):
    val = getattr(args, name, None)
    if val is None:
        return config[name]
    return val
