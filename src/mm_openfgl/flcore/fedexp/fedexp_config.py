"""
Default hyperparameters for FedExP (adaptive extrapolated FedAvg).

These values mirror the reference implementation but live outside the
global CLI parser to avoid cluttering shared configs.
"""

config = {
	# Decay applied to epsilon each round for stability
	"fedexp_decay": 0.998,
	# Numerical safeguard used in adaptive global LR computation
	"fedexp_epsilon": 1e-3,
	# Lower bound on adaptive global LR (falls back to FedAvg-like step)
	"fedexp_min_global_lr": 1.0,
	# Optional upper bound on adaptive global LR (infinity disables the cap)
	"fedexp_max_global_lr": float("inf"),
	# Proxy local LR used to scale client deltas when estimating gradients;
	# set to None to auto-fallback to args.lr
	"fedexp_local_lr": None,
}


def get_param(args, name):
	"""Retrieve a FedExP hyperparameter from args or fallback config."""
	val = getattr(args, name, None)
	if val is None:
		return config[name]
	return val

