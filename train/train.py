"""Train one skill with PPO from rsl_rl, then export it as a TorchScript skill file in skills/.

Run from the repository root, in the training environment:
    python train/train.py pick --envs 1024 --iterations 400
    python train/train.py place --envs 1024 --iterations 300

The rsl_rl settings are the pipeline guide's (Isaac Lab's Franka lift task, with observation normalization on).
Checkpoints are saved every 50 iterations under logs/train/<skill>/, and each one is also exported to
skills/<skill>-<iteration>.pt, so a good checkpoint can be kept even if a later one is worse.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from env import PickPlaceEnv  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from twin_tools.skill import check_skill  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def config(iterations: int, seed: int) -> dict:
    model = {"class_name": "MLPModel", "hidden_dims": [256, 128, 64], "activation": "elu", "obs_normalization": True}
    return {
        "seed": seed,
        "num_steps_per_env": 24,
        "max_iterations": iterations,
        "save_interval": 50,
        "check_for_nan": True,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "logger": "tensorboard",
        "actor": {**model, "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0}},
        "critic": dict(model),
        "algorithm": {
            "class_name": "PPO", "value_loss_coef": 1.0, "use_clipped_value_loss": True, "clip_param": 0.2,
            "entropy_coef": 0.006, "num_learning_epochs": 5, "num_mini_batches": 4, "learning_rate": 1e-4,
            "schedule": "adaptive", "gamma": 0.98, "lam": 0.95, "desired_kl": 0.01, "max_grad_norm": 1.0,
        },
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("skill", choices=["pick", "place"])
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--iterations", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--assist", type=float, default=0.0,
                   help="pick only: share of resets that start with the open jaws around the cube")
    a = p.parse_args()

    env = PickPlaceEnv(a.skill, num_envs=a.envs, device="cuda:0", seed=a.seed, assist=a.assist)
    log_dir = ROOT / "logs" / "train" / (a.skill + ("-assist" if a.assist else ""))
    runner = OnPolicyRunner(env, config(a.iterations, a.seed), log_dir=str(log_dir), device="cuda:0")

    skills = ROOT / "skills"
    done = 0
    while done < a.iterations:
        chunk = min(50, a.iterations - done)
        runner.learn(num_learning_iterations=chunk)
        done += chunk
        name = f"{a.skill}{'-assist' if a.assist else ''}-{done}.pt"
        runner.export_policy_to_jit(str(skills), name)
        rate = env.stats["success"] / max(env.stats["episodes"], 1)
        print(f"== iteration {done}: exported skills/{name}; success so far {rate:.3f}; "
              f"{check_skill(skills / name) or 'fits the interface'}")
        env.stats = {"success": 0.0, "episodes": 0.0, "nonfinite": 0.0}


if __name__ == "__main__":
    main()