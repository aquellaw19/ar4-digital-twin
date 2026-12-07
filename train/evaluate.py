"""Run the plan pick then place on many worlds and judge each episode, the way the course's evaluation does.

The plan comes from pddl/: pick, then place. The executor runs each skill for up to ACTION_TIMEOUT_S, refuses an
action whose precondition is false, and counts an action as done when its effect has held for HOLD_S. The judge decides
each episode from the simulation state with the predicates in predicates.py (the same module training uses), never from
the skills' own signals. An episode succeeds when the cube is in the box and the gripper is empty.

Run from the repository root, in the training environment, with a pick and a place skill file:
    python train/evaluate.py skills/pick-300.pt skills/place-250.pt --worlds 512
"""

import argparse
import datetime as dt
import sys
from pathlib import Path

import torch
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))

import predicates as P  # noqa: E402
from env import CONTROL_HZ, DT, HOLD_STEPS, JAW_RAMP_S, STROKE, SUBSTEPS, TWIN, PickPlaceEnv  # noqa: E402
from twin_tools.skill import load_skill  # noqa: E402
from twin_tools.task import ACTION_TIMEOUT_S, PRACTICE_SEED  # noqa: E402

TIMEOUT = round(ACTION_TIMEOUT_S * CONTROL_HZ)
ROOT = Path(__file__).resolve().parent.parent


def physics(env: PickPlaceEnv, a: torch.Tensor) -> None:
    """One control step: the skill interface's relative arm targets and the per-physics-step jaw ramp."""
    a = torch.clamp(a, -1.0, 1.0)
    env.arm_target = torch.clamp(env.arm_target + a[:, :6] * env.vmax / CONTROL_HZ, env.lower, env.upper)
    env.jaw_goal = torch.where(a[:, 6] >= 0, torch.full_like(env.jaw_goal, STROKE), torch.zeros_like(env.jaw_goal))
    target = wp.to_torch(env.control.joint_target_q)
    target[env.arm_t] = env.arm_target
    rate = STROKE / JAW_RAMP_S * DT
    for _ in range(SUBSTEPS):
        env.jaw_target = env.jaw_target + torch.clamp(env.jaw_goal - env.jaw_target, -rate, rate)
        target[env.jaw_t] = env.jaw_target.unsqueeze(1).expand(-1, 2)
        env.solver.step(env.states[0], env.states[1], env.control, None, DT)
        env.states.reverse()
    env.last_action = a


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("pick")
    p.add_argument("place")
    p.add_argument("--worlds", type=int, default=512)
    a = p.parse_args()

    env = PickPlaceEnv("pick", num_envs=a.worlds, device="cuda:0", seed=PRACTICE_SEED)  # resets into pick's start
    pick, place = load_skill(a.pick, "cuda:0"), load_skill(a.place, "cuda:0")
    n = a.worlds
    phase = torch.zeros(n, dtype=torch.long, device=env.device)   # 0 pick, 1 place, 2 succeeded, 3 failed
    steps = torch.zeros(n, dtype=torch.long, device=env.device)
    held = torch.zeros(n, dtype=torch.long, device=env.device)
    picked = torch.zeros(n, dtype=torch.bool, device=env.device)

    s = env._scene()
    pre = P.on(s["cube_pos"], s["cube_quat"], s["cube_vel"]) & env._predicates(s)["empty"]
    print(f"pick's precondition (on, gripper-empty) holds in {int(pre.sum())} of {n} worlds")
    phase[~pre] = 3

    while bool((phase < 2).any()):
        obs = env._obs(env._scene())
        act = torch.where((phase == 0).unsqueeze(1), pick(obs), place(obs))
        act = torch.where((phase >= 2).unsqueeze(1), torch.zeros_like(act), act)
        physics(env, act)
        s = env._scene()
        pred = env._predicates(s)
        steps += 1
        effect = torch.where(phase == 0, pred["holding"], pred["inside"] & pred["empty"])
        held = torch.where(effect & (phase < 2), held + 1, torch.zeros_like(held))
        finite = torch.isfinite(env._obs(s)).all(dim=1)
        done = held >= HOLD_STEPS
        placed = (phase == 1) & done          # decided before any world switches to place this step
        # pick done: hand over to place, whose precondition is holding; targets restart at the arm's position
        to_place = (phase == 0) & done
        if bool(to_place.any()):
            ok = to_place & pred["holding"]
            env.arm_target[ok] = s["arm_q"][ok]
            env.last_action[ok] = 0.0
            phase[ok], steps[ok], held[ok] = 1, 0, 0
            picked |= ok
            phase[to_place & ~ok] = 3
        phase[placed] = 2
        phase[(phase < 2) & ((steps >= TIMEOUT) | ~finite)] = 3

    success = float((phase == 2).float().mean())
    pick_rate = float(picked.float().mean())
    print(f"pick succeeded in {int(picked.sum())} of {n} episodes ({pick_rate:.3f})")
    print(f"{a.pick} + {a.place}: {int((phase == 2).sum())} of {n} episodes succeeded, success rate {success:.3f}")
    write_page(a.pick, a.place, n, int(pre.sum()), int(picked.sum()), int((phase == 2).sum()))


def write_page(pick: str, place: str, n: int, started: int, picked: int, succeeded: int) -> None:
    """The judge's Evaluation page in the kDB: which skills ran, on how many worlds, and how many succeeded."""
    root = ROOT / "kdb"
    name = f"{Path(pick).stem}+{Path(place).stem}"
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    page = root / "evaluations" / f"{name}.md"
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(
        "---\n"
        f"type: Evaluation\ntitle: Evaluation of {name}\n"
        f"skills: [{pick}, {place}]\nseed: {PRACTICE_SEED}\nepisodes: {n}\n"
        f"success_rate: {succeeded / n}\npick_success_rate: {picked / n}\n"
        f"generated: {{by: train/evaluate.py, at: '{now}'}}\n"
        "---\n\n"
        f"# Evaluation of {name}\n\n"
        f"- plan: pick then place, from pddl/problem.pddl\n"
        f"- worlds: {n}, seed {PRACTICE_SEED}\n"
        f"- pick's precondition held at the start: {started}\n"
        f"- pick succeeded: {picked} ({picked / n:.3f})\n"
        f"- cube in the box with the gripper empty: {succeeded} ({succeeded / n:.3f})\n",
        encoding="utf-8")
    listed = sorted(p.relative_to(root).as_posix() for p in root.glob("*/*.md")
                    if p.parent.name not in ("documents", "annotated", "found"))
    (root / "index.md").write_text("# AR4 kDB\n\n" + "".join(f"- [{r}]({r})\n" for r in listed), encoding="utf-8")
    print(f"wrote kdb/evaluations/{name}.md")


if __name__ == "__main__":
    main()
