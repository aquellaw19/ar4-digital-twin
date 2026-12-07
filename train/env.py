"""The vectorized pick and place environment for rsl_rl: many copies of one world, the AR4 twin from twin/build.py on
a table with the course's cube and box, stepped together one control step (20 physics steps) at a time.

The settings follow docs/pipeline-guide.md: a 1 ms physics step, 50 Hz control, MuJoCo's GPU solver with an elliptic
friction cone, a stiff contact (time constant 2 ms), friction 0.8, position drives with the guide's gains, relative arm
targets and a jaw target that ramps at every physics step. Two simplifications, for time: the control step's physics
steps run in a Python loop rather than one CUDA graph, and place's reset closes the jaws with gravity on, from 1.5 mm
off the cube, which takes about 25 ms.

The observation and action follow twin_tools.skill; the task (cube, box, placements, HOLD_S) is twin_tools.task.
"""

import importlib.util
import math
from pathlib import Path

import numpy as np
import torch
import warp as wp
from tensordict import TensorDict

import newton
from rsl_rl.env import VecEnv
from twin_tools import dh
from twin_tools.kdb import si
from twin_tools.skill import ACT_DIM, CONTROL_HZ, JAW_RAMP_S, OBS_DIM
from twin_tools.task import (BOX_ABS_Y, BOX_INNER, BOX_MASS, BOX_WALL_HEIGHT, BOX_WALL_THICKNESS, BOX_X, CUBE_EDGE,
                             CUBE_FRICTION, CUBE_MASS, HOLD_S, TABLE_Z, sample_placements)

import predicates as P

ROOT = Path(__file__).resolve().parent.parent
DT = 1e-3                        # s, physics step
SUBSTEPS = round(1 / (CONTROL_HZ * DT))  # 20 physics steps per control step
EPISODE_S = 5.0
CONTACT_TIMECONST, CONTACT_DAMPRATIO = 2e-3, 1.0
HOLD_STEPS = round(HOLD_S * CONTROL_HZ)  # 25 control steps
SETTLE_STEPS = 10                # place: control steps at the start of an episode that ignore the policy
HOME = (0.30, 0.0, 0.20)         # pick starts with the grasp frame pointing down here (m)
JOINTS = [f"J{n}" for n in range(1, 7)]
REACH_ABOVE = 0.0075             # m: pick reaches for this far above the cube's center (see the reward)


def load_twin():
    spec = importlib.util.spec_from_file_location("twin_build", ROOT / "twin" / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TWIN = load_twin()
ROWS = [dh.row(f"joints/j{n}.md") for n in range(1, 7)]
LOWER = np.array([si(f"joints/j{n}.md", "lower_limit") for n in range(1, 7)])
UPPER = np.array([si(f"joints/j{n}.md", "upper_limit") for n in range(1, 7)])
VMAX = np.array([si(f"joints/j{n}.md", "velocity_limit") for n in range(1, 7)])
STROKE = si(TWIN.GRIPPER, "jaw_stroke")
# The grasp frame in DH frame 6: the gripper is mounted size/2 out along z, and the grasp point is GRASP_Z further.
GRASP_IN_6 = np.eye(4)
GRASP_IN_6[2, 3] = si("links/link-6.md", "size") / 2 + TWIN.GRASP_Z
JAW_REACH = (TWIN.JAW[1], TWIN.BASE[2] * 2, TWIN.BASE[2] * 2 + TWIN.JAW[2] * 2)  # jaw face extent in the gripper frame


def grasp_pose(q) -> np.ndarray:
    """The grasp frame in the world at arm joint positions q (6,), as a 4x4 matrix."""
    return np.asarray(dh.frames(ROWS, list(q))[6]) @ GRASP_IN_6


def solve_ik(position, yaw: float, tries: int = 40, seed: int = 0):
    """Arm joint positions that put the grasp frame at position, pointing down, turned by yaw about the vertical.
    Damped least squares on a numerical Jacobian, from several random starts. Returns (q, error in m and rad)."""
    c, s = math.cos(yaw), math.sin(yaw)
    target = np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])  # x at yaw, z down
    rng = np.random.default_rng(seed)

    def error(q):
        T = grasp_pose(q)
        rot = 0.5 * sum(np.cross(T[:3, i], target[:, i]) for i in range(3))
        return np.concatenate([np.asarray(position) - T[:3, 3], rot])

    best, best_err = None, np.inf
    for _ in range(tries):
        q = rng.uniform(LOWER, UPPER) * 0.5
        for _ in range(200):
            e = error(q)
            J = np.zeros((6, 6))
            for i in range(6):
                dq = np.zeros(6)
                dq[i] = 1e-6
                J[:, i] = (e - error(q + dq)) / 1e-6
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), LOWER, UPPER)
        err = np.linalg.norm(error(q))
        if err < best_err:
            best, best_err = q, err
        if best_err < 1e-4:
            break
    return best, best_err


def yaw_quat(yaw: float):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def matrix_quat(R) -> np.ndarray:
    q = wp.quat_from_matrix(wp.mat33(*[float(x) for x in np.asarray(R).flatten()]))
    return np.array([q[0], q[1], q[2], q[3]])


def build_world() -> newton.ModelBuilder:
    """One world: the twin, the cube and the box. The table is the ground plane, added once for all worlds."""
    world = newton.ModelBuilder()
    TWIN.build(world)
    h = CUBE_EDGE / 2
    cube = world.add_body(xform=wp.transform((0.3, 0.0, h), wp.quat_identity()), label="cube")
    world.add_shape_box(cube, hx=h, hy=h, hz=h, cfg=newton.ModelBuilder.ShapeConfig(
        density=CUBE_MASS / CUBE_EDGE**3, mu=CUBE_FRICTION, gap=0.005))
    # The box: a floor and four walls on one body whose origin is the center of the floor's bottom face.
    w, inner, height = BOX_WALL_THICKNESS, BOX_INNER, BOX_WALL_HEIGHT
    outer = inner / 2 + w
    parts = [((0.0, 0.0, w / 2), (outer, outer, w / 2))]
    for sx in (1.0, -1.0):
        parts.append(((sx * (inner / 2 + w / 2), 0.0, height / 2), (w / 2, outer, height / 2)))
        parts.append(((0.0, sx * (inner / 2 + w / 2), height / 2), (inner / 2, w / 2, height / 2)))
    volume = sum(8 * a * b * c for _, (a, b, c) in parts)
    box = world.add_body(xform=wp.transform((0.3, 0.2, 0.0), wp.quat_identity()), label="box")
    cfg = newton.ModelBuilder.ShapeConfig(density=BOX_MASS / volume, mu=CUBE_FRICTION, gap=0.005)
    for (x, y, z), (a, b, c) in parts:
        world.add_shape_box(box, xform=wp.transform((x, y, z), wp.quat_identity()), hx=a, hy=b, hz=c, cfg=cfg)
    return world


class PickPlaceEnv(VecEnv):
    def __init__(self, skill: str, num_envs: int = 1024, device: str = "cuda:0", seed: int = 0, assist: float = 0.0):
        assert skill in ("pick", "place")
        self.skill, self.num_envs, self.device = skill, num_envs, device
        self.assist = assist  # pick: the share of resets that start with the open jaws around the cube
        self.num_actions = ACT_DIM
        self.max_episode_length = int(EPISODE_S * CONTROL_HZ)
        self.cfg = {"skill": skill, "num_envs": num_envs}
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        world = build_world()
        self.local_body = {label: i for i, label in enumerate(world.body_label)}
        self.local_joint = {label: i for i, label in enumerate(world.joint_label)}
        nb, nj = world.body_count, world.joint_count
        main = newton.ModelBuilder()
        main.replicate(world, num_envs)
        main.add_ground_plane(height=TABLE_Z, cfg=newton.ModelBuilder.ShapeConfig(mu=CUBE_FRICTION, gap=0.005))
        self.model = model = main.finalize(device=device)
        self._set_contacts_and_drives()
        self.solver = newton.solvers.SolverMuJoCo(model, cone="elliptic", impratio=10.0, nconmax=128, njmax=256)
        self.states = [model.state(), model.state()]
        self.control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.states[0])

        # Index tensors into the flat arrays, one row per world.
        w = torch.arange(num_envs, device=device)
        q_start = torch.tensor(model.joint_q_start.numpy(), device=device)
        qd_start = torch.tensor(model.joint_qd_start.numpy(), device=device)
        t_start = torch.tensor(model.joint_target_q_start.numpy(), device=device)
        joint = lambda label: w * nj + self.local_joint[label]
        self.body = {k: w * nb + self.local_body[k] for k in ("gripper_base", "cube", "box")}
        arm = torch.stack([joint(j) for j in JOINTS], dim=1)
        jaws = torch.stack([joint("JAW1"), joint("JAW2")], dim=1)
        self.arm_q, self.arm_qd, self.arm_t = q_start[arm], qd_start[arm], t_start[arm]
        self.jaw_q, self.jaw_qd, self.jaw_t = q_start[jaws], qd_start[jaws], t_start[jaws]
        cube_j, box_j = joint("cube_free_joint"), joint("box_free_joint")
        self.cube_q = q_start[cube_j].unsqueeze(1) + torch.arange(7, device=device)
        self.cube_qd = qd_start[cube_j].unsqueeze(1) + torch.arange(6, device=device)
        self.box_q = q_start[box_j].unsqueeze(1) + torch.arange(7, device=device)
        self.box_qd = qd_start[box_j].unsqueeze(1) + torch.arange(6, device=device)

        f = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
        self.lower, self.upper, self.vmax = f(LOWER), f(UPPER), f(VMAX)
        self.arm_target = torch.zeros(num_envs, 6, device=device)
        self.jaw_target = torch.zeros(num_envs, device=device)
        self.jaw_goal = torch.zeros(num_envs, device=device)
        self.last_action = torch.zeros(num_envs, ACT_DIM, device=device)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.success_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.stats = {"success": 0.0, "episodes": 0.0, "nonfinite": 0.0}

        print("solving IK for the start poses ...")
        self.home, err = solve_ik(HOME, 0.0)
        print(f"  home pose error {err:.2e}")
        if skill == "place":
            self._place_grid()
        if skill == "pick" and assist > 0:
            self._assist_grid()
        self.reset(torch.ones(num_envs, dtype=torch.bool, device=device))

    # ---- setup ----
    def _set_contacts_and_drives(self):
        m = self.model
        ke = 1.0 / (CONTACT_TIMECONST * CONTACT_DAMPRATIO) ** 2
        for array, value in ((m.shape_material_mu, CUBE_FRICTION), (m.shape_material_ke, ke),
                             (m.shape_material_kd, 2.0 / CONTACT_TIMECONST)):
            a = array.numpy()
            a[:] = value
            array.assign(a)
        labels, qd_start = m.joint_label, m.joint_qd_start.numpy()
        effort, velocity = m.joint_effort_limit.numpy(), m.joint_velocity_limit.numpy()
        mode, kp, kd = m.joint_target_mode.numpy(), m.joint_target_ke.numpy(), m.joint_target_kd.numpy()
        for j, label in enumerate(labels):
            if label in JOINTS or label in ("JAW1", "JAW2"):
                d = qd_start[j]
                mode[d] = int(newton.JointTargetMode.POSITION)
                kp[d] = effort[d] / (0.05 if label in JOINTS else 1e-3)
                kd[d] = effort[d] / velocity[d]
        m.joint_target_mode.assign(mode)
        m.joint_target_ke.assign(kp)
        m.joint_target_kd.assign(kd)

    def _place_grid(self):
        """Arm poses with the grasp frame pointing down over the cube's x and y ranges and heights up to 0.20 m."""
        floor = TABLE_Z + 0.022 + CUBE_EDGE / 2  # the cube's bottom 22 mm up: 10 mm for holding plus 12 mm of sag
        poses = []
        for x in np.linspace(0.25, 0.35, 3):
            for y in np.linspace(-0.15, 0.15, 5):
                for z in np.linspace(floor, 0.20, 3):
                    q, err = solve_ik((x, y, z), 0.0)
                    if err < 5e-3:
                        poses.append(q)
        print(f"  place grid: {len(poses)} of 45 poses reached")
        self.grid = np.array(poses)

    def _assist_grid(self):
        """Arm poses with the grasp frame pointing down 30 mm above the table, low enough that a cube on the table
        sits between the open jaws, over the cube's x and y ranges."""
        poses = []
        for x in np.linspace(0.25, 0.35, 3):
            for y in np.linspace(-0.15, 0.15, 5):
                q, err = solve_ik((x, y, TABLE_Z + 0.03), 0.0)
                if err < 5e-3:
                    poses.append(q)
        print(f"  pick assist grid: {len(poses)} of 15 poses reached")
        self.assist_grid = np.array(poses)

    # ---- views of the simulation ----
    def _views(self):
        s = self.states[0]
        return (wp.to_torch(s.joint_q), wp.to_torch(s.joint_qd), wp.to_torch(s.body_q), wp.to_torch(s.body_qd))

    def _scene(self):
        q, qd, body_q, body_qd = self._views()
        g = body_q[self.body["gripper_base"]]
        c = body_q[self.body["cube"]]
        b = body_q[self.body["box"]]
        return dict(arm_q=q[self.arm_q], arm_qd=qd[self.arm_qd], jaw_q=q[self.jaw_q], jaw_qd=qd[self.jaw_qd],
                    gripper_pos=g[:, :3], gripper_quat=g[:, 3:], cube_pos=c[:, :3], cube_quat=c[:, 3:],
                    cube_vel=body_qd[self.body["cube"]][:, :3], box_pos=b[:, :3], box_quat=b[:, 3:])

    def _grasp(self, s):
        offset = torch.tensor([0.0, 0.0, TWIN.GRASP_Z], device=self.device).expand(self.num_envs, 3)
        return s["gripper_pos"] + P.rotate(s["gripper_quat"], offset), s["gripper_quat"]

    def _obs(self, s):
        grasp_pos, grasp_quat = self._grasp(s)
        jaw_open = s["jaw_q"].sum(dim=1, keepdim=True)
        obs = torch.cat([s["arm_q"], s["arm_qd"], jaw_open, grasp_pos, grasp_quat, s["cube_pos"], s["cube_quat"],
                         s["box_pos"], self.last_action], dim=1)
        assert obs.shape[1] == OBS_DIM
        return obs

    def _predicates(self, s):
        args = (s["cube_pos"], s["cube_quat"], s["gripper_pos"], s["gripper_quat"], s["jaw_q"], TWIN.CLOSED_GAP, JAW_REACH)
        return dict(holding=P.holding(*args), empty=P.gripper_empty(*args),
                    inside=P.inside(s["cube_pos"], s["cube_quat"], s["cube_vel"], s["box_pos"], s["box_quat"]))

    # ---- rsl_rl interface ----
    def get_observations(self) -> TensorDict:
        return TensorDict({"policy": torch.nan_to_num(self._obs(self._scene()))}, batch_size=[self.num_envs])

    def step(self, actions: torch.Tensor):
        a = torch.clamp(actions, -1.0, 1.0)
        settling = (self.episode_length_buf < SETTLE_STEPS) if self.skill == "place" else torch.zeros_like(self.success_count, dtype=torch.bool)
        move = torch.where(settling.unsqueeze(1), torch.zeros_like(a[:, :6]), a[:, :6])
        self.arm_target = torch.clamp(self.arm_target + move * self.vmax / CONTROL_HZ, self.lower, self.upper)
        jaw_cmd = torch.where(settling, torch.full_like(a[:, 6], -1.0), a[:, 6])
        self.jaw_goal = torch.where(jaw_cmd >= 0, torch.full_like(self.jaw_goal, STROKE), torch.zeros_like(self.jaw_goal))
        target = wp.to_torch(self.control.joint_target_q)
        target[self.arm_t] = self.arm_target
        rate = STROKE / JAW_RAMP_S * DT
        for _ in range(SUBSTEPS):
            self.jaw_target = self.jaw_target + torch.clamp(self.jaw_goal - self.jaw_target, -rate, rate)
            target[self.jaw_t] = self.jaw_target.unsqueeze(1).expand(-1, 2)
            self.solver.step(self.states[0], self.states[1], self.control, None, DT)
            self.states.reverse()

        s = self._scene()
        obs = self._obs(s)
        pred = self._predicates(s)
        grasp_pos, _ = self._grasp(s)
        low = P.lowest(s["cube_pos"], s["cube_quat"])
        action_rate = ((a - self.last_action) ** 2).sum(dim=1)
        joint_vel = (s["arm_qd"] ** 2).sum(dim=1) + (s["jaw_qd"] ** 2).sum(dim=1)
        if self.skill == "pick":
            # Reach for a point 7.5 mm above the cube's center, not the center itself. With this twin's jaws, a
            # grasp frame at the cube's center would put the jaw tips 7.5 mm into the table, so the reaching
            # reward pushed the gripper down into the table and knocked cubes away. At this point the jaw tips just
            # reach the table, and the cube's center lies between the jaw faces (holding needs that).
            reach = s["cube_pos"] + torch.tensor([0.0, 0.0, REACH_ABOVE], device=self.device)
            d = (grasp_pos - reach).norm(dim=1)
            reward = (1.0 * (1 - torch.tanh(d / 0.1)) + 15.0 * (low > TABLE_Z + 0.04).float()
                      + 20.0 * pred["holding"].float())
            done_now = pred["holding"]
        else:
            goal = s["box_pos"] + torch.tensor([0.0, 0.0, 0.08], device=self.device)
            d = (s["cube_pos"] - goal).norm(dim=1)
            local = P.unrotate(s["box_quat"], s["cube_pos"] - s["box_pos"])
            over = (local[:, :2].abs() < BOX_INNER / 2).all(dim=1) & (low < s["box_pos"][:, 2] + BOX_WALL_HEIGHT)
            placed = pred["inside"] & pred["empty"]
            reward = (16.0 * (1 - torch.tanh(d / 0.3)) + 5.0 * (1 - torch.tanh(d / 0.05))
                      + 10.0 * (over & pred["empty"]).float() + 20.0 * placed.float())
            done_now = placed
        reward = (reward - 1e-4 * action_rate - 1e-4 * joint_vel) * (1.0 / CONTROL_HZ)
        reward = torch.where(settling, torch.zeros_like(reward), reward)
        self.last_action = a

        self.episode_length_buf += 1
        self.success_count = torch.where(done_now & ~settling, self.success_count + 1, torch.zeros_like(self.success_count))
        success = self.success_count >= HOLD_STEPS
        timeout = self.episode_length_buf >= self.max_episode_length
        lost = s["cube_pos"].norm(dim=1) > 1.0
        nonfinite = ~torch.isfinite(obs).all(dim=1)
        dones = success | timeout | lost | nonfinite
        reward = torch.where(nonfinite, torch.zeros_like(reward), reward)

        ended = int(dones.sum())
        log = {}
        if ended:
            self.stats["episodes"] += ended
            self.stats["success"] += float(success.sum())
            self.stats["nonfinite"] += float(nonfinite.sum())
            log = {"Episode/success_rate": float(success[dones].float().mean()),
                   "Episode/nonfinite": float(nonfinite.sum()), "Episode/lost": float(lost.sum()),
                   "Episode/fell_through_table": float((lost & (s["cube_pos"][:, 2] < TABLE_Z)).sum())}
            self.reset(dones)
            obs = self._obs(self._scene())
        extras = {"time_outs": (timeout | success).float(), "log": log}
        return (TensorDict({"policy": torch.nan_to_num(obs)}, batch_size=[self.num_envs]),
                torch.nan_to_num(reward), dones.float(), extras)

    # ---- resets into each action's precondition ----
    def reset(self, mask: torch.Tensor):
        ids = torch.nonzero(mask).squeeze(1)
        n = len(ids)
        if n == 0:
            return
        q, qd, _, _ = self._views()
        if self.skill == "pick":
            arm = self.home + self.rng.uniform(-0.1, 0.1, (n, 6))
            jaw = np.full(n, STROKE)
            cube, box = sample_placements(self.rng, n)
            cube_pose = np.zeros((n, 7))
            cube_pose[:, 0], cube_pose[:, 1], cube_pose[:, 2] = cube[:, 0], cube[:, 1], TABLE_Z + CUBE_EDGE / 2 + 5e-4
            cube_pose[:, 3:] = np.array([yaw_quat(y) for y in cube[:, 2]])
            # A curriculum for training only: some resets start with the open jaws already around the cube, so
            # PPO meets the grasp early. The cube is still on the table and the gripper empty: pick's precondition.
            helped = np.flatnonzero(self.rng.random(n) < self.assist)
            if len(helped):
                arm[helped] = (self.assist_grid[self.rng.integers(len(self.assist_grid), size=len(helped))]
                               + self.rng.uniform(-0.005, 0.005, (len(helped), 6)))
                arm[helped, 5] += self.rng.uniform(-math.pi / 4, math.pi / 4, len(helped))
                arm = np.clip(arm, LOWER, UPPER)
                for i in helped:
                    T = grasp_pose(arm[i])
                    cube_pose[i, :2] = T[:2, 3]
                    cube_pose[i, 3:] = yaw_quat(math.atan2(T[1, 0], T[0, 0]))
                    side = -1.0 if T[1, 3] >= 0 else 1.0
                    box[i] = (self.rng.uniform(*BOX_X), side * self.rng.uniform(*BOX_ABS_Y))
        else:
            arm = self.grid[self.rng.integers(len(self.grid), size=n)] + self.rng.uniform(-0.05, 0.05, (n, 6))
            arm[:, 5] += self.rng.uniform(-math.pi / 4, math.pi / 4, n)  # the cube's yaw, carried by the last joint
            arm = np.clip(arm, LOWER, UPPER)
            jaw = np.full(n, (CUBE_EDGE - TWIN.CLOSED_GAP) / 2 + 0.0015)  # each jaw 1.5 mm off the cube, then closing
            cube_pose = np.zeros((n, 7))
            for i in range(n):
                T = grasp_pose(arm[i])
                cube_pose[i, :3] = T[:3, 3]
                cube_pose[i, 3:] = matrix_quat(T[:3, :3])
            side = -np.sign(np.where(cube_pose[:, 1] == 0, 1e-9, cube_pose[:, 1]))
            box = np.stack([self.rng.uniform(*BOX_X, n), side * self.rng.uniform(*BOX_ABS_Y, n)], axis=1)
        box_pose = np.zeros((n, 7))
        box_pose[:, 0], box_pose[:, 1], box_pose[:, 6] = box[:, 0], box[:, 1], 1.0
        t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=self.device)
        arm_t, jaw_t = t(arm), t(jaw)
        for state in self.states:
            sq, sqd = wp.to_torch(state.joint_q), wp.to_torch(state.joint_qd)
            sq[self.arm_q[ids]] = arm_t
            sq[self.jaw_q[ids]] = jaw_t.unsqueeze(1).expand(-1, 2)
            sq[self.cube_q[ids]] = t(cube_pose)
            sq[self.box_q[ids]] = t(box_pose)
            for index in (self.arm_qd, self.jaw_qd, self.cube_qd, self.box_qd):
                sqd[index[ids]] = 0.0
        self.arm_target[ids] = arm_t
        self.jaw_target[ids] = jaw_t
        self.jaw_goal[ids] = jaw_t if self.skill == "pick" else 0.0
        target = wp.to_torch(self.control.joint_target_q)
        target[self.arm_t[ids]] = arm_t
        target[self.jaw_t[ids]] = jaw_t.unsqueeze(1).expand(-1, 2)
        self.last_action[ids] = 0.0
        self.episode_length_buf[ids] = 0
        self.success_count[ids] = 0
        for state in self.states:
            newton.eval_fk(self.model, state.joint_q, state.joint_qd, state)
