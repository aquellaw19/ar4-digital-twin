"""The four PDDL predicates as checks on the simulation state, one boolean per world. One module, used everywhere:
the environment's resets and success tests and the judge all call these functions.

All inputs are torch tensors with a leading world dimension, in the world frame (the arm's base frame):
    cube_pos (N, 3), cube_quat (N, 4) as (x, y, z, w), cube_vel (N, 3)
    gripper_pos (N, 3), gripper_quat (N, 4): the gripper base's frame (x is the jaws' opening direction, z points out)
    jaw_q (N, 2): each jaw's opening from closed, in m
    box_pos (N, 3): the center of the box's bottom face; box_quat (N, 4)
Tolerances are the pipeline guide's.
"""

import torch
from twin_tools.task import BOX_INNER, BOX_WALL_HEIGHT, CUBE_EDGE, TABLE_Z

HALF = CUBE_EDGE / 2
ON_HEIGHT = 0.003       # m the cube's lowest point may sit above the table and still be on it
REST_SPEED = 0.05       # m/s below which the cube is at rest
GAP = 0.002             # m a jaw face may stand off the cube and still touch it
PENETRATION = 0.002     # m a jaw face may sink into the cube (twin-check's GRASP_PENETRATION)
LIFT = 0.01             # m the cube's lowest point must be above the table to be held
WALL_SLACK = 0.001      # m the cube's footprint may reach into a box wall


def rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors v (N, 3) by unit quaternions q (N, 4) in (x, y, z, w) order."""
    u, w = q[:, :3], q[:, 3:4]
    return v + 2.0 * torch.cross(u, torch.cross(u, v, dim=1) + w * v, dim=1)


def unrotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors v by the inverse of q."""
    return rotate(torch.cat([-q[:, :3], q[:, 3:4]], dim=1), v)


def cube_axes(cube_quat: torch.Tensor) -> torch.Tensor:
    """The cube's three edge directions in the world, shape (N, 3, 3), one axis per row."""
    eye = torch.eye(3, device=cube_quat.device, dtype=cube_quat.dtype)
    return torch.stack([rotate(cube_quat, eye[i].expand(len(cube_quat), 3)) for i in range(3)], dim=1)


def extent(cube_quat: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Half the cube's width along unit vectors direction (N, 3): its support distance from its center."""
    return HALF * (cube_axes(cube_quat) @ direction.unsqueeze(2)).abs().sum(dim=(1, 2))


def lowest(cube_pos: torch.Tensor, cube_quat: torch.Tensor) -> torch.Tensor:
    """The height of the cube's lowest corner, (N,)."""
    up = torch.tensor([0.0, 0.0, 1.0], device=cube_pos.device).expand(len(cube_pos), 3)
    return cube_pos[:, 2] - extent(cube_quat, up)


def on(cube_pos, cube_quat, cube_vel) -> torch.Tensor:
    return (lowest(cube_pos, cube_quat) <= TABLE_Z + ON_HEIGHT) & (cube_vel.norm(dim=1) < REST_SPEED)


def jaw_gaps(cube_pos, cube_quat, gripper_pos, gripper_quat, jaw_q, closed_gap: float, jaw_reach):
    """Each jaw's gap to the cube along the opening direction (negative is penetration), shape (N, 2), and whether the
    cube's center lies between the jaw faces' extents in the gripper's y and z, shape (N,).
    jaw_reach = (half width of a jaw in y, lowest z of a jaw face, highest z of a jaw face) in the gripper frame."""
    local = unrotate(gripper_quat, cube_pos - gripper_pos)               # cube center in the gripper frame
    x_axis = rotate(gripper_quat, torch.tensor([1.0, 0.0, 0.0], device=cube_pos.device).expand(len(cube_pos), 3))
    e = extent(cube_quat, x_axis)
    face = closed_gap / 2 + jaw_q                                         # each jaw's inner face, |x| in the gripper frame
    gap1 = face[:, 0] - (local[:, 0] + e)                                 # JAW1 sits on +x
    gap2 = face[:, 1] - (-local[:, 0] + e)                                # JAW2 sits on -x
    hy, z_low, z_high = jaw_reach
    over = (local[:, 1].abs() <= hy) & (local[:, 2] >= z_low) & (local[:, 2] <= z_high)
    return torch.stack([gap1, gap2], dim=1), over


def holding(cube_pos, cube_quat, gripper_pos, gripper_quat, jaw_q, closed_gap, jaw_reach) -> torch.Tensor:
    gaps, over = jaw_gaps(cube_pos, cube_quat, gripper_pos, gripper_quat, jaw_q, closed_gap, jaw_reach)
    touching = ((gaps <= GAP) & (gaps >= -PENETRATION)).all(dim=1)
    return touching & over & (lowest(cube_pos, cube_quat) >= TABLE_Z + LIFT)


def gripper_empty(cube_pos, cube_quat, gripper_pos, gripper_quat, jaw_q, closed_gap, jaw_reach) -> torch.Tensor:
    gaps, over = jaw_gaps(cube_pos, cube_quat, gripper_pos, gripper_quat, jaw_q, closed_gap, jaw_reach)
    return (gaps > GAP).all(dim=1) | ~over


def inside(cube_pos, cube_quat, cube_vel, box_pos, box_quat) -> torch.Tensor:
    """The cube's footprint is within the box's inner walls, its bottom is below the rim, and it is at rest."""
    local = unrotate(box_quat, cube_pos - box_pos)
    n = len(cube_pos)
    bx = rotate(box_quat, torch.tensor([1.0, 0.0, 0.0], device=cube_pos.device).expand(n, 3))
    by = rotate(box_quat, torch.tensor([0.0, 1.0, 0.0], device=cube_pos.device).expand(n, 3))
    limit = BOX_INNER / 2 + WALL_SLACK
    within = ((local[:, 0].abs() + extent(cube_quat, bx)) <= limit) & ((local[:, 1].abs() + extent(cube_quat, by)) <= limit)
    below_rim = lowest(cube_pos, cube_quat) < box_pos[:, 2] + BOX_WALL_HEIGHT
    return within & below_rim & (cube_vel.norm(dim=1) < REST_SPEED)
