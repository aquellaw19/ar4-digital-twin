"""The AR4 twin. twin-check loads this file and calls build() and build_gripper().

The arm: body n (link-1 to link-6) sits at DH frame n at q = 0, and joint Jn turns it about z of frame n-1, as in
Annin's standard DH table. Every link is a cube of its link page's size, made of the link's material, the same cube as
its FreeCAD document in cad/. The arm's own shapes do not collide; only the gripper's shapes do.

The gripper: a base and two jaws on prismatic joints JAW1 and JAW2 that open along x. Its z points out of the gripper.
Each jaw's coordinate is its opening from closed, from 0 to the Gripper page's jaw_stroke.

Every limit, effort limit, velocity limit and density is read from the kDB with si(); the gripper's box sizes are
geometry chosen for the model.
"""

import numpy as np
import warp as wp

import newton
from twin_tools import dh
from twin_tools.kdb import si

GRIPPER = "grippers/servo.md"
BASE = (0.03, 0.015, 0.01)      # half extents of the gripper base box (m); it spans z 0 to 0.02
JAW = (0.005, 0.01, 0.02)       # half extents of each jaw box; a jaw spans z 0.02 to 0.06
CLOSED_GAP = 0.020              # distance between the jaw faces when closed (m), less than the 25 mm cube
GRASP_Z = BASE[2] * 2 + JAW[2]  # the grasp point sits halfway along the jaws


def pose(m) -> wp.transform:
    q = wp.quat_from_matrix(wp.mat33(*[float(x) for x in m[:3, :3].flatten()]))
    return wp.transform(tuple(float(x) for x in m[:3, 3]), q)


def add_gripper(builder: newton.ModelBuilder, parent: int, xform: wp.transform) -> wp.transform:
    """The gripper on body parent (-1 for the world) at xform. Returns the grasp frame in world coordinates."""
    cfg = newton.ModelBuilder.ShapeConfig(density=si("materials/petg.md", "density"))
    world = builder.body_q[parent] if parent >= 0 else wp.transform_identity()
    at = lambda x, z: wp.transform((x, 0.0, z), wp.quat_identity())
    base_xform = wp.transform_multiply(world, xform)
    base = builder.add_link(xform=base_xform, label="gripper_base")
    builder.add_shape_box(base, xform=at(0.0, BASE[2]), hx=BASE[0], hy=BASE[1], hz=BASE[2], cfg=cfg)
    builder.add_joint_fixed(parent, base, parent_xform=xform, label="gripper_mount")
    for n, side in ((1, 1.0), (2, -1.0)):
        rest = at(side * (CLOSED_GAP / 2 + JAW[0]), BASE[2] * 2 + JAW[2])
        jaw = builder.add_link(xform=wp.transform_multiply(base_xform, rest), label=f"jaw{n}")
        builder.add_shape_box(jaw, hx=JAW[0], hy=JAW[1], hz=JAW[2], cfg=cfg)
        builder.add_joint_prismatic(base, jaw, parent_xform=rest, axis=(side, 0.0, 0.0), label=f"JAW{n}",
                                    limit_lower=0.0, limit_upper=si(GRIPPER, "jaw_stroke"),
                                    effort_limit=si(GRIPPER, "jaw_force"), velocity_limit=si(GRIPPER, "jaw_speed"))
    return wp.transform_multiply(base_xform, at(0.0, GRASP_Z))


def build(builder: newton.ModelBuilder) -> None:
    pages = [f"joints/j{n}.md" for n in range(1, 7)]
    frames = dh.frames([dh.row(p) for p in pages], [0.0] * 6)
    parent = -1
    for n in range(1, 7):
        link_page = f"links/link-{n}.md"
        cfg = newton.ModelBuilder.ShapeConfig(density=si("materials/aluminum.md", "density"),
                                              has_shape_collision=False)
        half = si(link_page, "size") / 2
        link = builder.add_link(xform=pose(frames[n]), label=f"link-{n}")
        builder.add_shape_box(link, hx=half, hy=half, hz=half, cfg=cfg)
        builder.add_joint_revolute(parent, link, axis=(0.0, 0.0, 1.0),
                                   parent_xform=wp.transform_identity(),
                                   child_xform=pose(np.linalg.inv(frames[n]) @ frames[n - 1]),
                                   limit_lower=si(pages[n - 1], "lower_limit"), limit_upper=si(pages[n - 1], "upper_limit"),
                                   effort_limit=si(pages[n - 1], "effort_limit"),
                                   velocity_limit=si(pages[n - 1], "velocity_limit"), label=f"J{n}")
        parent = link
    # The gripper sits on the outer face of link 6, along z of frame 6.
    add_gripper(builder, parent, wp.transform((0.0, 0.0, si("links/link-6.md", "size") / 2), wp.quat_identity()))
    builder.add_articulation(list(range(builder.joint_count)))


def build_gripper(builder: newton.ModelBuilder) -> wp.transform:
    grasp = add_gripper(builder, -1, wp.transform_identity())
    builder.add_articulation(list(range(builder.joint_count)))
    return grasp