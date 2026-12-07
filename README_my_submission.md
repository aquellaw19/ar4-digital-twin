## My submission

**Student:** Aquella · **Repository:** github.com/aquellaw19/ar4-digital-twin

### Status at hand-in

| Check | Result |
|---|---|
| `okf-validate` (ar4 profile) | passes, 0 errors |
| `okf-ground` | passes |
| `twin-sync` | 0 findings |
| `twin-check` | passes (grasp penetration 2.9e-05 m, slip 0) |
| `check_skill` on `skills/pick.pt` and `skills/place.pt` | both pass |

| Skill | Result |
|---|---|
| `place` (`skills/place.pt`, from `place-300.pt`) | 93% success in training |
| `pick` (`skills/pick.pt`) | did not learn; see below |
| Chained pick→place, 512 worlds, `PRACTICE_SEED` | 0/512 (`kdb/evaluations/`) |

### Pipeline

1. **kDB** (`kdb/`). Source documents are in `kdb/documents/`: the AR4 manual, `ar4-dh.xlsm` and
   `ar4-motor-steps.xlsx` (Annin Robotics), the J1–J6 motor datasheets, MatWeb sheets for
   6061 aluminum and PETG, and two CSVs that cite exact lines in public repositories:
   `driver-values.csv` (joint max speed, `aegean-ai/ar4_ros_driver`) and `gripper-values.csv`
   (servo gripper values and the Arduino Servo refresh interval). `starter/twinagent/ingest.py`
   extracts quantities with an LLM over OpenRouter (`deepseek/deepseek-v4.1-flash-1017`) and writes
   Joint, Link, Material, Gearbox, Gripper and Evaluation pages. Derived values are formulas
   over cited quantities:
   - `effort_limit = max_output_torque * ratio / gearhead_ratio` (J5: `holding_torque * ratio`)
   - link `size = 0.2 * dh_a(J2)`
   - gripper `jaw_stroke`, `jaw_force` and `jaw_speed` from pinion radius, servo torque, servo angles and refresh interval
2. **CAD** (`cad/`). Each of the seven documents (`base`, `link-1` to `link-6`) was built by my Pydantic AI agent (`starter/twinagent/cad.py`) through the FreeCAD MCP server, as a box bound to a `kDB` spreadsheet alias. The call log is `logs/mcp-calls.jsonl`. `ar4.FCStd`, the assembly at the DH frames, was built by my script `twin/make_cad.py`. Then `twin-guisave` and `twin-sync` (0 findings).
3. **Twin** (`twin/build.py`). Six revolute joints, each from its DH row, plus a two-jaw prismatic gripper.
   All limits, efforts, velocities and densities are read from the kDB.
4. **Skills** (`train/`). PDDL domain and problem in `train/pddl/`. The predicates (`on`, `holding`,
   `inside`, `gripper_empty`) are implemented in torch in `train/predicates.py`. The environment is
   `train/env.py`, training is `train/train.py` (rsl_rl PPO, guide config), and evaluation is
   `train/evaluate.py`, which writes the Evaluation page.

### Simplifications and deviations

- Links are simple boxes with no collision. The assembly `ar4.FCStd` was made by script, not by the agent. The gripper values come from the two CSVs and formulas, not from measurements on the gripper STEP files.
- Some PDFs were preprocessed so quotes could be grounded: image PDFs were OCR'd and rotated datasheets were flattened. The originals are kept as `*-original.pdf`.
- Physics steps run in a Python loop of 20 substeps, not a captured CUDA graph.
- The place reset puts the cube in the closing jaws with gravity on and lets it settle for 10 steps.
- Pick training uses an assist curriculum (`--assist 0.5`): half the resets start with the cube under the grasp frame.

### Why pick failed, and what I would try next

- First runs scored 0%. The reaching target was the cube's center, which drove the jaw tips 7.5 mm into the table.
- Moving the target 7.5 mm above the cube (`REACH_ABOVE`) stopped cubes being lost, but the training success rate stayed around 0.1%.
- The 0/512 chain result above was run with the placeholder skills. I did not get to re-run the evaluation with the trained place and the pick checkpoints.
- Next I would evaluate the pick checkpoints with the mean action, as the course does, and train longer.