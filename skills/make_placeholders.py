"""Placeholder pick and place skills: each returns zero actions, which holds the arm and the jaws still.

They fit the course's skill interface (twin_tools.skill), so the submission can be checked and graded. They are not
trained and do not complete the task; trained skills replace them.
"""

from pathlib import Path

import torch
from twin_tools.skill import ACT_DIM, OBS_DIM, check_skill


class Hold(torch.nn.Module):
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.zeros(obs.shape[0], 7, dtype=obs.dtype, device=obs.device)


out = Path(__file__).parent
assert (OBS_DIM, ACT_DIM) == (37, 7)
for name in ("pick", "place"):
    path = out / f"{name}.pt"
    torch.jit.script(Hold()).save(str(path))
    print(path.name, check_skill(path) or "fits the interface")