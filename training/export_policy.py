"""Turn a trained training/runs/NAME/model_N.pt into the policy.npz that scripts/go2_policy.py reads, and check that both give the same answers.
   training/env62/venv/bin/python training/export_policy.py training/runs/arm_v1/model_1199.pt assets/policies/go2_arm_v1/policy.npz"""
import sys
from pathlib import Path

import numpy as np
import torch

src, out = Path(sys.argv[1]), Path(sys.argv[2])
old = np.load(Path(__file__).resolve().parent.parent / "assets/policies/go2_stairs/policy.npz")
net = torch.load(src, map_location="cpu", weights_only=False)["actor_state_dict"]
new = {f"actor.{i}.{kind}": net[f"mlp.{i}.{kind}"].numpy() for i in (0, 2, 4, 6) for kind in ("weight", "bias")}
assert set(new) <= set(old.files) and all(new[k].shape == old[k].shape for k in new), (sorted(old.files), sorted(new))
extra = {k: old[k] for k in old.files if k not in new}
out.parent.mkdir(parents=True, exist_ok=True)
np.savez(out, **new, **extra)

back, x = np.load(out), np.random.default_rng(0).normal(size=(8, 235)).astype(np.float32)
mlp = torch.nn.Sequential(*[m for a, b in ((235, 512), (512, 256), (256, 128)) for m in (torch.nn.Linear(a, b), torch.nn.ELU())], torch.nn.Linear(128, 12))
mlp.load_state_dict({k[4:]: v for k, v in net.items() if k.startswith("mlp.")})
h = x
for i in (0, 2, 4, 6):
    h = h @ back[f"actor.{i}.weight"].T + back[f"actor.{i}.bias"]
    h = np.where(h > 0, h, np.expm1(np.minimum(h, 0))) if i < 6 else h
gap = np.abs(h - mlp(torch.from_numpy(x)).detach().numpy()).max()
moved = max(np.abs(new[k] - old[k]).max() for k in new)
print("PASS" if gap < 1e-4 else "FAIL", f"{out}: largest difference in answers {gap:.1e}; largest change from the original weights {moved:.4f}; carried over: {sorted(extra)}")
