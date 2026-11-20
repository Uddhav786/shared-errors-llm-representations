"""Self-check, no downloads: python test_xai.py"""
import torch
from captum.attr import IntegratedGradients

from xai import deletion_score

torch.manual_seed(0)

# IG completeness: attributions sum to f(x) - f(baseline=0).
lin = torch.nn.Linear(4, 2)
x = torch.randn(1, 4)
ig = IntegratedGradients(lin).attribute(x, target=1)
assert torch.allclose(ig.sum(), lin(x)[0, 1] - lin(torch.zeros(1, 4))[0, 1], atol=1e-4)

# Deletion: a model that only looks at the left half; attributing the left half must beat attributing the right.
class LeftHalf(torch.nn.Module):
    def forward(self, x):
        s = x[..., :4].sum((1, 2, 3))
        return torch.stack([torch.zeros_like(s), s], 1)

img, left = torch.ones(1, 1, 8, 8), torch.zeros(8, 8)
left[:, :4] = 1
assert deletion_score(LeftHalf(), img, left, 1) < deletion_score(LeftHalf(), img, 1 - left, 1)
print("ok")
