"""Baseline explanations (Grad-CAM, Integrated Gradients) on a pretrained ResNet18,
scored with a deletion test. Your new method goes in METHODS and is compared the same way.

Usage: python xai.py [image ...]   (no args: downloads the PyTorch hub sample dog image)
"""
import sys, urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients, LayerGradCam, LayerAttribution
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights

SAMPLE = "https://github.com/pytorch/hub/raw/master/images/dog.jpg"
OUT = Path("results")


def grad_cam(model, x, target):
    cam = LayerGradCam(model, model.layer4).attribute(x, target=target)
    return LayerAttribution.interpolate(cam, x.shape[-2:]).relu()[:, 0]


def integrated_gradients(model, x, target):
    return IntegratedGradients(model).attribute(x, target=target, n_steps=32).abs().sum(1)


METHODS = {"Grad-CAM": grad_cam, "Integrated Gradients": integrated_gradients}


def deletion_score(model, x, attr, target, steps=10):
    """Mean target prob as the most-attributed pixels are zeroed in `steps` chunks. Lower = more faithful."""
    order = attr.flatten().argsort(descending=True)
    n, probs = order.numel(), []
    for i in range(steps + 1):
        mask = torch.ones(n)
        mask[order[: n * i // steps]] = 0
        with torch.no_grad():
            p = F.softmax(model(x * mask.view(1, 1, *x.shape[-2:])), 1)[0, target]
        probs.append(p.item())
    return sum(probs) / len(probs)


def main(paths):
    OUT.mkdir(exist_ok=True)
    if not paths:
        paths = [OUT / "dog.jpg"]
        if not paths[0].exists():
            urllib.request.urlretrieve(SAMPLE, paths[0])
    weights = ResNet18_Weights.DEFAULT
    model, prep = resnet18(weights=weights).eval(), weights.transforms()
    for p in map(Path, paths):
        img = Image.open(p).convert("RGB")
        x = prep(img).unsqueeze(0)
        target = model(x).argmax(1).item()
        label = weights.meta["categories"][target]
        fig, ax = plt.subplots(1, len(METHODS) + 1, figsize=(4 * (len(METHODS) + 1), 4))
        ax[0].imshow(img.resize(x.shape[-2:][::-1])); ax[0].set_title(f"pred: {label}")
        rand = deletion_score(model, x, torch.rand(x.shape[-2:]), target)
        print(f"{p.name}: pred={label}  deletion(random)={rand:.3f}")
        for a, (name, fn) in zip(ax[1:], METHODS.items()):
            attr = fn(model, x, target)[0].detach()
            d = deletion_score(model, x, attr, target)
            print(f"  {name:22s} deletion={d:.3f}")
            a.imshow(attr, cmap="jet"); a.set_title(f"{name}\ndeletion={d:.3f}")
        for a in ax: a.axis("off")
        fig.tight_layout(); fig.savefig(OUT / f"{p.stem}_attr.png", dpi=100); plt.close(fig)
        print(f"  saved {OUT / f'{p.stem}_attr.png'}")


if __name__ == "__main__":
    main(sys.argv[1:])
