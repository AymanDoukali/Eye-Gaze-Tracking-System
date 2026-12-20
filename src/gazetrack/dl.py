"""Appearance features from a frozen pretrained gaze network (L2CS-Net, ResNet50, Gaze360 weights).

Optional: needs the `dl` dependency group (torch, torchvision, safetensors) and the weights in models/l2cs/.
The Gaze360 weights carry research-only terms (no commercial use): they are never committed or redistributed."""
from __future__ import annotations

import cv2
import numpy as np

from gazetrack.config import ROOT

L2CS_PATH = ROOT / "models" / "l2cs" / "l2cs_gaze360_resnet50.safetensors"
L2CS_SHA256 = "75405bdc01f7086b3887280fe50c28a14bc62463a53fa749781e4a3cf98eca0e"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def face_crop(frame_bgr: np.ndarray, points: np.ndarray, size: int = 448, margin: float = 1.25) -> np.ndarray:
    """Square RGB crop (size, size, 3) centred on the landmarks' bounding box, `margin` x its larger side.
    Outside the image the crop is padded with black."""
    xy = points[:, :2].astype(float)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    centre, side = (lo + hi) / 2, float((hi - lo).max()) * margin
    s = size / side
    M = np.array([[s, 0, size / 2 - s * centre[0]], [0, s, size / 2 - s * centre[1]]])
    return cv2.cvtColor(cv2.warpAffine(frame_bgr, M, (size, size), flags=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def load_l2cs(path=L2CS_PATH):
    """The network in eval mode: input (n, 3, H, W) ImageNet-normalised, output (pitch deg, yaw deg, 2048-d features)."""
    import torch
    import torchvision
    from safetensors.torch import load_file

    class L2CS(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torchvision.models.resnet50()
            self.backbone.fc = torch.nn.Identity()
            self.fc_yaw_gaze, self.fc_pitch_gaze = torch.nn.Linear(2048, 90), torch.nn.Linear(2048, 90)
            self.register_buffer("bins", torch.arange(90, dtype=torch.float32))

        def forward(self, x):
            f = self.backbone(x)
            expect = lambda logits: (torch.softmax(logits, 1) * self.bins).sum(1) * 4 - 180
            return expect(self.fc_pitch_gaze(f)), expect(self.fc_yaw_gaze(f)), f

    net = L2CS()
    state = {k: v for k, v in load_file(str(path)).items() if not k.startswith("fc_finetune")}
    state = {(k if k.startswith("fc_") else "backbone." + k): v for k, v in state.items()}
    missing = net.load_state_dict(state, strict=False)
    assert not missing.unexpected_keys and set(missing.missing_keys) <= {"bins"}, missing
    return net.eval()


def l2cs_forward(net, crops_rgb: np.ndarray, batch: int = 16):
    """crops_rgb (n, H, W, 3) uint8 -> pitch (n,), yaw (n,) in degrees, features (n, 2048) float32."""
    import torch

    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    out = [[], [], []]
    with torch.no_grad():
        for i in range(0, len(crops_rgb), batch):
            x = torch.from_numpy(crops_rgb[i:i + batch]).permute(0, 3, 1, 2).float() / 255
            for o, v in zip(out, net((x - mean) / std), strict=True):
                o.append(v.numpy())
    return tuple(np.concatenate(o) for o in out)
