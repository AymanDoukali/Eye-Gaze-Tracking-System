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


# ---- fast student: a small network that imitates the teacher above (real time on CPU) -------------------------------------
STUDENT_PATH = ROOT / "models" / "student" / "student_resnet18.safetensors"
STUDENT_IMAGENET_PATH = ROOT / "models" / "student" / "resnet18_imagenet.safetensors"  # timm/resnet18.a1_in1k, init of the training
STUDENT_SIZE = 192  # face crop side in px: ~25 ms per frame on 4 CPU threads (the teacher needs 448 px, 220 ms)


def load_student(path=STUDENT_PATH, imagenet=False):
    """ResNet18 -> (pitch, yaw) in degrees. The target mean / std live in the weights (buffers `mu`, `sd`), so the net answers in
    degrees. `imagenet=True`: the untrained network, backbone initialised from ImageNet (start of scripts/train_student.py)."""
    import torch
    import torchvision
    from safetensors.torch import load_file

    class Student(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torchvision.models.resnet18()
            self.backbone.fc = torch.nn.Linear(512, 2)
            self.register_buffer("mu", torch.zeros(2))
            self.register_buffer("sd", torch.ones(2))

        def forward(self, x):  # x (n, 3, S, S) ImageNet-normalised -> (n, 2) normalised; `.degrees(x)` for the angles
            return self.backbone(x)

        def degrees(self, x):
            return self(x) * self.sd + self.mu

    net = Student()
    if imagenet:
        state = {k: v for k, v in load_file(str(STUDENT_IMAGENET_PATH)).items() if not k.startswith("fc.")}
        missing = net.backbone.load_state_dict(state, strict=False)
        assert not missing.unexpected_keys and set(missing.missing_keys) == {"fc.weight", "fc.bias"}, missing
    else:
        net.load_state_dict(load_file(str(path)))
    return net.eval()


def student_forward(net, crops_rgb: np.ndarray, batch: int = 32):
    """crops_rgb (n, S, S, 3) uint8 -> pitch (n,), yaw (n,) in degrees."""
    import torch

    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(crops_rgb), batch):
            x = torch.from_numpy(crops_rgb[i:i + batch]).permute(0, 3, 1, 2).float() / 255
            out.append(net.degrees((x - mean) / std).numpy())
    out = np.concatenate(out)
    return out[:, 0], out[:, 1]


def session_frames(s: dict, path, rows):
    """Yields (position in `rows`, BGR video frame) for the frame rows `rows` of a schema-3 session, in video order.
    The k-th written capture row is the k-th frame of the .avi (alignment checked in scripts/dl_features.py)."""
    from pathlib import Path

    cap = s["cap"]
    video_frame = np.cumsum(cap[:, 3] == 1) - 1
    row_of_idx = {int(i): r for r, i in enumerate(cap[:, 0])}
    k_of_row = np.array([video_frame[row_of_idx[int(s["frm_idx"][r])]] for r in rows])
    video, k = cv2.VideoCapture(str(Path(path).with_suffix(".avi"))), -1
    for i in np.argsort(k_of_row):
        while k < k_of_row[i]:
            assert video.grab(), f"video ends at frame {k}"
            k += 1
        ok, frame = video.retrieve()
        assert ok
        yield int(i), frame


def student_cache_path(session_path):
    from gazetrack.config import DATA_DIR

    return DATA_DIR / "cache-training" / f"student-{session_path.stem.removeprefix('calibration-')}.npz"


def student_angles(session_path, progress=None):
    """Student pitch / yaw (degrees) of the usable frames of a session, computed from its video once and cached in
    data/cache-training/student-<stamp>.npz. Returns (rows, pitch, yaw)."""
    from pathlib import Path

    from gazetrack.session import labelled_frames, load_session3

    session_path = Path(session_path)
    out = student_cache_path(session_path)
    if out.exists():
        z = np.load(out)
        return z["rows"], z["pitch"], z["yaw"]
    s = load_session3(session_path)
    rows = np.flatnonzero(labelled_frames(s)["usable"])
    net = load_student()
    pitch, yaw = np.zeros(len(rows), np.float32), np.zeros(len(rows), np.float32)
    for n, (i, frame) in enumerate(session_frames(s, session_path, rows)):
        pitch[i:i + 1], yaw[i:i + 1] = student_forward(net, face_crop(frame, s["frm_points"][rows[i]], STUDENT_SIZE)[None])
        if progress and n % 100 == 0:
            progress(n, len(rows))
    out.parent.mkdir(exist_ok=True)
    np.savez(out, rows=rows, pitch=pitch, yaw=yaw)
    return rows, pitch, yaw
