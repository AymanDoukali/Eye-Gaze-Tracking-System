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


# ---- UniGaze (WACV 2026): ViT-B/16 pre-trained by MAE, fed an ETH-XGaze-style normalised face -----------------------------
# Weights: models/unigaze/unigaze_b16_joint.safetensors (HF UniGaze/UniGaze-models), MG-NC-RAI-2.0: non-commercial, never committed.
UNIGAZE_PATH = ROOT / "models" / "unigaze" / "unigaze_b16_joint.safetensors"
UNIGAZE_SIZE = 224
FACE6 = (33, 133, 362, 263, 61, 291)  # eye corners and mouth corners: the normalised crop is centred on their mean
OUTER_CANTHI = (33, 263)  # outer eye corners: their distance sets the zoom
FACE_WIDTH_CM = 9.0  # outer-canthus distance of an average adult (generic face model of MPIIGaze / ETH-XGaze): 9 cm


def normalize_face(frame_bgr: np.ndarray, points: np.ndarray, pose: np.ndarray, f_px: float, size: int = UNIGAZE_SIZE,
                   focal_norm: float = 960.0, distance_norm: float = 60.0):
    """ETH-XGaze data normalisation (Zhang et al. 2018): a virtual camera looks at the face centre from `distance_norm` cm
    with the head's x axis horizontal. Returns (crop RGB (size, size, 3) uint8, R (3, 3)); R maps camera -> normalised axes.
    The face centre is the mean of the 6 face points (pixels). Its depth comes from the pixel distance of the outer eye corners
    (foreshortening by the head's turn undone with the pose) for an adult width of FACE_WIDTH_CM; on the dev session it agrees
    within 5 % with the depth of the pose (62 vs 65 cm), which needs the pose's own focal length (587 px). `pose` (MediaPipe's
    matrix: x right, y up, z toward the viewer) gives the head's x axis only. The window is 14 cm wide: tight on the face."""
    h, w = frame_bgr.shape[:2]
    cam = np.array([[f_px, 0, w / 2], [0, f_px, h / 2], [0, 0, 1.0]])
    u, v = points[list(FACE6), :2].astype(float).mean(axis=0)
    head_x = np.diag([1.0, -1.0, -1.0]) @ pose[:3, 0].astype(float)  # MediaPipe's frame -> OpenCV's
    span = np.linalg.norm(points[OUTER_CANTHI[0], :2] - points[OUTER_CANTHI[1], :2]) / np.sqrt(max(1 - head_x[2] ** 2, 0.25))
    centre = f_px * FACE_WIDTH_CM / span * np.array([(u - w / 2) / f_px, (v - h / 2) / f_px, 1.0])
    dist = np.linalg.norm(centre)
    forward = centre / dist
    down = np.cross(forward, head_x)
    down /= np.linalg.norm(down)
    right = np.cross(down, forward)
    R = np.stack([right / np.linalg.norm(right), down, forward])
    cam_norm = np.array([[focal_norm, 0, size / 2], [0, focal_norm, size / 2], [0, 0, 1.0]])
    W = cam_norm @ np.diag([1.0, 1.0, distance_norm / dist]) @ R @ np.linalg.inv(cam)
    crop = cv2.warpPerspective(frame_bgr, W, (size, size), flags=cv2.INTER_AREA)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), R


def _pitchyaw_to_vector(pitch, yaw):
    return np.stack([np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)], axis=-1)


def _vector_to_pitchyaw(v):
    return np.arcsin(np.clip(v[..., 1], -1, 1)), np.arctan2(v[..., 0], v[..., 2])


def denormalize_gaze(pitch, yaw, R):
    """Gaze angles (radians) of the normalised camera -> angles in the real camera's frame; R as returned by `normalize_face`.
    Both ways use the same sign convention, so the result is that of any convention that flips the vector consistently."""
    return _vector_to_pitchyaw(_pitchyaw_to_vector(np.asarray(pitch), np.asarray(yaw)) @ R)  # row vector: (R^T v)^T = v^T R


def load_unigaze(path=UNIGAZE_PATH):
    """UniGaze-B in eval mode: input (n, 3, 224, 224) ImageNet-normalised -> (pitch, yaw in radians, 768-d feature).
    The ViT is written out here (the repository pins timm 0.3.2); the weights load with strict key matching."""
    import torch
    from safetensors.torch import load_file

    nn = torch.nn

    class Block(nn.Module):
        def __init__(self, d=768, heads=12):
            super().__init__()
            self.heads = heads
            self.norm1, self.norm2 = nn.LayerNorm(d, eps=1e-6), nn.LayerNorm(d, eps=1e-6)
            self.attn = nn.ModuleDict(dict(qkv=nn.Linear(d, 3 * d), proj=nn.Linear(d, d)))
            self.mlp = nn.ModuleDict(dict(fc1=nn.Linear(d, 4 * d), fc2=nn.Linear(4 * d, d)))

        def forward(self, x):
            n, length, d = x.shape
            q, k, v = self.attn["qkv"](self.norm1(x)).reshape(n, length, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
            a = torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, length, d)
            x = x + self.attn["proj"](a)
            return x + self.mlp["fc2"](torch.nn.functional.gelu(self.mlp["fc1"](self.norm2(x))))

    class ViT(nn.Module):
        def __init__(self, d=768, depth=12):
            super().__init__()
            self.patch_embed = nn.ModuleDict(dict(proj=nn.Conv2d(3, d, 16, 16)))
            self.cls_token, self.pos_embed = nn.Parameter(torch.zeros(1, 1, d)), nn.Parameter(torch.zeros(1, 197, d))
            self.blocks, self.norm = nn.ModuleList(Block(d) for _ in range(depth)), nn.LayerNorm(d, eps=1e-6)

        def forward(self, x):
            x = self.patch_embed["proj"](x).flatten(2).transpose(1, 2)
            x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1) + self.pos_embed
            for b in self.blocks:
                x = b(x)
            return self.norm(x)[:, 0]

    class UniGaze(nn.Module):
        def __init__(self):
            super().__init__()
            self.vit, self.gaze_fc = ViT(), nn.Linear(768, 2)

        def forward(self, x):
            f = self.vit(x)
            g = self.gaze_fc(f)
            return g[:, 0], g[:, 1], f

    net = UniGaze()
    net.load_state_dict({k: v for k, v in load_file(str(path)).items() if not k.startswith("vit.head.")}, strict=True)
    return net.eval()


def unigaze_forward(net, crops_rgb: np.ndarray, batch: int = 16):
    """crops_rgb (n, 224, 224, 3) uint8 -> pitch (n,), yaw (n,) in radians (angles of the crop's camera), features (n, 768) float32."""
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


# ---- fast student of UniGaze: ResNet18 on the very same normalised 224 px face (scripts/train_unistudent.py) --------------------
# Imitates the teacher's angles of the NORMALISED camera and, as an auxiliary target during training, its 768-d embedding.
# Derived from the UniGaze weights (non-commercial licence): git-ignored.
UNISTUDENT_PATH = ROOT / "models" / "student" / "unistudent_resnet18.safetensors"


def load_unistudent(path=UNISTUDENT_PATH, imagenet=False, feat_dim: int = 768):
    """ResNet18 -> (pitch, yaw) in radians of the normalised camera. Buffers `mu`, `sd` (the targets' mean / std) live in the weights.
    `proj` (512 -> feat_dim) is only used to match the teacher's embedding during training. `imagenet=True`: untrained, backbone from ImageNet."""
    import torch
    import torchvision
    from safetensors.torch import load_file

    class UniStudent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torchvision.models.resnet18()
            self.backbone.fc = torch.nn.Identity()
            self.head, self.proj = torch.nn.Linear(512, 2), torch.nn.Linear(512, feat_dim)
            self.register_buffer("mu", torch.zeros(2))
            self.register_buffer("sd", torch.ones(2))

        def forward(self, x):  # x (n, 3, 224, 224) ImageNet-normalised -> (n, 2) standardised angles
            return self.head(self.backbone(x))

        def forward_train(self, x):
            f = self.backbone(x)
            return self.head(f), self.proj(f)

        def radians(self, x):
            return self(x) * self.sd + self.mu

    net = UniStudent()
    if imagenet:
        state = {k: v for k, v in load_file(str(STUDENT_IMAGENET_PATH)).items() if not k.startswith("fc.")}
        missing = net.backbone.load_state_dict(state, strict=False)
        assert not missing.unexpected_keys and not missing.missing_keys, missing
    else:
        net.load_state_dict(load_file(str(path)))
    return net.eval()


def unistudent_forward(net, crops_rgb: np.ndarray, batch: int = 32):
    """crops_rgb (n, 224, 224, 3) uint8 -> pitch (n,), yaw (n,) in radians of the normalised camera."""
    import torch

    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(crops_rgb), batch):
            x = torch.from_numpy(crops_rgb[i:i + batch]).permute(0, 3, 1, 2).float() / 255
            out.append(net.radians((x - mean) / std).numpy())
    out = np.concatenate(out)
    return out[:, 0], out[:, 1]


def unistudent_cache_path(session_path):
    from gazetrack.config import DATA_DIR

    return DATA_DIR / "cache-training" / f"unistudent-{session_path.stem.removeprefix('calibration-')}.npz"


def camera_f_px() -> float:
    """Focal length in pixels from the configured horizontal field of view (the one the training rows were normalised with)."""
    from gazetrack.config import CAMERA_HFOV_DEG, CAMERA_SIZE

    return CAMERA_SIZE[0] / 2 / np.tan(np.radians(CAMERA_HFOV_DEG) / 2)


def unistudent_gaze(net, frame_bgr: np.ndarray, points: np.ndarray, pose: np.ndarray, f_px: float | None = None):
    """One frame -> (norm_pitch, norm_yaw, pitch, yaw) in radians: the student's angles of the normalised camera and the same
    gaze turned back to the real camera. The only path from a frame to the variables `su_*`: training rows and live frames share it."""
    crop, R = normalize_face(frame_bgr, points, pose, f_px or camera_f_px())
    npitch, nyaw = unistudent_forward(net, crop[None])
    pitch, yaw = denormalize_gaze(npitch[0], nyaw[0], R)
    return float(npitch[0]), float(nyaw[0]), float(pitch), float(yaw)


def unistudent_angles(session_path, progress=None, tag: str = ""):
    """The UniGaze student's angles on the frames of a session: (rows, norm_pitch, norm_yaw, pitch, yaw) in radians, normalised
    camera and real camera, cached in data/cache-training/unistudent<tag>-<stamp>.npz. Rows: those scripts/unigaze_features.py cached
    for the session (train, val, val_free, drift) if it ran, else every usable frame (a superset: the bench joins on the frame time)."""
    from pathlib import Path

    from gazetrack.config import DATA_DIR
    from gazetrack.session import labelled_frames, load_session3

    session_path = Path(session_path)
    out = unistudent_cache_path(session_path).with_name(f"unistudent{tag}-{session_path.stem.removeprefix('calibration-')}.npz")
    if out.exists():
        z = np.load(out)
        return z["rows"], z["norm_pitch"], z["norm_yaw"], z["pitch"], z["yaw"]
    s = load_session3(session_path)
    teacher = DATA_DIR / "cache-training" / f"unigaze-{s['name']}.npz"
    rows = np.load(teacher)["rows"] if teacher.exists() else np.flatnonzero(labelled_frames(s)["usable"])
    net = load_unistudent(UNISTUDENT_PATH.with_name(f"unistudent{tag}_resnet18.safetensors") if tag else UNISTUDENT_PATH)
    n = len(rows)
    npitch, nyaw, pitch, yaw = (np.zeros(n, np.float32) for _ in range(4))
    for k, (i, frame) in enumerate(session_frames(s, session_path, rows)):
        npitch[i], nyaw[i], pitch[i], yaw[i] = unistudent_gaze(net, frame, s["frm_points"][rows[i]], s["frm_pose"][rows[i]])
        if progress and k % 200 == 0:
            progress(k, n)
    out.parent.mkdir(exist_ok=True)
    np.savez(out, rows=rows, norm_pitch=npitch, norm_yaw=nyaw, pitch=pitch, yaw=yaw)
    return rows, npitch, nyaw, pitch, yaw


def video_aligned(path) -> bool:
    """The k-th written capture row is the k-th frame of the .avi (what `session_frames` relies on): false for the sessions
    recorded before the capture rows existed, whose video cannot give a frame to a row."""
    from pathlib import Path

    from gazetrack.session import load_session3

    cap = load_session3(path).get("cap")
    video = cv2.VideoCapture(str(Path(path).with_suffix(".avi")))
    return cap is not None and int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == int((cap[:, 3] == 1).sum())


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
