"""Distils the teacher (UniGaze-B) into a fast student (ResNet18 on the same normalised 224 px face). CPU, about an hour.

    uv run python scripts/train_unistudent.py --train 190432 033507 025018 233638 194858 194323 --monitor 190432 --epochs 12

Inputs: data/cache-training/distill-unigaze-<stamp>.npz (scripts/distill_unigaze_data.py). The student never sees a gaze label.
Targets: the teacher's angles of the normalised camera (the main loss) and its 768-d embedding through a linear projection of the
student's pooled features (an auxiliary loss: 770 numbers per image instead of 2). `--monitor`: the last 12 % (in time) of that session
is kept out of the training and picks the epoch to keep (evaluated on an exponential moving average of the weights); the session the
regression is evaluated on (194956) is never read here. Output: models/student/unistudent_resnet18.safetensors (derived from the
UniGaze weights: non-commercial, git-ignored)."""
import argparse
import copy
import time

import cv2
import numpy as np
import torch
from safetensors.torch import save_file

from gazetrack.config import DATA_DIR
from gazetrack.dl import IMAGENET_MEAN, IMAGENET_STD, UNISTUDENT_PATH, load_unistudent

parser = argparse.ArgumentParser()
parser.add_argument("--train", nargs="+", required=True, help="session stamps")
parser.add_argument("--monitor", required=True, help="stamp whose last 12 %% is the validation set")
parser.add_argument("--epochs", type=int, default=12)
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--feat-weight", type=float, default=0.3)
parser.add_argument("--threads", type=int, default=4)
args = parser.parse_args()
assert not any(x in s for s in args.train + [args.monitor] for x in ("194956", "214011"))
torch.set_num_threads(args.threads)
torch.manual_seed(0)
rng = np.random.default_rng(0)

X, A, F, val_X, val_A = [], [], [], None, None
for stamp in args.train:
    z = np.load(DATA_DIR / "cache-training" / f"distill-unigaze-{stamp}.npz")
    crops, ang, feat = z["crops"], np.c_[z["pitch"], z["yaw"]], z["feat"]
    if stamp == args.monitor:
        cut = int(len(crops) * 0.88)
        val_X, val_A = crops[cut + 30:], ang[cut + 30:]  # a gap of 30 samples (~1 s at 30 fps) between the two sides
        crops, ang, feat = crops[:cut], ang[:cut], feat[:cut]
    X.append(crops), A.append(ang), F.append(feat)
X, A, F = np.concatenate(X), np.concatenate(A).astype(np.float32), np.concatenate(F).astype(np.float32)
F_mu, F_sd = F.mean(0), np.maximum(F.std(0), 1e-3)
F = (F - F_mu) / F_sd
print(f"train {len(X)} crops, validation {len(val_X)}", flush=True)

net = load_unistudent(imagenet=True).train()
net.mu.copy_(torch.tensor(A.mean(0))), net.sd.copy_(torch.tensor(A.std(0)))
ema = copy.deepcopy(net).eval()
for p in ema.parameters():
    p.requires_grad_(False)
mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


def to_tensor(batch):
    return ((torch.from_numpy(np.ascontiguousarray(batch)).permute(0, 3, 1, 2).float() / 255) - mean) / std


def augment(img):
    """What changes between frames at run time: the crop box jitters with the landmarks (the roll is already removed by the
    normalisation: small rotations only), the light moves, the image blurs."""
    s = img.shape[0]
    a, sc, shift = np.deg2rad(rng.uniform(-2, 2)), rng.uniform(0.96, 1.04), rng.uniform(-0.03, 0.03, 2) * s
    M = np.array([[sc * np.cos(a), -sc * np.sin(a), 0], [sc * np.sin(a), sc * np.cos(a), 0]])
    M[:, 2] = np.array([s / 2, s / 2]) - M[:, :2] @ np.array([s / 2, s / 2]) + shift
    out = cv2.warpAffine(img, M, (s, s), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    out = (out - 127.5) * rng.uniform(0.75, 1.25) + 127.5 + rng.uniform(-30, 30)
    out *= rng.uniform(0.9, 1.1, 3)  # white balance
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.5))
    return np.clip(out, 0, 255).astype(np.uint8)


def ema_update(step):
    decay = min(0.999, (1 + step) / (10 + step))
    with torch.no_grad():
        for e, m in zip(ema.state_dict().values(), net.state_dict().values(), strict=True):
            e.mul_(decay).add_(m, alpha=1 - decay) if e.dtype.is_floating_point else e.copy_(m)


def evaluate():
    out = []
    with torch.no_grad():
        for i in range(0, len(val_X), 64):
            out.append(ema.radians(to_tensor(val_X[i:i + 64])).numpy())
    return np.degrees(np.abs(np.concatenate(out) - val_A)).mean(0)


steps = args.epochs * (len(X) // args.batch)
opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
best, t0, step = np.inf, time.time(), 0
print(f"zero-prediction baseline on validation: MAE {np.degrees(np.abs(val_A - A.mean(0))).mean(0).round(2)} deg", flush=True)
for epoch in range(args.epochs):
    order = rng.permutation(len(X))
    losses = []
    for b in range(len(X) // args.batch):
        idx = order[b * args.batch:(b + 1) * args.batch]
        x = to_tensor(np.stack([augment(X[i]) for i in idx]))
        y = (torch.from_numpy(A[idx]) - net.mu) / net.sd
        pred, feat_pred = net.forward_train(x)
        loss = torch.nn.functional.smooth_l1_loss(pred, y, beta=0.3) + args.feat_weight * torch.nn.functional.mse_loss(feat_pred, torch.from_numpy(F[idx]))
        opt.zero_grad(), loss.backward(), opt.step(), sched.step()
        step += 1
        ema_update(step)
        losses.append(loss.item())
        if b % 50 == 0:
            print(f"  epoch {epoch + 1} batch {b}/{len(X) // args.batch} loss {np.mean(losses[-50:]):.3f} ({time.time() - t0:.0f} s)", flush=True)
    mae = evaluate()
    print(f"epoch {epoch + 1}/{args.epochs}: train loss {np.mean(losses):.3f}, validation MAE pitch {mae[0]:.2f} yaw {mae[1]:.2f} deg "
          f"({time.time() - t0:.0f} s)", flush=True)
    if mae.sum() < best:
        best = mae.sum()
        UNISTUDENT_PATH.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in ema.state_dict().items()}, str(UNISTUDENT_PATH))
        print("  kept", flush=True)
