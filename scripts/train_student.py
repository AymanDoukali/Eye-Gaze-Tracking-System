"""Distils the teacher (L2CS-Net, 448 px) into a fast student (ResNet18, 192 px). CPU, a few tens of minutes.

    uv run python scripts/train_student.py --train 190432 033507 025018 233638 194858 --monitor 190432 --epochs 8

Inputs: data/cache-training/distill-<stamp>.npz (scripts/distill_data.py). The student only imitates the teacher's angles: it never
sees a gaze label. `--monitor`: the last 12 % (in time) of that session is kept out of the training and picks the epoch to keep;
the session the gaze regression is evaluated on (194956) is never read here. Output: models/student/student_resnet18.safetensors
(derived from the Gaze360 weights: research use only, git-ignored like them)."""
import argparse
import time

import cv2
import numpy as np
import torch
from safetensors.torch import save_file

from gazetrack.config import DATA_DIR
from gazetrack.dl import IMAGENET_MEAN, IMAGENET_STD, STUDENT_PATH, load_student

parser = argparse.ArgumentParser()
parser.add_argument("--train", nargs="+", required=True, help="session stamps")
parser.add_argument("--monitor", required=True, help="stamp whose last 12 %% is the validation set")
parser.add_argument("--epochs", type=int, default=8)
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--threads", type=int, default=4)
args = parser.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(0)
rng = np.random.default_rng(0)

X, Y, val_X, val_Y = [], [], None, None
for stamp in args.train:
    z = np.load(DATA_DIR / "cache-training" / f"distill-{stamp}.npz")
    crops, ang = z["crops"], np.c_[z["pitch"], z["yaw"]]
    if stamp == args.monitor:
        cut = int(len(crops) * 0.88)
        val_X, val_Y = crops[cut + 15:], ang[cut + 15:]  # a gap of 15 samples (~1 s) between the two sides
        crops, ang = crops[:cut], ang[:cut]
    X.append(crops), Y.append(ang)
X, Y = np.concatenate(X), np.concatenate(Y).astype(np.float32)
print(f"train {len(X)} crops, validation {len(val_X)}", flush=True)

net = load_student(imagenet=True).train()
net.mu.copy_(torch.tensor(Y.mean(0))), net.sd.copy_(torch.tensor(Y.std(0)))
mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


def to_tensor(batch):
    return ((torch.from_numpy(np.ascontiguousarray(batch)).permute(0, 3, 1, 2).float() / 255) - mean) / std


def augment(img):
    """What changes between frames at run time: the crop box jitters with the landmarks, the light moves, the image blurs."""
    s = img.shape[0]
    a, sc, shift = np.deg2rad(rng.uniform(-4, 4)), rng.uniform(0.94, 1.06), rng.uniform(-0.05, 0.05, 2) * s
    M = np.array([[sc * np.cos(a), -sc * np.sin(a), 0], [sc * np.sin(a), sc * np.cos(a), 0]])
    M[:, 2] = np.array([s / 2, s / 2]) - M[:, :2] @ np.array([s / 2, s / 2]) + shift
    out = cv2.warpAffine(img, M, (s, s), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    out = (out - 127.5) * rng.uniform(0.75, 1.25) + 127.5 + rng.uniform(-30, 30)
    out *= rng.uniform(0.9, 1.1, 3)  # white balance
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.5))
    return np.clip(out, 0, 255).astype(np.uint8)


def evaluate():
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(val_X), 64):
            out.append(net.degrees(to_tensor(val_X[i:i + 64])).numpy())
    net.train()
    return np.abs(np.concatenate(out) - val_Y).mean(0)


steps = args.epochs * (len(X) // args.batch)
opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
best, t0 = np.inf, time.time()
print(f"zero-prediction baseline on validation: MAE {np.abs(val_Y - Y.mean(0)).mean(0).round(2)} deg", flush=True)
for epoch in range(args.epochs):
    order = rng.permutation(len(X))
    losses = []
    for b in range(len(X) // args.batch):
        idx = order[b * args.batch:(b + 1) * args.batch]
        x = to_tensor(np.stack([augment(X[i]) for i in idx]))
        y = (torch.from_numpy(Y[idx]) - net.mu) / net.sd
        loss = torch.nn.functional.smooth_l1_loss(net(x), y, beta=0.3)
        opt.zero_grad(), loss.backward(), opt.step(), sched.step()
        losses.append(loss.item())
        if b % 50 == 0:
            print(f"  epoch {epoch + 1} batch {b}/{len(X) // args.batch} loss {np.mean(losses[-50:]):.3f} ({time.time() - t0:.0f} s)", flush=True)
    mae = evaluate()
    print(f"epoch {epoch + 1}/{args.epochs}: train loss {np.mean(losses):.3f}, validation MAE pitch {mae[0]:.2f} yaw {mae[1]:.2f} deg "
          f"({time.time() - t0:.0f} s)", flush=True)
    if mae.sum() < best:
        best = mae.sum()
        STUDENT_PATH.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in net.state_dict().items()}, str(STUDENT_PATH))
        print("  kept", flush=True)
