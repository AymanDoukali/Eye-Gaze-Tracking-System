import cv2
import numpy as np
import pytest

from gazetrack import dl

F, W, H = 914.0, 1280, 720


def _scene(roll_deg=0.0, centre=(700.0, 330.0), span=200.0):
    """A black frame, the 6 face points spread symmetrically along the head's x axis (outer eye corners `span` px apart,
    centre of the 6 points on `centre`), and a MediaPipe-style pose rolled by `roll_deg` about the viewing axis."""
    a = np.deg2rad(roll_deg)
    along = np.array([np.cos(a), -np.sin(a)])  # the head's x axis in the image (y down)
    pts = np.zeros((478, 3))
    for idx, k in zip(dl.FACE6, (-1 / 2, -1 / 6, 1 / 6, 1 / 2, -1 / 4, 1 / 4), strict=True):
        pts[idx, :2] = np.array(centre) + k * span * along
    pose = np.eye(4)
    pose[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    pose[2, 3] = -41.8
    return np.zeros((H, W, 3), np.uint8), pts, pose


def _dot_at(crop):
    m = crop.sum(axis=2).astype(float)
    y, x = np.indices(m.shape)
    return (x * m).sum() / m.sum(), (y * m).sum() / m.sum()


def test_the_face_centre_lands_in_the_middle_of_the_crop():
    frame, pts, pose = _scene(centre=(900.0, 200.0))
    cv2.circle(frame, (900, 200), 3, (255, 255, 255), -1)
    crop, _ = dl.normalize_face(frame, pts, pose, F)
    assert crop.shape == (224, 224, 3) and np.hypot(*(np.array(_dot_at(crop)) - 112)) <= 1.0


def test_the_roll_is_removed_and_the_outer_eye_corners_are_144_px_apart_whatever_the_face_size_in_the_image():
    for span in (150.0, 260.0):
        frame, pts, pose = _scene(roll_deg=20, span=span)
        dots = []
        for idx in dl.OUTER_CANTHI:
            f = frame.copy()
            cv2.circle(f, tuple(np.round(pts[idx, :2]).astype(int)), 2, (255, 255, 255), -1)
            dots.append(_dot_at(dl.normalize_face(f, pts, pose, F)[0]))
        (x0, y0), (x1, y1) = dots
        assert abs(y1 - y0) <= 1.5  # horizontal: the roll is gone
        assert abs(x1 - x0) == pytest.approx(960 * dl.FACE_WIDTH_CM / 60, rel=0.03)
    other = dl.normalize_face(frame, pts, pose, 700.0)[1]  # a different assumed focal only changes the perspective
    assert np.allclose(other @ other.T, np.eye(3))


def test_denormalising_is_the_inverse_rotation_and_straight_ahead_looks_at_the_camera_axis_of_the_crop():
    _, pts, pose = _scene(roll_deg=15, centre=(300.0, 500.0))
    _, R = dl.normalize_face(np.zeros((H, W, 3), np.uint8), pts, pose, F)
    p, y = dl.denormalize_gaze(0.0, 0.0, R)
    forward = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])
    assert forward == pytest.approx(R[2], abs=1e-9)  # (0, 0) of the normalised camera = its optical axis, seen from the real camera
    g = np.array([0.2, -0.1, 0.97])
    g /= np.linalg.norm(g)
    gp, gy = dl._vector_to_pitchyaw(R @ g)  # camera -> normalised
    back = dl.denormalize_gaze(gp, gy, R)
    assert back == pytest.approx(dl._vector_to_pitchyaw(g), abs=1e-9)


@pytest.mark.skipif(not dl.UNIGAZE_PATH.exists(), reason="UniGaze weights not downloaded")
def test_unigaze_loads_strictly_and_answers_per_frame():
    net = dl.load_unigaze()
    x = np.random.default_rng(0).integers(0, 255, (2, 224, 224, 3), dtype=np.uint8)
    p, y, f = dl.unigaze_forward(net, x)
    assert p.shape == y.shape == (2,) and f.shape == (2, 768) and np.isfinite(f).all() and np.abs([p, y]).max() < 3


@pytest.mark.skipif(not dl.STUDENT_IMAGENET_PATH.exists(), reason="ImageNet ResNet18 weights not present")
def test_unistudent_answers_in_radians_through_its_buffers_and_round_trips_its_weights(tmp_path):
    import torch
    from safetensors.torch import load_file, save_file

    net = dl.load_unistudent(imagenet=True)
    net.mu.copy_(torch.tensor([0.1, -0.2])), net.sd.copy_(torch.tensor([0.05, 0.3]))
    x = torch.zeros(2, 3, 224, 224)
    with torch.no_grad():
        std_out, feat = net.forward_train(x)
        assert std_out.shape == (2, 2) and feat.shape == (2, 768)
        assert torch.allclose(net.radians(x), net(x) * net.sd + net.mu)
    path = tmp_path / "s.safetensors"
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, str(path))
    again = dl.load_unistudent(path)
    assert set(load_file(str(path))) == set(again.state_dict())
    p, y = dl.unistudent_forward(again, np.zeros((3, 224, 224, 3), np.uint8))
    assert p.shape == y.shape == (3,) and np.allclose(p, dl.unistudent_forward(net, np.zeros((3, 224, 224, 3), np.uint8))[0], atol=1e-5)


def test_unistudent_gaze_is_the_normalise_forward_denormalise_chain(monkeypatch):
    frame, pts, pose = _scene(roll_deg=10, centre=(500.0, 300.0))
    monkeypatch.setattr(dl, "unistudent_forward", lambda net, crops: (np.array([0.12]), np.array([-0.2])))
    npitch, nyaw, pitch, yaw = dl.unistudent_gaze(None, frame, pts, pose, F)
    _, R = dl.normalize_face(frame, pts, pose, F)
    assert (npitch, nyaw) == pytest.approx((0.12, -0.2))
    assert (pitch, yaw) == pytest.approx(tuple(dl.denormalize_gaze(0.12, -0.2, R)))
