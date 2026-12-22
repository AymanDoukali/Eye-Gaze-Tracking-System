import numpy as np

from gazetrack.eyepatch import HALF_H, SPAN, WIDTH, eye_patch, photo_features


def _patch(u0=0.0, v0=0.0, r=0.2, lid=None):
    """White patch with a dark disc of radius r (eye widths) centred at (u0, v0); `lid`: everything above this v is white."""
    h, w = 2 * HALF_H, int(SPAN * WIDTH)
    vv, uu = np.mgrid[:h, :w]
    u, v = (uu + 0.5 - w / 2) / WIDTH, (vv + 0.5 - h / 2) / WIDTH
    img = np.where((u - u0) ** 2 + (v - v0) ** 2 < r * r, 60.0, 200.0).astype(np.float32)
    if lid is not None:
        img[v < lid] = 200.0
    return img


def test_centroid_and_edges_follow_the_disc_to_a_fraction_of_a_pixel():
    for v0 in (-0.05, 0.0, 0.04):
        cx, cy, area, top, bot = photo_features(_patch(0.03, v0))
        assert abs(cx - 0.03) < 0.01 and abs(cy - v0) < 0.01  # 0.01 eye width = 0.64 px
        assert abs(bot - (v0 + 0.173)) < 0.02 and abs(top - (v0 - 0.173)) < 0.02  # half-maximum of a disc's chord profile: 0.866 r
        assert 3.5 < area / photo_features(_patch(0.03, v0, r=0.1))[2] < 5.2  # contrast-weighted area: proportional to the disc's


def test_a_lid_over_the_top_moves_top_but_not_the_bottom_of_the_iris():
    free = photo_features(_patch(0, 0.0))
    covered = photo_features(_patch(0, 0.0, lid=-0.05))
    assert covered[3] > free[3] + 0.08         # the top edge is now the lid
    assert abs(covered[4] - free[4]) < 0.01    # the iris bottom is unchanged
    assert covered[2] < free[2]


def test_eye_patch_removes_roll_and_scale():
    img = np.full((200, 300), 200, np.uint8)
    pa, pb = np.array([100.0, 100.0]), np.array([140.0, 100.0])  # 40 px wide
    cv2 = __import__("cv2")
    cv2.circle(img, (120, 100), 8, 60, -1)
    a = photo_features(eye_patch(img, pa, pb))
    # same eye seen twice as large and rolled 20 degrees
    M = cv2.getRotationMatrix2D((120, 100), 20, 2.0)
    big = cv2.warpAffine(img, M, (300, 200), flags=cv2.INTER_CUBIC, borderValue=200)
    ca, cb = (M @ np.r_[pa, 1]), (M @ np.r_[pb, 1])
    b = photo_features(eye_patch(big, ca, cb))
    assert np.allclose(a, b, atol=0.02)
