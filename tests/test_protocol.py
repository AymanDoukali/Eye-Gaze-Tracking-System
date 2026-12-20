import numpy as np

from gazetrack.protocol import (
    GUIDE_POSES,
    FastModel,
    FixationGate,
    HeadGuide,
    SweepPath,
    TrialQueue,
    head_compensation,
    lag_diagnostic,
    posture_checks,
    pursuit_lost,
    session_plan,
)

SCREEN = (1920, 1080)
DIAG = np.hypot(*SCREEN)
SIGMA = np.full(6, 0.01)


def test_plan_covers_corners_starts_with_anchors_and_never_makes_a_small_jump():
    for seed in range(20):
        plan = session_plan(SCREEN, seed)
        xy = np.array([(t.x, t.y) for t in plan])
        assert len(plan) == 33 and sum(t.kind == "validation" for t in plan) == 8
        assert np.allclose((plan[0].x, plan[0].y), (SCREEN[0] / 2, SCREEN[1] / 2))
        assert all(t.anchor for t in plan[:9]) and not any(t.anchor for t in plan[9:])
        assert (np.hypot(*np.diff(xy, axis=0).T) >= 0.25 * DIAG - 1e-6).all()
        assert ((xy[:, 0] < 0.11 * SCREEN[0]) & (xy[:, 1] < 0.11 * SCREEN[1])).any()  # a fixation reaches each corner
        assert ((xy[:, 0] > 0.89 * SCREEN[0]) & (xy[:, 1] > 0.89 * SCREEN[1])).any()
        assert ((xy > 0.05 * np.array(SCREEN) - 1e-6) & (xy < 0.95 * np.array(SCREEN) + 1e-6)).all()
    assert [t.id for t in plan] == list(range(33))


def test_quick_plan_is_the_anchors_plus_corner_validation():
    plan = session_plan(SCREEN, 1, quick=True)
    assert len(plan) == 13 and sum(t.anchor for t in plan) == 9
    assert all(t.x < 0.2 * SCREEN[0] or t.x > 0.8 * SCREEN[0] for t in plan if t.kind == "validation")


def test_queue_redoes_a_failed_anchor_at_once_and_gives_up_after_two_retries():
    plan = session_plan(SCREEN, 0)
    q = TrialQueue(plan[:12])
    a = q.next()
    q.report(a, False)
    assert q.next() is a and a.attempt == 2  # anchor: immediately
    for _ in range(8):
        q.next()
    other = q.next()
    q.report(other, False)
    assert not other.anchor and q.next() is not other  # the others wait: other is after the queue's last item
    q.report(a, False)
    q.report(a, False)
    assert a in q.failed


def _frames(rng, move_at, a, b, t0=1.0, n=150, blink=(), noise=0.01, ear=0.3):
    out = []
    for i in range(n):
        t = i / 30
        v = (a if (move_at is None or t < move_at) else b) + rng.normal(scale=noise, size=6)
        e = 0.08 if i in blink else ear
        out.append((t, v, e, True))
    return out


def _run(frames, t0=1.0, plausible=None, median_disp=None):
    gate = FixationGate(SIGMA, 0.5)
    started, res = False, None
    for t, v, e, f in frames:
        if not started and t >= t0:
            gate.start(t, median_disp, plausible)
            started = True
        res = gate.push(t, v, e, f) or res
        if res:
            return res
    return res


A, B = np.zeros(6), np.array([0.1, -0.08, 0.1, -0.08, 0, 0])


def test_gate_accepts_a_fixation_that_lands_and_stays():
    r = _run(_frames(np.random.default_rng(0), 1.3, A, B))
    assert r.ok and r.t_move > 1.3 and r.valid_frac > 0.9 and np.allclose(r.vec[:4], B[:4], atol=0.01)


def test_gate_rejects_an_eye_that_never_left_the_old_target_or_came_late():
    rng = np.random.default_rng(1)
    assert _run(_frames(rng, None, A, B)).reasons == ["no_displacement"]
    assert _run(_frames(rng, 4.5, A, B, n=200)).reasons == ["no_displacement"]


def test_gate_without_frames_before_the_target_asks_for_no_jump():
    # after a sweep or a card nothing precedes the target: waiting for a displacement would fail every such target
    assert _run(_frames(np.random.default_rng(5), None, A, A), t0=0.0).ok


def test_gate_head_free_sees_the_head_as_the_jump_and_waits_for_it_to_stop():
    rng = np.random.default_rng(6)
    H = np.array([0, 0, 0, 0, 1.0, 0])  # head x moves by 100 sigma0, the iris does not

    def run(frames, head_free):
        gate, res = FixationGate(SIGMA, 0.5), None
        for t, v, e, f in frames:
            if t == 1.0:
                gate.start(t, None, None, True, head_free)
            res = gate.push(t, v, e, f) or res
            if res:
                break
        return res

    turned = _frames(rng, 1.3, A, H)
    assert run(turned, False).reasons == ["no_displacement"]  # iris only: nothing happened
    r = run(turned, True)
    assert r.ok and r.t_move > 1.3
    drifting = [(t, v + np.r_[0, 0, 0, 0, 1.5 * t, 0], e, f) for t, v, e, f in _frames(rng, 1.3, A, B)]  # eyes land, head keeps turning
    assert run(drifting, False).ok and run(drifting, True).reasons == ["no_landing"]


def test_gate_rejects_a_gaze_elsewhere_but_not_when_no_model_exists_yet():
    rng = np.random.default_rng(2)
    far = lambda v: (False, 900.0)  # fast model: 900 px from the target
    assert _run(_frames(rng, 1.3, A, B), plausible=far).reasons == ["implausible"]
    assert _run(_frames(rng, 1.3, A, B), plausible=lambda v: (True, 80.0)).ok


def test_gate_masks_a_blink_in_the_window_and_rejects_an_unsteady_eye():
    rng = np.random.default_rng(3)
    assert _run(_frames(rng, 1.3, A, B, blink=(58, 59, 60))).ok  # blink: its frames are masked, the rest kept
    r = _run(_frames(rng, 1.3, A, B, noise=0.06))  # lands badly: eye jitters
    assert not r.ok and r.reasons[0] in ("dispersion", "no_landing")
    r = _run(_frames(rng, 1.3, A, B, blink=range(50, 75)))
    assert r.reasons == ["few_valid_frames"]


def test_dispersion_limit_follows_the_height_band():
    rng = np.random.default_rng(4)
    wander = [(t, v + np.r_[0.12 * np.clip((t - 1.4) / 0.8, 0, 1) * np.ones(4), 0, 0], e, f)  # slow drift after landing
              for t, v, e, f in _frames(rng, 1.3, A, B)]
    assert _run(wander).reasons == ["dispersion"]  # alone, the unsteady fixation is rejected ...
    assert _run(wander, median_disp=2.5).ok  # ... but accepted when the other fixations at this height are as unsteady


def test_posture_checks_flag_the_head_the_distance_and_the_position_with_a_hint():
    ref = np.array([0.0, 0.18, 0.0, 0.0, 45.0])
    assert all(ok for _, ok, _ in posture_checks(ref, ref + [0.01, -0.01, 0.3, 0.0, 1.0]))
    bad = {lab: hint for lab, ok, hint in posture_checks(ref, ref + [0.0, -0.06, 0.0, 0.0, 0.0]) if not ok}
    assert list(bad) == ["Tete"]  # 0.06 of head tilt: ~3.4 degrees
    assert [lab for lab, ok, _ in posture_checks(ref, ref + [0, 0, 0, 0, 6.0]) if not ok] == ["Distance"]
    assert posture_checks(ref, ref + [0, 0, 0, 0, 6.0])[2][2] == "Reculez un peu"  # wider eyes: closer
    assert posture_checks(ref, ref + [0, 0, 0, 0, -6.0])[2][2] == "Rapprochez-vous"
    assert [lab for lab, ok, _ in posture_checks(ref, ref + [0, 0, 2.0, 0, 0]) if not ok] == ["Position"]
    assert posture_checks(ref, None)[0][:2] == ("Visage", False)


def test_fast_model_fits_the_anchors_and_flags_a_far_point():
    rng = np.random.default_rng(0)
    xy = np.array([(x, y) for y in (0.05, 0.5, 0.95) for x in (0.05, 0.5, 0.95)]) * SCREEN
    V = np.zeros((9, 6))
    V[:, 0] = V[:, 2] = (xy[:, 0] / SCREEN[0] - 0.5) * 0.1 + rng.normal(scale=0.001, size=9)
    V[:, 1] = V[:, 3] = (xy[:, 1] / SCREEN[1] - 0.5) * 0.06 + rng.normal(scale=0.001, size=9)
    m = FastModel(SCREEN).fit(V, xy)
    assert m.r_px >= 0.12 * DIAG - 1e-6
    assert m.error_px(V, xy).max() < m.r_px
    assert m.error_px(V[0], xy[8])[0] > m.r_px  # a gaze at the opposite corner is far from the target


def test_sweep_path_rests_then_sweeps_inside_the_screen():
    p = SweepPath(SCREEN, 40, seed=3)
    t = np.arange(0, 43, 1 / 30)
    xy = p.target_at(t)
    assert np.allclose(xy[t < 1.5], xy[0]) and (xy >= 0).all() and (xy[:, 0] <= SCREEN[0]).all()
    speed = np.hypot(*np.diff(xy, axis=0).T) * 30
    assert 150 < speed[t[1:] > 1.5].mean() < 450 and speed.max() < 900
    rest = np.hypot(*np.diff(p.target_at(np.array([p.t1[1], p.t1[1] + 0.2])), axis=0).T)  # rest at the end of a sweep
    assert rest[0] < 1e-6


def test_pursuit_lost_flags_only_long_excursions():
    t = np.arange(0, 6, 1 / 30)
    err = np.full(len(t), 100.0)
    err[30:36] = 900  # 0.17 s: a saccade, not lost
    err[90:120] = 900  # 1 s: elsewhere
    lost = pursuit_lost(t, err, 400)
    assert lost[90:120].all() and not lost[30:36].any() and lost.sum() == 30


def test_lag_diagnostic_finds_the_delay_without_noise_and_reports_the_spread():
    p = SweepPath(SCREEN, 40, seed=1)
    t = np.arange(0, 40, 1 / 30)
    pred = p.target_at(t - 0.2)
    d = lag_diagnostic(t, pred, np.ones(len(t), bool), p.target_at)
    assert abs(d["lag_s"] - 0.2) <= 1 / 30 and d["iqr_s"] <= 0.07
    noisy = pred + np.random.default_rng(0).normal(scale=150, size=pred.shape)
    assert np.isfinite(lag_diagnostic(t, noisy, np.ones(len(t), bool), p.target_at)["iqr_s"])


def test_lag_diagnostic_with_no_usable_frame_returns_nan():
    p = SweepPath(SCREEN, 20, seed=1)
    t = np.arange(0, 20, 1 / 30)
    d = lag_diagnostic(t, p.target_at(t), np.zeros(len(t), bool), p.target_at)
    assert np.isnan(d["lag_s"]) and np.isnan(d["iqr_s"])


def _oval(c=(640.0, 360.0), r=120.0):
    a = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    return np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a)]


def test_head_guide_matches_the_pose_after_the_hold_and_not_before():
    ref = _oval()
    poses = {name: (dx, sc) for name, _label, dx, sc in GUIDE_POSES}
    assert set(poses) == {"left", "right", "forward", "back"}
    for dx, sc in poses.values():
        g = HeadGuide(ref, dx, sc)
        assert not g.update(0.0, ref) and not g.done  # still in the neutral posture: not matched
        live = g.ghost  # the user sits exactly on the ghost
        assert g.update(1.0, live) and not g.done  # matched, but the hold has just started
        assert g.update(1.0 + 1.3, live) and g.done and g.held >= 1.2
    left, right, fwd, back = (HeadGuide(ref, *poses[n]) for n in ("left", "right", "forward", "back"))
    assert left.ghost[:, 0].mean() < ref[:, 0].mean() < right.ghost[:, 0].mean()  # left = left of the screen, in the mirror
    assert HeadGuide._radius(fwd.ghost) > HeadGuide._radius(ref) > HeadGuide._radius(back.ghost)
    g = HeadGuide(ref, 1.0, 0.0)  # a lost match restarts the hold; no face = not matched
    g.update(0.0, g.ghost), g.update(0.8, g.ghost)
    assert not g.update(0.9, None) and g.held == 0.0
    g.update(1.0, g.ghost)
    assert not g.update(1.3, ref) and not g.done
    assert not g.update(2.0, _oval((640 + g.shift, 360), 100.0))  # the right place but too far from the camera


def test_head_compensation_tells_eyes_that_counter_rotate_from_eyes_that_follow():
    rng = np.random.default_rng(0)
    head = rng.normal(size=(100, 2))
    comp = np.c_[-head[:, 0], -head[:, 1], -head[:, 0], -head[:, 1], head] + rng.normal(scale=0.2, size=(100, 6))
    follow = np.c_[head[:, 0], head[:, 1], head[:, 0], head[:, 1], head]
    assert head_compensation(comp) < -0.5 < head_compensation(follow)


def test_head_model_learns_from_still_head_and_compensation_then_predicts_head_pointing():
    """Fixations (head still) fix the iris weight, head trials (target constant, head moving) the head's: together
    they predict the case never seen in training, head moving with the iris still. The iris-only model cannot."""
    rng = np.random.default_rng(0)
    iris = lambda gx, gy, hx, hy: np.c_[0.067 * gx - 0.05 * hx, 0.05 * gy - 0.04 * hy, 0.067 * gx - 0.05 * hx,
                                        0.05 * gy - 0.04 * hy, hx, hy]
    gx, gy = rng.uniform(-0.45, 0.45, 40), rng.uniform(-0.45, 0.45, 40)
    fix = iris(gx, gy, 0 * gx, 0 * gy)  # head still
    hx, hy = rng.uniform(-0.3, 0.3, 150), rng.uniform(-0.3, 0.3, 150)
    head = iris(np.zeros(150), np.zeros(150), hx, hy)  # gaze on the centre, head moving
    xy = lambda a, b: (np.c_[a, b] + 0.5) * SCREEN
    V = np.vstack([fix, head])
    Y = np.vstack([xy(gx, gy), xy(np.zeros(150), np.zeros(150))])
    groups = list(range(40)) + [1000 + i // 25 for i in range(150)]
    v2 = FastModel(SCREEN, head=True).fit(V, Y, groups)
    v1 = FastModel(SCREEN).fit(V, Y, groups)
    tx, ty = rng.uniform(-0.4, 0.4, 30), rng.uniform(-0.4, 0.4, 30)  # nose pointing: gaze follows the head, iris at rest
    test = iris(tx, ty, 1.34 * tx, 1.25 * ty)
    target = xy(tx, ty)
    err2 = np.hypot(*(v2.predict(test) - target).T)
    err1 = np.hypot(*(v1.predict(test) - target).T)
    assert np.median(err2) < 60 and np.median(err1) > 200
