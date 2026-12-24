import numpy as np

from gazetrack.protocol import (
    GUIDE_POSES,
    FastModel,
    FixationGate,
    HeadGuide,
    SweepPath,
    TrialQueue,
    add_cover,
    head_compensation,
    lag_diagnostic,
    pursuit_lost,
    refresh_targets,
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
    wander = [(t, v + np.r_[0.2 * np.clip((t - 1.4) / 0.8, 0, 1) * np.ones(4), 0, 0], e, f)  # slow drift after landing
              for t, v, e, f in _frames(rng, 1.3, A, B)]
    assert _run(wander).reasons == ["dispersion"]  # alone, the unsteady fixation is rejected ...
    assert _run(wander, median_disp=4.0).ok  # ... but accepted when the other fixations at this height are as unsteady


def test_posture_guide_tells_what_to_do_and_accepts_the_looser_tolerances():
    ref = _oval()
    g = HeadGuide(ref, 0.0, 0.0, 0.2, 0.05)
    assert g.update(0.0, _oval((650, 365), 125))  # 4 % bigger and a few px off: fine for the posture screen
    assert not g.update(1.0, _oval((650, 365), 140)) and g.hint(_oval((650, 365), 140)) == "Reculez un peu"  # bigger = closer
    assert g.hint(_oval((650, 365), 100)) == "Rapprochez-vous"
    assert g.hint(_oval((700, 360), 120)) == "Decalez-vous vers la gauche"  # the ghost is on the left of the live outline
    assert g.hint(_oval((560, 360), 120)) == "Decalez-vous vers la droite"
    assert g.hint(_oval((640, 420), 120)) == "Placez-vous plus haut" and g.hint(_oval((640, 300), 120)) == "Placez-vous plus bas"
    assert g.hint(None) == "Placez votre visage devant la camera"
    assert not HeadGuide(ref, 0.0, 0.0).update(0.0, _oval((650, 365), 125))  # the guide's own tolerances are tighter
    side, front = HeadGuide(ref, 1.0, 0.0), HeadGuide(ref, 0.0, 1.0)
    lean = _oval((640 + side.shift, 360), 120 * 1.05)  # leaning sideways brings the face 5 % closer
    assert side.update(0.0, lean) and not HeadGuide(ref, 0.0, 0.0, tol_scale=0.035).update(0.0, _oval((640, 360), 126))
    assert front.tol_scale < side.tol_scale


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


def test_fast_model_radius_follows_the_fixation_rows_only():
    """Head trials have a constant target: their residuals are tiny and must not shrink R below the error of a moving dot."""
    rng = np.random.default_rng(0)
    gaze = rng.uniform(0.05, 0.95, size=(12, 2))
    fix = np.c_[0.067 * (gaze[:, 0] - 0.5) + rng.normal(scale=0.01, size=12), 0.05 * (gaze[:, 1] - 0.5) + rng.normal(scale=0.01, size=12)]
    V = np.c_[fix, fix, np.zeros((12, 2))]
    head = np.tile(np.r_[0.0, 0.0, 0.0, 0.0, 0.1, 0.0], (60, 1)) + rng.normal(scale=0.002, size=(60, 6))
    allV, Y = np.vstack([V, head]), np.vstack([gaze * SCREEN, np.tile(np.array(SCREEN) / 2, (60, 1))])
    groups = list(range(12)) + [100 + i // 20 for i in range(60)]
    on_all = FastModel(SCREEN, head=True).fit(allV, Y, groups)
    on_fix = FastModel(SCREEN, head=True).fit(allV, Y, groups, r_rows=np.arange(72) < 12)
    assert on_fix.r_px >= on_all.r_px and on_fix.r_px > 0


def _centre_heavy_cover():
    """What steps 1-2 leave on a real session: ~20 frames in most cells, the middle and the bottom middle full."""
    c = np.full((5, 5), 30.0)
    c[2, 2], c[4, 2], c[2, 1], c[2, 3] = 700.0, 370.0, 300.0, 300.0
    return c


def _run_sweeps(cover, seed, adaptive):
    """The three sweeps of the session in order; the frames they give are counted as the runner does."""
    c = cover.copy()
    for k, (dur, speeds, rest) in enumerate(((40, None, None), (20, [120, 160, 200], 0.5), (25, None, None))):
        path = SweepPath(SCREEN, dur, seed + k, speeds, rest, cover=c if adaptive else None, fps=30.0)
        add_cover(c, path.target_at(np.arange(1.5, dur, 1 / 30)), SCREEN)
    return c


def test_sweeps_start_in_the_emptiest_cell_and_go_to_the_next_empty_one():
    cell = lambda xy: (int(xy[1] / SCREEN[1] * 5), int(xy[0] / SCREEN[0] * 5))
    cover = np.full((5, 5), 200.0)
    cover[4, 4] = 0.0  # nothing yet in the bottom right corner
    for seed in range(5):
        assert cell(SweepPath(SCREEN, 20, seed, cover=cover).a[0]) == (4, 4)
    cover[0, 0] = 0.0  # two empty corners: start in one, first sweep to the other
    for seed in range(5):
        path = SweepPath(SCREEN, 20, seed, cover=cover)
        assert {cell(path.a[0]), cell(path.b[1])} == {(0, 0), (4, 4)}
        assert np.hypot(*(path.b[1] - path.a[1])) >= 350  # still a real sweep


def test_coverage_driven_sweeps_fill_the_edges_the_random_ones_leave_empty():
    start = _centre_heavy_cover()
    edge = np.ones((5, 5), bool)
    edge[1:4, 1:4] = False
    rnd = [_run_sweeps(start, s * 10, False) for s in range(6)]
    ada = [_run_sweeps(start, s * 10, True) for s in range(6)]
    assert np.median([c.min() for c in ada]) > 2 * np.median([c.min() for c in rnd])
    assert np.median([c[edge].min() for c in ada]) >= 80  # every edge cell gets a real share (random: ~30)
    assert np.median([c[edge].mean() for c in ada]) > 1.5 * np.median([c[edge].mean() for c in rnd])
    assert (SweepPath(SCREEN, 20, 3).target_at(0.0) == SweepPath(SCREEN, 20, 3, cover=None).target_at(0.0)).all()  # no cover: as before


def test_a_refresh_starts_from_the_weak_area_and_covers_the_screen():
    grid = np.array([(x, y) for x in (100, 500, 960, 1400, 1800) for y in (60, 300, 540, 800, 1020)], float)
    error = np.where((grid[:, 0] > 1300) & (grid[:, 1] > 700), 200.0, 40.0)
    dots = refresh_targets((1920, 1080), np.c_[grid, error], candidates=grid)
    xy = np.array([(d.x, d.y) for d in dots])
    assert len({tuple(p) for p in xy}) == 6
    assert ((xy[:, 0] > 1300) & (xy[:, 1] > 700)).sum() >= 2  # 4 of the 25 nodes are weak
    assert xy[:, 0].min() < 600 and xy[:, 1].min() < 400
    default = refresh_targets((1920, 1080), np.c_[grid, error])
    assert all(0 < d.x < 1920 and 0 < d.y < 1080 for d in default)
