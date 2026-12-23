import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("demo_app", Path(__file__).parents[1] / "demo" / "app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)

OVAL = 640 + 100 * np.c_[np.cos(np.linspace(0, 2 * np.pi, 36, endpoint=False)), np.sin(np.linspace(0, 2 * np.pi, 36, endpoint=False))] * [1, 1.3] + [0, -280]


def _guide():
    return app.HeadGuide(OVAL, 0.0, 0.0, 0.2, 0.05)


def test_the_panel_turns_green_on_the_calibration_posture_and_says_what_to_do_otherwise():
    frame, canvas = np.full((720, 1280, 3), 90, np.uint8), np.zeros((1080, 1920, 3), np.uint8)
    g = _guide()
    app.posture_panel(canvas, frame, g, OVAL, 0.0)
    assert g.matched and (canvas[:, :, 1] == 200).any() and canvas.any()
    app.posture_panel(canvas, frame, g, OVAL + [150, 0], 1.0)  # moved right in the image
    assert not g.matched and g.hint(OVAL + [150, 0]) == "Decalez-vous vers la gauche"
    app.posture_panel(canvas, frame, g, None, 2.0)  # no face: still draws the panel and the calibration outline
    assert not g.matched and g.hint(None) == "Placez votre visage devant la camera"
