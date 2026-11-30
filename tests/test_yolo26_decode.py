"""yolo26_card.decode: the end-to-end YOLO26 head's boxes are normalized (cx, cy, w, h)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from yolo26_card import compare, decode  # noqa: E402


def test_decode_reads_boxes_as_centre_size():
    logits = np.full((3, 80), -20.0)
    logits[0, 16] = 5.0                                   # dog, confident
    boxes = np.array([[0.5, 0.5, 0.2, 0.4], [0.1, 0.1, 0.1, 0.1], [0.9, 0.9, 0.1, 0.1]])
    d = decode(logits, boxes, size=100, conf=0.5)
    assert len(d) == 1
    x0, y0, x1, y1, s, c = d[0]
    assert c == 16 and s > 0.99
    assert np.allclose([x0, y0, x1, y1], [40.0, 30.0, 60.0, 70.0])


def test_a_box_matches_itself_and_a_shifted_one_does_not():
    logits = np.full((1, 80), -20.0)
    logits[0, 2] = 4.0
    a = decode(logits, np.array([[0.5, 0.5, 0.3, 0.3]]))
    assert compare(a, a)[0] == 1.0
    b = decode(logits, np.array([[0.9, 0.9, 0.1, 0.1]]))
    assert compare(a, b)[0] == 0.0
