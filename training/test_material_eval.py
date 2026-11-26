"""material_eval's per-item crop (C5, --item-box): off crops the config box, on crops each frame to its own item."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'packages' / 'perception'))
import material_eval  # noqa: E402


def test_item_box_crops_each_frame_to_its_item(tmp_path):
    img = np.zeros((480, 640, 3), np.uint8)
    img[100:140, 200:260] = 255                                  # the item, 60 x 40 px
    cv2.imwrite(str(tmp_path / 'f.png'), img)
    row = {'file': 'f.png', 'box': [200, 100, 260, 140]}
    fixed = {'u': [0.18, 0.80], 'v': [0.48, 1.0]}
    off = material_eval.read([row], tmp_path, fixed)[0]
    on = material_eval.read([row], tmp_path, fixed, item_margin=1.4)[0]
    assert off.mean() == 0                                       # the config box misses this item
    assert on.shape[:2] == (56, 84)                              # 40 x 1.4, 60 x 1.4
    assert (on > 0).mean() > 0.4                                 # the item fills >= 40 % of the crop


def test_item_box_is_clipped_to_the_frame():
    b = material_eval.item_crop_box([0, 0, 64, 48], 2.0, 640, 480)
    assert b == {'u': [0.0, 0.15], 'v': [0.0, 0.15]}
