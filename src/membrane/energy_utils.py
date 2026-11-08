"""Small array helpers shared by the P1 energy modules."""

from __future__ import annotations

import numpy as np


def _scatter(target, faces, values):
    for k in range(3):
        np.add.at(target, faces[:, k], values[:, k])
