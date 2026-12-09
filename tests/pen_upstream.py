"""Pen threshold lists of upstream deep-histopath, shared by the pen tests.

Source: CODAIT/deep-histopath ``deephistopath/wsi/filter.py``
(``filter_red_pen``, ``filter_green_pen``, ``filter_blue_pen``), triples in call
order: red (red_lower, green_upper, blue_upper), green (red_upper, green_lower,
blue_lower), blue (red_upper, green_upper, blue_lower).
"""

import itertools

import numpy as np

UPSTREAM = {
    "red": [
        (150, 80, 90),
        (110, 20, 30),
        (185, 65, 105),
        (195, 85, 125),
        (220, 115, 145),
        (125, 40, 70),
        (200, 120, 150),
        (100, 50, 65),
        (85, 25, 45),
    ],
    "green": [
        (150, 160, 140),
        (70, 110, 110),
        (45, 115, 100),
        (30, 75, 60),
        (195, 220, 210),
        (225, 230, 225),
        (170, 210, 200),
        (20, 30, 20),
        (50, 60, 40),
        (30, 50, 35),
        (65, 70, 60),
        (100, 110, 105),
        (165, 180, 180),
        (140, 140, 150),
        (185, 195, 195),
    ],
    "blue": [
        (60, 120, 190),
        (120, 170, 200),
        (175, 210, 230),
        (145, 180, 210),
        (37, 95, 160),
        (30, 65, 130),
        (130, 155, 180),
        (40, 35, 85),
        (30, 20, 65),
        (90, 90, 140),
        (60, 60, 120),
        (110, 110, 175),
    ],
}


def pen_mask(img, color):
    """Pixels matched by any upstream triple of ``color`` (True = pen)."""
    r, g, b = (img[..., i].astype(int) for i in range(3))
    mask = np.zeros(r.shape, dtype=bool)
    for t in UPSTREAM[color]:
        if color == "red":
            mask |= (r > t[0]) & (g < t[1]) & (b < t[2])
        elif color == "green":
            mask |= (r < t[0]) & (g > t[1]) & (b > t[2])
        else:
            mask |= (r < t[0]) & (g < t[1]) & (b > t[2])
    return mask


def boundary_grid(color):
    """All combinations of per-channel {t-1, t, t+1} threshold values, 0 and 255.

    Returned as an (N, 1, 3) uint8 image.
    """
    axes = []
    for channel in range(3):
        values = {0, 255}
        for t in UPSTREAM[color]:
            values.update(v for v in (t[channel] - 1, t[channel], t[channel] + 1))
        axes.append(sorted(v for v in values if 0 <= v <= 255))
    grid = np.array(list(itertools.product(*axes)), dtype=np.uint8)
    return grid.reshape(-1, 1, 3)
