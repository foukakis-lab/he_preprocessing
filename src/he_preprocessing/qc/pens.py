"""Pen mark detection."""

import numpy as np

# ref: https://github.com/CODAIT/deep-histopath/blob/master/deephistopath/wsi/filter.py
PENS_RGB: dict[str, list[tuple[int, int, int]]] = {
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
        (120, 170, 200),
        (175, 210, 230),
        (145, 210, 210),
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


def pen_percent(img_np: np.ndarray, pen_color: str) -> float:
    """Fraction (0-1) of pixels matching the thresholds of a pen colour.

    Raises ValueError for a colour not in PENS_RGB. The input is not modified.
    """
    if pen_color not in PENS_RGB:
        raise ValueError(
            f"pen_color='{pen_color}' not supported; use one of {sorted(PENS_RGB)}"
        )
    r, g, b = img_np[..., 0], img_np[..., 1], img_np[..., 2]
    thresholds = PENS_RGB[pen_color]

    if pen_color == "red":
        t = thresholds[0]
        mask = (r > t[0]) & (g < t[1]) & (b < t[2])

        for t in thresholds[1:]:
            mask = mask | ((r > t[0]) & (g < t[1]) & (b < t[2]))

    elif pen_color == "green":
        t = thresholds[0]
        mask = (r < t[0]) & (g > t[1]) & (b > t[2])

        for t in thresholds[1:]:
            mask = mask | (r < t[0]) & (g > t[1]) & (b > t[2])

    elif pen_color == "blue":
        t = thresholds[0]
        mask = (r < t[0]) & (g < t[1]) & (b > t[2])

        for t in thresholds[1:]:
            mask = mask | (r < t[0]) & (g < t[1]) & (b > t[2])

    else:
        raise ValueError(
            f"pen_color='{pen_color}' not supported; use one of {sorted(PENS_RGB)}"
        )

    percentage: float = mask.mean()
    # percentage = np.round(percentage, decimals=5) if percentage > 0 else 0

    return percentage
