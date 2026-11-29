TISSUE_HIGH_THRESH: int = 80
TISSUE_LOW_THRESH: int = 10

SCALE_FACTOR: int = 32
TILE_TEXT_COLOR: tuple[int, int, int] = (0, 0, 0)
TILE_TEXT_SIZE: int = 36
TILE_TEXT_BACKGROUND_COLOR: tuple[int, int, int] = (255, 255, 255)
TILE_TEXT_W_BORDER: int = 5
TILE_TEXT_H_BORDER: int = 4

FONT_PATH: str | None = None

IMAGE_EXT: str = "png"
THUMBNAIL_SIZE: int = 300
THUMBNAIL_EXT: str = "jpg"

CELL_COLORS: dict[str, dict[str, str | int]] = {
    "Tumor": {
        "cname": "red",
        "r_channel": 255,
        "g_channel": 0,
        "b_channel": 0,
    },
    "Stroma": {
        "cname": "green",
        "r_channel": 0,
        "g_channel": 128,
        "b_channel": 0,
    },
    "Immune cells": {
        "cname": "purple",
        "r_channel": 128,
        "g_channel": 0,
        "b_channel": 128,
    },
    "Other": {
        "cname": "yellow",
        "r_channel": 255,
        "g_channel": 255,
        "b_channel": 0,
    },
}


class bcolors:
    HEADER: str = "\033[95m"
    OKBLUE: str = "\033[94m"
    OKGREEN: str = "\033[92m"
    WARNING: str = "\033[93m"
    FAIL: str = "\033[91m"
    ENDC: str = "\033[0m"
    BOLD: str = "\033[1m"
    UNDERLINE: str = "\033[4m"
