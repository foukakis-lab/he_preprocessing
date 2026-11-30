"""Registry of reference updates (Q4, D6, D7): written by ``tools/refs.py``.

The references in ``tests/reference/`` are local-only and captured from the
old code. After the owner approves a ``fix`` or ``swap`` step, ``refs.py
update`` replaces the affected outputs with the new code's and appends an
entry here; ``refs.py add`` does the same for entries that newly work (D6).
``refs.py replay`` re-applies this list after a fresh capture, checking every
key against the hash of its latest entry.

Only step ids, keys, hashes, statuses, reasons and measured differences are
kept here, never data. Entries are in the order they were applied; do not
edit them by hand. One entry::

    {
        "step": "S46",                 # step that approved the change
        "action": "update",            # "update" (old output kept in history/)
                                       # or "add" (no history)
        "run": "synthetic",            # tests/reference/<run>
        "reason": "...",
        "keys": [
            {
                "key": "<dir>/<input>__<variant>",
                "old_status": "ok",    # status before the change
                "status": "ok",        # "ok" or "error"
                "hash": "<sha256>",    # npz.content_hash of the new output
                                       # (None when status is "error")
                "error": None,         # the message when status is "error"
                "max_abs_diff": 0.5,   # new vs old output (None unless both ok)
                "share_differing": 0.01,
                "problems": [],        # structural differences (dtype, shape...)
            },
        ],
    }
"""

from __future__ import annotations

from typing import Any

UPDATES: list[dict[str, Any]] = [
    {
        "step": "S12",
        "action": "add",
        "run": "synthetic",
        "reason": "S12 fix: rgb2hsd works on single tiles (HWC); old code raised AxisError",
        "keys": [
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/black__uint8_hwc",
                "old_status": "error",
                "status": "ok",
                "hash": "eb3463930c7dd4af6e7dba9e9b198147f2ddfe4abdfd91e33ede8330a6369f0c",
                "error": None,
                "max_abs_diff": None,
                "share_differing": None,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/he_01__uint8_hwc",
                "old_status": "error",
                "status": "ok",
                "hash": "e20f595caa2f2b2d34ce154b0cb48754624e59c975202560c4ac8dc419809a4e",
                "error": None,
                "max_abs_diff": None,
                "share_differing": None,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/he_03__uint8_hwc",
                "old_status": "error",
                "status": "ok",
                "hash": "b1c98549e0f933c1aa59612df23ca749f3d1ed9b91f803f25e9dd6aea465af59",
                "error": None,
                "max_abs_diff": None,
                "share_differing": None,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/he_dark__uint8_hwc",
                "old_status": "error",
                "status": "ok",
                "hash": "b61ac89f4c02edc7f1f985254740811754b7f207cd299a69e8f36bfbf7611fcc",
                "error": None,
                "max_abs_diff": None,
                "share_differing": None,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/he_light__uint8_hwc",
                "old_status": "error",
                "status": "ok",
                "hash": "134855408f9eccfde21e075fac1f37480d3da182a7a0a3269a6709041392e7fa",
                "error": None,
                "max_abs_diff": None,
                "share_differing": None,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/nonsquare_200x300__uint8_hwc",
                "old_status": "error",
                "status": "ok",
                "hash": "16b22f0191a5d74c660ddc737f0d3f660d15b242bab09fa4c460466fa36ec1f5",
                "error": None,
                "max_abs_diff": None,
                "share_differing": None,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/pen_red__uint8_hwc",
                "old_status": "error",
                "status": "ok",
                "hash": "a541482c314b897a6c6541ca531b663001ccdf78b25985aaa373cca722bf521e",
                "error": None,
                "max_abs_diff": None,
                "share_differing": None,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/saturated__uint8_hwc",
                "old_status": "error",
                "status": "ok",
                "hash": "160b659722c87644ca5d40e21d9f43d05c73b7aecbc2fabe49d68c595333f9c8",
                "error": None,
                "max_abs_diff": None,
                "share_differing": None,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/tiny_16__uint8_hwc",
                "old_status": "error",
                "status": "ok",
                "hash": "32b1963589fa5a236ac5a05b215b6db0a9d8e221a60f906a5e9e069c275f3a72",
                "error": None,
                "max_abs_diff": None,
                "share_differing": None,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/white__uint8_hwc",
                "old_status": "error",
                "status": "ok",
                "hash": "4121f1a4ce6e1a27a8de1dd6877fc545a7b2da366726d624b6bccb86cac4d8e2",
                "error": None,
                "max_abs_diff": None,
                "share_differing": None,
                "problems": [],
            },
        ],
    },
    {
        "step": "S12b",
        "action": "update",
        "run": "synthetic",
        "reason": "S12b fix: rgb2hsd scales uint8 input to [0, 1] (was 0-255 with inf/nan for zero pixels)",
        "keys": [
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/black__uint8_hwc",
                "old_status": "ok",
                "status": "ok",
                "hash": "7899314ef0350ef8f64e264cfa0dea576326f7a74853b79559f39adfbf7cae1c",
                "error": None,
                "max_abs_diff": float("inf"),
                "share_differing": 1.0,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/he_01__uint8_hwc",
                "old_status": "ok",
                "status": "ok",
                "hash": "e097c68c6998e28a30d551fc4c2f47406bc7bd6c7077f1a49bdda93fce3825ed",
                "error": None,
                "max_abs_diff": 5.541263545158428,
                "share_differing": 0.9970550537109375,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/he_03__uint8_hwc",
                "old_status": "ok",
                "status": "ok",
                "hash": "be044351dc0f69bd9a165bcc12e8ba8cbf8d44989d7fe97bf16619697a393189",
                "error": None,
                "max_abs_diff": 5.541263545158428,
                "share_differing": 0.97467041015625,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/he_dark__uint8_hwc",
                "old_status": "ok",
                "status": "ok",
                "hash": "d1f1f1c3a60dd7e6773c8d7989ced4df587792c4867597fb5d2d45c42d320659",
                "error": None,
                "max_abs_diff": 5.541263545158428,
                "share_differing": 0.9970296223958334,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/he_light__uint8_hwc",
                "old_status": "ok",
                "status": "ok",
                "hash": "31eeb3414258686f9ae04f504ee8c75d423faafd8568e634b6e800a89a782c42",
                "error": None,
                "max_abs_diff": 5.541263545158428,
                "share_differing": 0.9969584147135416,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/nonsquare_200x300__uint8_hwc",
                "old_status": "ok",
                "status": "ok",
                "hash": "24a3604e174fab344b5d7dbe29a4088c5f10d299f7ac761eadd3c8d160bdabdb",
                "error": None,
                "max_abs_diff": 5.541263545158428,
                "share_differing": 0.9758055555555556,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/pen_red__uint8_hwc",
                "old_status": "ok",
                "status": "ok",
                "hash": "9251c77b813df2842bf8ae6456cc374932747ffcc7ad9a54b75fd0148e47b730",
                "error": None,
                "max_abs_diff": 5.541263545158428,
                "share_differing": 0.99676513671875,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/saturated__uint8_hwc",
                "old_status": "ok",
                "status": "ok",
                "hash": "0354315692872b2638db0f9b4aa5010441fc53f99eb7bf3e36cc7add6a631c60",
                "error": None,
                "max_abs_diff": float("inf"),
                "share_differing": 0.9805196126302084,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/tiny_16__uint8_hwc",
                "old_status": "ok",
                "status": "ok",
                "hash": "2e160582fdc18aa2d0a3cdba104401fe23162f091c7a6d978bd98e69cd99d314",
                "error": None,
                "max_abs_diff": 5.541263545158428,
                "share_differing": 1.0,
                "problems": [],
            },
            {
                "key": "he_preprocessing.utils.image.rgb2hsd/white__uint8_hwc",
                "old_status": "ok",
                "status": "ok",
                "hash": "c9a9ea54442c54b879daf9b4fd79edde0cbad64b6f415b0a10b827f06f07fe57",
                "error": None,
                "max_abs_diff": 5.541263545158426,
                "share_differing": 0.6666666666666666,
                "problems": [],
            },
        ],
    },
]
