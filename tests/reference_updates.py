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

UPDATES: list[dict[str, Any]] = []
