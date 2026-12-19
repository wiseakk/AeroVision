"""Fresh folds for the post-Alpha 4 sprint. Keep the existing renderer and severity."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json

from .data import plan, records
from .invalid import jobs

FOLDS = {"development": (695011, 360, 180), "blind": (695012, 600, 300)}
LOCK = Path(__file__).with_name("rc-splits.json")


@lru_cache
def partitions():
    old = [row for _, _, rows in plan() for row in rows]
    old += [row for _, group in jobs() for row, _ in group]
    used = {row[2] for row in old}
    old_ids = {row[0] for row in old}
    groups = {(s,c): rows for s,c,rows in plan(FOLDS, used)}
    rows = sum(groups.values(), [])
    ids = {row[0] for row in rows}
    labels = [r[2] for r in rows if r[2]]
    if len(ids) != len(rows) or ids & old_ids or len(set(labels)) != len(labels) or set(labels) & used:
        raise ValueError("Overlapping samples")
    return groups


def manifest():
    return {f"{s}-{'1A' if c else '1'}": sha256(json.dumps(rows).encode()).hexdigest()
            for (s,c),rows in partitions().items()}


def fold(name, compact):
    if name not in FOLDS:
        return records(name, compact)
    if manifest() != json.loads(LOCK.read_bytes()):
        raise RuntimeError("New fold differs from frozen plan")
    return partitions()[name,compact]


if __name__ == "__main__":
    print(json.dumps(manifest(), indent=2))
