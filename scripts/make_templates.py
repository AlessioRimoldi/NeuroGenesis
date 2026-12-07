"""Writes the mod's built-in structure templates (.nbt) from code.

Templates are placed as scene assets (``Template("neurogenesis:<name>")``). Larger ones are easier to build in game
with structure blocks; this script keeps the simple test/demo obstacles reproducible.

    python scripts/make_templates.py      # writes mod/src/main/resources/data/neurogenesis/structure/*.nbt
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

DATA_VERSION = 5023  # Minecraft 26.3 (version.json "world_version")
OUT = Path(__file__).resolve().parent.parent / "mod/src/main/resources/data/neurogenesis/structure"

TAG_INT, TAG_STRING, TAG_LIST, TAG_COMPOUND = 3, 8, 9, 10


def _string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack(">H", len(b)) + b


def _payload(tag: int, value) -> bytes:
    if tag == TAG_INT:
        return struct.pack(">i", value)
    if tag == TAG_STRING:
        return _string(value)
    if tag == TAG_LIST:
        item_tag, items = value
        return struct.pack(">bi", item_tag if items else 0, len(items)) + b"".join(_payload(item_tag, i) for i in items)
    if tag == TAG_COMPOUND:
        out = b""
        for name, (t, v) in value.items():
            out += struct.pack(">b", t) + _string(name) + _payload(t, v)
        return out + b"\x00"
    raise ValueError(tag)


def template(size: tuple[int, int, int], palette: list[str], blocks: dict[tuple[int, int, int], int]) -> bytes:
    """A structure template: ``blocks`` maps (x, y, z) to a palette index; missing positions keep the world's block."""
    root = {
        "DataVersion": (TAG_INT, DATA_VERSION),
        "size": (TAG_LIST, (TAG_INT, list(size))),
        "palette": (TAG_LIST, (TAG_COMPOUND, [{"id": (TAG_STRING, name)} for name in palette])),
        "blocks": (TAG_LIST, (TAG_COMPOUND, [
            {"pos": (TAG_LIST, (TAG_INT, list(pos))), "state": (TAG_INT, state)} for pos, state in sorted(blocks.items())
        ])),
        "entities": (TAG_LIST, (TAG_COMPOUND, [])),
    }
    return gzip.compress(struct.pack(">b", TAG_COMPOUND) + _string("") + _payload(TAG_COMPOUND, root), mtime=0)


def wall_with_gap() -> bytes:
    """A 7 x 3 stone-brick wall (1 thick) with a doorway (1 wide, 2 high) in the middle."""
    blocks = {(x, y, 0): (1 if x == 3 and y < 2 else 0) for x in range(7) for y in range(3)}
    return template((7, 3, 1), ["minecraft:stone_bricks", "minecraft:air"], blocks)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in {"wall_with_gap": wall_with_gap}.items():
        path = OUT / f"{name}.nbt"
        path.write_bytes(build())
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
