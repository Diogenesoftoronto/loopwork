"""Unit tests for the IBSP v46 3D solid-brush raycaster and entity parser (`quake3_live.py`)."""

from __future__ import annotations

import struct

from loopwork.arena.quake3_live import Q3BSPGeometry


def _make_minimal_ibsp_v46() -> bytes:
    """Build a valid in-memory IBSP v46 file with a floor deck, a central pillar, and entities."""
    entities = (
        '{\n"classname" "worldspawn"\n}\n'
        '{\n"classname" "info_player_deathmatch"\n"origin" "0 -200 24"\n}\n'
        '{\n"classname" "weapon_rocketlauncher"\n"origin" "0 200 24"\n}\n'
        '{\n"classname" "target_position"\n"targetname" "t1"\n"origin" "0 0 320"\n}\n'
        '{\n"classname" "trigger_push"\n"model" "*1"\n"target" "t1"\n}\n'
    ).encode("latin1")

    # Texture 0: solid stone (`contentFlags = 1` == CONTENTS_SOLID)
    textures = struct.pack("<64sii", b"textures/base_floor/metal", 0, 1)

    # 12 planes: 6 for floor slab [-500..500, -500..500, -32..0], 6 for pillar [-40..40, -40..40, 0..160]
    plane_defs = [
        # Floor slab
        (1.0, 0.0, 0.0, 500.0),
        (-1.0, 0.0, 0.0, 500.0),
        (0.0, 1.0, 0.0, 500.0),
        (0.0, -1.0, 0.0, 500.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, -1.0, 32.0),
        # Central pillar blocking LOS through (0, 0, 24)
        (1.0, 0.0, 0.0, 40.0),
        (-1.0, 0.0, 0.0, 40.0),
        (0.0, 1.0, 0.0, 40.0),
        (0.0, -1.0, 0.0, 40.0),
        (0.0, 0.0, 1.0, 160.0),
        (0.0, 0.0, -1.0, 0.0),
    ]
    planes = b"".join(struct.pack("<ffff", *p) for p in plane_defs)

    # Model 0 (worldspawn: 2 brushes) + Model 1 (*1 jump pad at (220, 0, 16))
    models = struct.pack("<6f4i", -500, -500, -32, 500, 500, 160, 0, 0, 0, 2) + struct.pack(
        "<6f4i", 190, -30, 0, 250, 30, 32, 0, 0, 0, 0
    )

    brushes = struct.pack("<iii", 0, 6, 0) + struct.pack("<iii", 6, 6, 0)
    sides = b"".join(struct.pack("<ii", i, 0) for i in range(12))

    lump_map: dict[int, bytes] = {
        0: entities,
        1: textures,
        2: planes,
        7: models,
        8: brushes,
        9: sides,
    }

    header_size = 8 + 17 * 8
    cur_off = header_size
    lump_entries: list[tuple[int, int]] = []
    body_chunks: list[bytes] = []
    for idx in range(17):
        chunk = lump_map.get(idx, b"")
        lump_entries.append((cur_off, len(chunk)))
        body_chunks.append(chunk)
        cur_off += len(chunk)

    header = struct.pack("<4sI", b"IBSP", 46) + b"".join(struct.pack("<II", off, ln) for off, ln in lump_entries)
    return header + b"".join(body_chunks)


def test_q3_bsp_geometry_raycast_floor_and_entities() -> None:
    bsp = Q3BSPGeometry(_make_minimal_ibsp_v46())
    assert len(bsp.solid_brushes) == 2
    assert len(bsp.spawns) == 1
    assert any(it.classname == "weapon_rocketlauncher" for it in bsp.items)
    assert len(bsp.jump_pads) == 1
    assert bsp.jump_pads[0].center == (220.0, 0.0, 16.0)
    assert bsp.jump_pads[0].dest == (0.0, 0.0, 320.0)

    # On platform vs over void edge
    assert bsp.has_floor(0.0, -200.0, 24.0) is True
    assert bsp.has_floor(700.0, 0.0, 24.0) is False

    # Line-of-sight occluded through central pillar vs clear side corridor
    assert bsp.has_los((0.0, -200.0, 24.0), (0.0, 200.0, 24.0)) is False
    assert bsp.has_los((200.0, -200.0, 24.0), (200.0, 200.0, 24.0)) is True
