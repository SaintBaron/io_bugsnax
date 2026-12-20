"""Blender -> cache export for all three Bugsnax cache formats.

* export_cache               -- .objcache / .daecache static mesh.
* export_xcache_from_blender -- .xcache skinned character
                                (mesh + skeleton + skin weights + animation).
"""

import os
import re
import struct
import bmesh
import bpy
from typing import List, Tuple, Optional
from mathutils import Matrix, Vector
from . import parser as cache_parser


def _color_to_bytes(c):
    def _clamp(x):
        return max(0, min(255, int(round(x * 255.0))))

    return bytes((_clamp(c[0]), _clamp(c[1]), _clamp(c[2]), _clamp(c[3])))


def _gather_textures_from_material(mat):
    """Pick up to three image-texture paths from a material's Principled
    BSDF (Base Color, Normal, Specular IOR Level). Asset-relative
    "Content/..." paths are preserved verbatim; everything else falls
    back to the image's basename."""
    out = []
    if mat is None or not mat.use_nodes:
        return out

    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return out

    def _path_from_input(input_names):
        for name in input_names:
            sock = bsdf.inputs.get(name)
            if sock is None or not sock.is_linked:
                continue
            node = sock.links[0].from_node
            # Hop through a Normal Map node when present.
            if node.type == "NORMAL_MAP" and node.inputs["Color"].is_linked:
                node = node.inputs["Color"].links[0].from_node
            if node.type == "TEX_IMAGE" and node.image is not None:
                img = node.image
                fp = (img.filepath or img.filepath_raw or "").replace("\\", "/")
                if "Content/" in fp:
                    return fp[fp.index("Content/") :]
                return os.path.basename(fp) if fp else img.name
        return None

    diffuse = _path_from_input(("Base Color", "BaseColor"))
    normal = _path_from_input(("Normal",))
    spec = _path_from_input(("Specular IOR Level", "Specular"))

    # Stop at the first gap so we don't write e.g. a normal-map path
    # in slot 0 when there's no diffuse.
    for p in (diffuse, normal, spec):
        if p:
            out.append(p)
        else:
            break
    return out


def _triangulate_mesh_copy(obj, depsgraph):
    """Return a triangulated TEMP mesh built from the depsgraph-evaluated
    state of `obj`. The evaluated to_mesh() is freed here; the returned
    datablock is owned by the caller, who must bpy.data.meshes.remove()
    it when done (previously both the evaluated mesh and the copy leaked
    one orphan datablock per export)."""
    obj_eval = obj.evaluated_get(depsgraph)
    me_src = obj_eval.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me_src)
    obj_eval.to_mesh_clear()
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new("_cache_export_tmp")
    bm.to_mesh(me)
    bm.free()
    me.calc_loop_triangles()
    return me


def _build_cache_mesh_from_object(
    obj, depsgraph, global_scale: float, force_type: str
) -> cache_parser.CacheMesh:
    """Build a CacheMesh from the depsgraph-evaluated state of `obj`."""
    me = _triangulate_mesh_copy(obj, depsgraph)
    try:
        return _build_cache_mesh_from_temp(me, obj, global_scale, force_type)
    finally:
        bpy.data.meshes.remove(me)


def _build_cache_mesh_from_temp(me, obj, global_scale, force_type):
    out = cache_parser.CacheMesh()
    out.cache_type = force_type or "obj"
    out.tint_rgba = b"\xff\xff\xff\xff"

    mat = obj.material_slots[0].material if obj.material_slots else None
    out.textures = _gather_textures_from_material(mat)

    n_verts = len(me.vertices)
    inv_scale = 1.0 / global_scale if global_scale != 0.0 else 1.0

    # Cache files are Y-up; Blender is Z-up. Inverse of the importer's
    # +90° X rotation: (x, y, z) → (x, z, -y).
    out.positions = [
        (v.co.x * inv_scale, v.co.z * inv_scale, -v.co.y * inv_scale)
        for v in me.vertices
    ]

    # AABB in cache-space (post-rotation), matching what the engine sees.
    if out.positions:
        xs = [p[0] for p in out.positions]
        ys = [p[1] for p in out.positions]
        zs = [p[2] for p in out.positions]
        out.aabb_min = (min(xs), min(ys), min(zs))
        out.aabb_max = (max(xs), max(ys), max(zs))

    # Daecache extent: half the AABB diagonal (a usable culling sphere).
    if out.cache_type == "dae" and out.positions:
        dx = out.aabb_max[0] - out.aabb_min[0]
        dy = out.aabb_max[1] - out.aabb_min[1]
        dz = out.aabb_max[2] - out.aabb_min[2]
        out.dae_extent = (dx * dx + dy * dy + dz * dz) ** 0.5 * 0.5

    # Cache format wants one normal/UV/colour per vertex, but Blender
    # stores them per-loop. Take the first loop encountered per vertex,
    # matching what Bugsnax's own exporter does (verified against the
    # sample files).
    vert_normal = [(0.0, 1.0, 0.0)] * n_verts
    seen_n = [False] * n_verts
    try:
        me.calc_normals_split()
    except Exception:
        pass
    for poly in me.polygons:
        for loop_idx in poly.loop_indices:
            vi = me.loops[loop_idx].vertex_index
            if not seen_n[vi]:
                n = me.loops[loop_idx].normal
                # Same rotation as positions.
                vert_normal[vi] = (n.x, n.z, -n.y)
                seen_n[vi] = True
    out.normals = vert_normal

    # Primary UV (V-flipped to cache convention).
    uv_layer = me.uv_layers.active
    uv_arr = [(0.0, 0.0)] * n_verts
    if uv_layer is not None:
        seen = [False] * n_verts
        for poly in me.polygons:
            for loop_idx in poly.loop_indices:
                vi = me.loops[loop_idx].vertex_index
                if not seen[vi]:
                    uv = uv_layer.data[loop_idx].uv
                    uv_arr[vi] = (uv[0], 1.0 - uv[1])
                    seen[vi] = True
    out.uvs = uv_arr

    # Vertex colours.
    color_arr = [b"\xff\xff\xff\xff"] * n_verts
    if me.color_attributes:
        attr = me.color_attributes.active_color or me.color_attributes[0]
        try:
            if attr.domain == "CORNER":
                seen = [False] * n_verts
                for poly in me.polygons:
                    for loop_idx in poly.loop_indices:
                        vi = me.loops[loop_idx].vertex_index
                        if not seen[vi]:
                            color_arr[vi] = _color_to_bytes(attr.data[loop_idx].color)
                            seen[vi] = True
            else:
                for vi in range(n_verts):
                    color_arr[vi] = _color_to_bytes(attr.data[vi].color)
        except Exception:
            pass
    out.colors = color_arr

    # Daecache extras from optional UV2 / UV3 layers.
    if out.cache_type == "dae":
        out.tangents = [(0.0, 0.0, 0.0)] * n_verts

        def _gather_uv(layer):
            arr = [(0.0, 0.0)] * n_verts
            if layer is None:
                return arr
            seen = [False] * n_verts
            for poly in me.polygons:
                for loop_idx in poly.loop_indices:
                    vi = me.loops[loop_idx].vertex_index
                    if not seen[vi]:
                        uv = layer.data[loop_idx].uv
                        arr[vi] = (uv[0], uv[1])
                        seen[vi] = True
            return arr

        out.uv2 = _gather_uv(me.uv_layers.get("UV2"))
        out.uv3 = _gather_uv(me.uv_layers.get("UV3"))

    out.faces = [tuple(p.vertices) for p in me.polygons if len(p.vertices) == 3]
    return out


def _conform_notes(obj, cache_type: str) -> list:
    """Return informational notes about source data that the cache
    format can't carry. Stripping happens implicitly: armatures /
    shape keys bake via the depsgraph; vertex groups / animations
    just aren't read by the writer."""
    notes = []
    fmt = "objcache" if cache_type == "obj" else "daecache"
    if any(m.type == "ARMATURE" for m in obj.modifiers):
        notes.append(f"Armature modifier baked into the {fmt} (no skeleton stored).")
    if obj.vertex_groups and any(v.groups for v in obj.data.vertices):
        notes.append(f"Vertex groups dropped from the {fmt} (no skin-weight slot).")
    if obj.data.shape_keys and len(obj.data.shape_keys.key_blocks) > 1:
        notes.append(f"Shape keys baked into base mesh for the {fmt}.")
    if obj.animation_data and obj.animation_data.action:
        notes.append(f"Animation action dropped from the {fmt} (single-frame format).")
    return notes


def export_cache(
    context,
    filepath: str,
    use_selection: bool = False,
    global_scale: float = 1.0,
    force_type: str = "",
    **_,
):
    """Export one mesh as .objcache or .daecache."""
    if use_selection:
        candidates = [o for o in context.selected_objects if o.type == "MESH"]
    else:
        candidates = [o for o in context.scene.objects if o.type == "MESH"]

    if not candidates:
        return {"CANCELLED"}, ["No mesh object found to export."]

    # Prefer the active object; the cache format is single-mesh.
    obj = context.view_layer.objects.active
    if obj is None or obj.type != "MESH" or obj not in candidates:
        obj = candidates[0]
    messages = []
    if len(candidates) > 1:
        messages.append(
            f"{len(candidates)} mesh objects found; only '{obj.name}' written."
        )

    if not force_type:
        ext = os.path.splitext(filepath)[1].lower()
        force_type = "dae" if ext == ".daecache" else "obj"
    if force_type not in ("obj", "dae"):
        force_type = "obj"

    messages.extend(_conform_notes(obj, force_type))

    depsgraph = context.evaluated_depsgraph_get()
    cache_mesh = _build_cache_mesh_from_object(obj, depsgraph, global_scale, force_type)
    cache_parser.write_cache_file(cache_mesh, filepath)
    return {"FINISHED"}, messages


# ============================================================================
# .xcache  (SEMS skinned-character cache)
# Consolidated from the former xcache_exporter.py. This is the frozen,
# reverse-engineered SEMS logic (validated against a large Bugsnax dev
# corpus); only its module header was merged — the logic is unchanged.
# ============================================================================

# --- shared transform/material helpers (copied so this module is standalone) ---


def _axis_matrix(axis_forward, axis_up):
    """Blender -> DirectX axis conversion.

    NOTE: importer._axis_matrix has the SAME NAME but computes the
    INVERSE mapping (B @ inv(F) there vs F @ inv(B) here). That is
    intentional — export undoes import — but don't copy one over the
    other when refactoring.
    """
    import numpy as np

    _AXES = {
        "X": (1, 0, 0),
        "-X": (-1, 0, 0),
        "Y": (0, 1, 0),
        "-Y": (0, -1, 0),
        "Z": (0, 0, 1),
        "-Z": (0, 0, -1),
    }
    fwd = np.array(_AXES[axis_forward], float)
    upv = np.array(_AXES[axis_up], float)
    rgt = np.cross(fwd, upv)

    F = np.column_stack([rgt, upv, fwd])
    B = np.column_stack([(1, 0, 0), (0, 0, 1), (0, 1, 0)])
    M3 = F @ np.linalg.inv(B)
    return Matrix(
        [[float(M3[r, c]) for c in range(3)] + [0] for r in range(3)] + [[0, 0, 0, 1]]
    )


def _effective_materials(obj):
    """Return the list of materials assigned to a mesh object, falling
    back to the mesh's data-block materials when the object has no
    material slots. This handles the case where materials live on the
    mesh datablock (the default for our importer) but obj.material_slots
    appears empty — which can happen when the object's slot link mode
    diverges, or in older Blender versions where the slot list is lazy."""
    slot_mats = [s.material for s in obj.material_slots if s.material]
    if slot_mats:
        return slot_mats
    # Fall back to the mesh data block.
    me = getattr(obj, "data", None)
    if me is not None:
        return [m for m in getattr(me, "materials", []) if m]
    return []


def _bl_bone_to_dx_world(bl_mat, bl_to_dx_3, inv_scale):

    conv_4 = Matrix.Identity(4)
    for r in range(3):
        for c in range(3):
            conv_4[r][c] = bl_to_dx_3[r][c]
    dx_mat = conv_4 @ bl_mat

    dx_mat[0][3] *= inv_scale
    dx_mat[1][3] *= inv_scale
    dx_mat[2][3] *= inv_scale
    return dx_mat


# =============================================================================
# Bugsnax .xcache (SEMS) binary writer + Blender bridge
# =============================================================================

XCACHE_MAGIC = b"SEMS"
XCACHE_FPS = 25.0  # constant across all observed files
XCACHE_VERSION = 1
XCACHE_FLAGS = 0x10101


def _write_header(out: bytearray, anim_frame_count: float, bone_count: int) -> None:
    """Write the 32-byte file header at offset 0."""
    out += XCACHE_MAGIC
    out += struct.pack("<II", 0, 0)  # bytes 0x04..0x0C: zero
    out += struct.pack("<f", float(anim_frame_count))  # bytes 0x0C: anim frame count
    out += struct.pack("<f", XCACHE_FPS)  # bytes 0x10: 25.0
    out += struct.pack("<I", XCACHE_VERSION)  # bytes 0x14: version
    out += struct.pack("<I", XCACHE_FLAGS)  # bytes 0x18: flags
    out += struct.pack("<I", bone_count)  # bytes 0x1C: bone count


# ---------- Per-bone data block writer ----------


def _write_4x4_dx(out: bytearray, m16: List[float]) -> None:
    """Write 16 floats (a 4x4 matrix in row-major DirectX order)."""
    out += struct.pack("<16f", *m16)


def _write_3x4_plus_translation(out: bytearray, m16: List[float]) -> None:
    """Write the 64-byte bone bind-pose layout: 3x4 rotation + translation."""
    out += struct.pack("<16f", *m16)


def _invert_dx_matrix(m16):
    """Invert a 4x4 matrix stored as 16 floats in DirectX row-major form,
    returning the inverse in the same row-major form. Used to compute the
    SkinWeights matrixOffset (= inverse of the bone's world bind pose).

    Falls back to identity if the matrix is singular (very rare; usually
    means a bone with zero scale baked into its bind, like the Lid* bones
    on Apple/Celery — in which case identity is a sensible default).
    """
    # Treat the row-major DX form as a column-vec matrix by transposing,
    # invert in column-vec form, then transpose back to row-major.
    try:
        # Build col-vec matrix: m_col[r][c] = m16[c*4 + r]
        m_col = Matrix(
            [
                [m16[0], m16[4], m16[8], m16[12]],
                [m16[1], m16[5], m16[9], m16[13]],
                [m16[2], m16[6], m16[10], m16[14]],
                [m16[3], m16[7], m16[11], m16[15]],
            ]
        )
        inv_col = m_col.inverted()
        # Transpose back to row-major DX form
        return [float(inv_col[c][r]) for r in range(4) for c in range(4)]
    except Exception:
        # Identity fallback if matrix is singular
        return [
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ]


def _write_decoration_block(
    out: bytearray,
    skin_offset: Optional[List[float]] = None,
    bind_translation: Optional[Tuple[float, float, float]] = None,
) -> None:
    """Write the 104-byte block that follows the 3 matrix copies in each
    bone's data section.

    Layout (verified against original game xcache files):
        +0..+39   (40 bytes): 9 floats of 0.0 + 1 float of 1.0
        +40..+103 (64 bytes): the bone's SkinWeights matrixOffset
                              (= inverse of the bone's world-space bind pose,
                               in DirectX row-major form)

    For bones where we have the proper skin_offset matrix, write that
    directly. For backwards compatibility (e.g. mesh frames that aren't
    real bones), accept a bind_translation and synthesize an offset that
    matches the historical hardcoded pattern (identity rotation + inverse
    of the bind translation), which is what the old version of this
    function produced.
    """
    # 40-byte prefix: 9 zero floats + 1.0
    out += b"\x00" * 36
    out += struct.pack("<f", 1.0)

    # 64-byte skin offset matrix
    if skin_offset is not None and len(skin_offset) == 16:
        out += struct.pack("<16f", *skin_offset)
    else:
        # Fallback: identity rotation + inverse bind translation. This
        # matches what the original 100-byte hardcoded decoration block
        # produced for ROOT bones (and is correct for any bone whose bind
        # has no rotation).
        if bind_translation is None:
            bx = by = bz = 0.0
        else:
            bx, by, bz = bind_translation
        out += struct.pack(
            "<16f",
            1.0,
            0.0,
            -0.0,
            0.0,
            -0.0,
            1.0,
            -0.0,
            0.0,
            -0.0,
            -0.0,
            1.0,
            0.0,
            -float(bx),
            -float(by),
            -float(bz),
            1.0,
        )




def _fill_ticks(keys: dict, max_tick: int) -> dict:
    """Return {tick: value} for every tick in 1..max_tick, filling gaps
    with the nearest keyed tick. Single sorted sweep: O(n + m) instead of
    the previous per-missing-tick min() scan, which was O(n * m) and
    degraded quadratically on sparse key sets."""
    ticks = sorted(keys.keys())
    filled = {}
    j = 0
    for t in range(1, max_tick + 1):
        if t in keys:
            filled[t] = keys[t]
            continue
        # Advance j while the next keyed tick is closer to t.
        while j + 1 < len(ticks) and abs(ticks[j + 1] - t) < abs(ticks[j] - t):
            j += 1
        filled[t] = keys[ticks[j]]
    return filled


def _write_position_stride16(out: bytearray, pos_keys: dict, max_tick: int) -> int:
    """Write the position stride-16 block (lag-1 encoded)."""
    if not pos_keys or max_tick < 1:
        return 0

    n_written = 0

    # Per-tick (X, Y, Z) tuples; gaps filled from the nearest keyed tick.
    pos_at = _fill_ticks(pos_keys, max_tick)

    # Step 2: emit records.  For tick=N, write (Y[N-1], Z[N-1], N, X[N]).
    for tick in range(1, max_tick + 1):
        if tick == 1:
            # Seed values — observed pattern
            f0 = 1.0
            f1 = 0.0
        else:
            # Y and Z of PREVIOUS tick
            _, prev_y, prev_z = pos_at[tick - 1]
            f0 = prev_y
            f1 = prev_z
        # Current tick's X is at f3
        cur_x = pos_at[tick][0]
        out += struct.pack("<4f", f0, f1, float(tick), cur_x)
        n_written += 16

    return n_written


def _write_scale_stride16(
    out: bytearray,
    scale_keys: dict,
    max_tick: int,
    last_pos_tick: int,
    last_pos_y: float,
    last_pos_z: float,
) -> Tuple[int, bytes]:
    """Write the scale stride-16 block (lag-1 encoded, separate from position)."""
    # First write the transition entry between pos and scale blocks
    transition = (
        struct.pack("<2f", last_pos_y, last_pos_z)
        + struct.pack("<I", last_pos_tick)
        + struct.pack("<f", 1.0)
    )
    out += transition

    if not scale_keys or max_tick < 1:
        # Just the transition + closing transition; no real scale entries
        return 16, transition

    n_written = 16

    # Per-tick scale; gaps filled from the nearest keyed tick.
    scale_at = _fill_ticks(scale_keys, max_tick)

    # Lag-1 encoding: scale entry tick=N stores scale FOR tick=N-1.
    for entry_tick in range(2, max_tick + 1):
        sx, sy, sz = scale_at[entry_tick - 1]
        out += struct.pack("<4f", sx, sy, sz, float(entry_tick))
        n_written += 16

    return n_written, transition


def _write_rotation_stride20(out: bytearray, rot_keys: dict, max_tick: int) -> int:
    """Write the rotation stride-20 block."""
    if not rot_keys or max_tick < 1:
        return 0

    n_written = 0

    rot_at = _fill_ticks(rot_keys, max_tick)

    for tick in range(1, max_tick + 1):
        qx, qy, qz, qw = rot_at[tick]
        # Writer negates all four; the parser negates all four again on read (cancels)
        out += struct.pack("<5f", float(tick), -qx, -qy, -qz, -qw)
        n_written += 20

    return n_written


def _write_skin_weights(out: bytearray, skin: List[Tuple]) -> int:
    """Write skin weights for one bone.

    Entries can be 2-tuples (vi, weight) for single-mesh exports, or
    3-tuples (vi, weight, chunk_idx) for multi-mesh exports. Vi is
    CHUNK-LOCAL — indexes into the sub-mesh's vert array, not a
    combined one.

    Chunk encoding (the "lookback" rule, matches _read_skin_weights):
    --------------------------------------------------------------
    The trailer u16 at byte offset 8 of each 10-byte entry stores
    the chunk index of the NEXT entry, NOT the current one. The
    current entry's chunk is given by the PREVIOUS entry's trailer
    (or the bone's `pad` u16 header for entry [0]). This was
    verified against Journal.xcache where the trailer values
    transition at chunk boundaries.

    So when writing:
      * Header `pad` = first entry's chunk (entry [0] is in chunk
        `pad`).
      * Entry [N]'s trailer = entry [N+1]'s chunk.
      * The LAST entry's trailer has no successor — we write its
        own chunk index, which gives stable round-trip behaviour
        when re-imported.
    """
    n = len(skin)
    out += struct.pack("<I", n)

    # LAYOUT NOTE (writer/reader asymmetry): entries are written as
    # <HHfH (vi u16, pad u16 = 0, weight f32, trailer u16) but the
    # parser reads vi as a u32 at +0. That only round-trips because
    # the pad u16 is always written as 0 — if pad ever becomes
    # non-zero, re-import of our own exports breaks. Keep pad = 0.
    #
    # Extract per-entry (vi, weight, chunk) — defaulting chunk to 0
    # for 2-tuple legacy entries.
    parsed = []
    for entry in skin:
        if len(entry) == 3:
            parsed.append((int(entry[0]), float(entry[1]), int(entry[2]) & 0xFFFF))
        else:
            parsed.append((int(entry[0]), float(entry[1]), 0))

    # Pad field = primary chunk = chunk of the FIRST entry (per the
    # lookback rule: entry [0]'s chunk is read from `pad`).
    primary_chunk = parsed[0][2] if parsed else 0
    out += struct.pack("<H", primary_chunk)
    n_written = 6

    for i, (vi, weight, chunk) in enumerate(parsed):
        # The trailer of entry i is the chunk of entry i+1 (or this
        # entry's own chunk if this is the last entry).
        if i + 1 < len(parsed):
            next_chunk = parsed[i + 1][2]
        else:
            next_chunk = chunk
        # 10 bytes per entry: u16 vi, u16 pad, f32 weight, u16 trailer
        if vi > 0xFFFF:
            raise ValueError(
                f"skin weight vertex index {vi} exceeds the u16 limit "
                f"(65535) of the .xcache skin entry format"
            )
        out += struct.pack("<HHfH", vi, 0, weight, next_chunk & 0xFFFF)
        n_written += 10
    return n_written


def _write_bone_block_alignment_trailer(
    out: bytearray, data_start_alignment: int
) -> int:
    """Write the small alignment trailer at the end of each bone's data block."""
    # Compute current position relative to file start; the alignment we want is
    current_len = len(out)
    # We want (current_len + trailer_size) mod 4 == data_start_alignment mod 4
    # Solve for trailer_size in {0, 1, 2, 3}.
    target = data_start_alignment % 4
    trailer_size = (target - current_len) % 4
    # Empirically the format always writes exactly 2 trailer bytes for animated
    out += b"\x00" * trailer_size
    return trailer_size


def _write_no_anim_placeholder(out: bytearray) -> int:
    """Write the 16-byte 'anim placeholder' (identity quaternion) that
    appears in non-animated bones. Returns 16."""
    out += struct.pack("<4f", 1.0, 0.0, 0.0, 0.0)
    return 16


# ---------- Mesh-block writers ----------

# Common material header (48B prologue + 24B bbox + 76B epilogue + 4B color tail = 152 bytes)
_MESH_COMMON_HEADER_PROLOGUE = bytes.fromhex(
    # +0..+27: 1.0 + 27 zeros
    "0000803f"
    + "00" * 28
    +
    # +32..+35: u32 = 1
    "01000000"
    +
    # +36..+39: u32 = 2
    "02000000"
    +
    # +40..+47: 8 zeros
    "00" * 8
)
assert len(_MESH_COMMON_HEADER_PROLOGUE) == 48

# Bytes after the bbox (+68..+143 = 76 bytes)
_MESH_COMMON_HEADER_EPILOGUE = bytes.fromhex(
    # +68..+71: f32 = 1.0
    "0000803f"
    +
    # +72..+75: zeros
    "00000000"
    +
    # +76..+91: 16 zeros
    "00" * 16
    +
    # +92..+95: f32 = 1.0
    "0000803f"
    +
    # +96..+111: 16 zeros
    "00" * 16
    +
    # +112..+115: f32 = 1.0
    "0000803f"
    +
    # +116..+127: 12 zeros
    "00" * 12
    +
    # +128..+131: f32 = 1.0
    "0000803f"
    +
    # +132..+143: 12-byte color sentinel (white, white, RGBA(0,0,0,255))
    "ffffffff"
    "ffffffff"
    "000000ff"
)
assert len(_MESH_COMMON_HEADER_EPILOGUE) == 76

# Color trailer: 0x808080FF (gray RGBA) — last 4 bytes of common header.
_MESH_COMMON_HEADER_COLOR_TAIL = bytes.fromhex("808080ff")

# Post-color header for textured meshes: 16 bytes before the first texture entry.
# (specular power 128.0 + 8 zeros + flag float 1.0)
_MESH_TEX_PROLOGUE = bytes.fromhex(
    "00000043"  # f32 = 128.0
    + "00" * 8
    + "0000803f"  # f32 = 1.0
)
assert len(_MESH_TEX_PROLOGUE) == 16

# Constant 60-byte tail for textured meshes.  Includes the trailing separator
_MESH_TEX_TAIL = bytes.fromhex(
    # +0..+13: 14 zero bytes (incl. last-texture inter-separator absorbed into tail)
    "00" * 14
    +
    # +14: 0x00
    "00"
    +
    # +15..+18: 01 01 01 01
    "01010101"
    +
    # +19..+22: 00 00 00 01
    "00000001"
    +
    # +23..+26: 01 0f 01 00
    "010f0100"
    +
    # +27..+30: 4 zeros
    "00000000"
    +
    # +31..+34: 0xFFFFFFFF sentinel
    "ffffffff"
    +
    # +35: 0x01 marker
    "01"
    +
    # +36..+39: f32 = 1.0
    "0000803f"
    +
    # +40..+43: f32 = 1.0
    "0000803f"
    +
    # +44..+59: 16 zeros
    "00" * 16
)
assert len(_MESH_TEX_TAIL) == 60


def _compute_bbox(verts):
    """Return ((min_x, min_y, min_z), (max_x, max_y, max_z)) for a list of 3-tuples."""
    if not verts:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    zs = [v[2] for v in verts]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def _write_mesh_common_header(out: bytearray, bbox_min, bbox_max) -> None:
    """Write the 152-byte common material header that appears immediately
    after the mesh FTM: a fixed prologue, the bbox (6 floats), a fixed
    epilogue, and the color tail."""
    out += _MESH_COMMON_HEADER_PROLOGUE
    out += struct.pack("<6f", *bbox_min, *bbox_max)
    out += _MESH_COMMON_HEADER_EPILOGUE
    out += _MESH_COMMON_HEADER_COLOR_TAIL


def _write_mesh_texture_entry(
    out: bytearray, path: str, include_separator: bool
) -> int:
    """Write one texture entry (presence flag + name_len + name + null) and
    optionally a 1-byte alignment separator. Returns the number of bytes
    written."""
    name_bytes = path.encode("ascii")
    out += struct.pack("<B", 0x01)
    out += struct.pack("<I", len(name_bytes))
    out += name_bytes
    out += struct.pack("<B", 0x00)  # null terminator
    written = 1 + 4 + len(name_bytes) + 1
    if include_separator:
        out += struct.pack("<B", 0x00)  # alignment
        out += struct.pack("<I", 1)  # separator
        written += 5
    return written


def _write_mesh_block(out: bytearray, mesh: dict) -> None:
    """Write a complete mesh block (parent_idx + header + FTM + material/flags
    block + verts/normals/uvs/faces) in the .xcache binary format."""
    # Bone-style header
    name_bytes = mesh["name"].encode("ascii")
    out += struct.pack("<II", int(mesh.get("parent_idx", 0)), len(name_bytes))
    out += name_bytes
    out += struct.pack("<16f", *mesh["ftm"])

    # 296-byte standard bone-style pre-anim header: 3 matrix copies (192)
    # + 40-byte prefix + 64-byte skin offset matrix (104) = 296 bytes.
    ftm = mesh["ftm"]
    bind_translation = (ftm[12], ftm[13], ftm[14])
    out += struct.pack("<16f", *ftm)  # bind copy 1
    out += struct.pack("<16f", *ftm)  # bind copy 2
    out += struct.pack("<16f", *ftm)  # bind copy 3 (= FTM)
    # Mesh frames are not real bones; they have no SkinWeights matrixOffset.
    # Use the bind_translation fallback path (= identity rotation + inverse
    # translation), which is what the original game files store here.
    _write_decoration_block(out, bind_translation=bind_translation)

    # 152-byte common material header
    bbox_min, bbox_max = _compute_bbox(mesh.get("verts", []))
    _write_mesh_common_header(out, bbox_min, bbox_max)

    # Texture section
    tex_paths = mesh.get("tex_paths") or []
    if tex_paths:
        out += _MESH_TEX_PROLOGUE
        # Each texture entry, all followed by the separator (the separator
        for i, path in enumerate(tex_paths):
            include_sep = i < len(tex_paths) - 1
            _write_mesh_texture_entry(out, path, include_separator=include_sep)
        # Fixed 60-byte tail (begins with the post-last-texture separator)
        out += _MESH_TEX_TAIL
    else:
        # No textures: just 2 bytes of zero alignment to round out the block
        out += b"\x00\x00"

    # Vertex stream
    verts = mesh.get("verts", [])
    normals = mesh.get("normals", [])
    uvs = mesh.get("uvs", [])
    n_verts = len(verts)
    if n_verts > 0xFFFF + 1:
        # Face indices are u16, so any index >= 65536 is unreachable.
        raise ValueError(
            f"mesh '{mesh.get('name', '?')}' has {n_verts} vertices; the "
            f".xcache index buffer is u16 (max 65536 verts per sub-mesh). "
            f"Split the mesh into smaller sub-meshes."
        )
    out += struct.pack("<I", n_verts)

    nan_w = struct.unpack("<f", b"\xff\xff\xff\xff")[0]  # quiet NaN as in source files
    for vi in range(n_verts):
        vx, vy, vz = verts[vi]
        if vi < len(normals):
            nx, ny, nz = normals[vi]
        else:
            nx, ny, nz = 0.0, 1.0, 0.0
        if vi < len(uvs):
            u, v = uvs[vi]
        else:
            u, v = 0.0, 0.0
        # 16 floats per vertex
        out += struct.pack(
            "<16f",
            float(vx),
            float(vy),
            float(vz),  # [0..2] position
            float(nx),
            float(ny),
            float(nz),  # [3..5] normal
            nan_w,  # [6]    tangent W (NaN)
            float(u),
            float(v),  # [7..8] UV
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,  # [9..15] reserved
        )

    # Index buffer
    faces = mesh.get("faces", [])
    total_indices = sum(len(f) for f in faces)
    out += struct.pack("<II", 0, total_indices)
    for face in faces:
        for vi in face:
            if vi > 0xFFFF:
                raise ValueError(
                    f"mesh '{mesh.get('name', '?')}' face index {vi} "
                    f"exceeds the u16 index-buffer limit (65535)"
                )
            out += struct.pack("<H", int(vi))


# ---------- Bone-block top-level writer ----------


def _write_bone_block(
    out: bytearray, bone: dict, animated: bool, max_tick: int
) -> None:
    """Write a complete bone block including header (parent_idx, name_len, name),
    FTM (64 bytes), the 296-byte pre-anim decoration, and animation/skin data
    if present."""
    # Bone header: parent_idx, name_len, name
    name_bytes = bone["name"].encode("ascii")
    out += struct.pack("<II", int(bone["parent_idx"]), len(name_bytes))
    out += name_bytes

    # FrameTransformMatrix (parent-local, 64 bytes)
    _write_4x4_dx(out, bone["ftm"])

    # data_start position (for trailer alignment calculation)
    data_start_byte = len(out)
    data_start_align = data_start_byte % 4

    # Per-bone data block:
    bind = bone["bind_pose"]
    bind_translation = (bind[12], bind[13], bind[14])

    # 3 copies: bind, bind, FTM (the third one is parent-local, matches frame-1
    # walk pose for animated bones; for non-animated bones it's same as bind).
    _write_3x4_plus_translation(out, bind)
    _write_3x4_plus_translation(out, bind)
    _write_3x4_plus_translation(out, bone["ftm"])

    # 104-byte block: 40-byte prefix + 64-byte SkinWeights matrixOffset
    # (= inverse of the bone's world-space bind pose). This is read back
    # by the parser at ftm_offset + 296 and used as the SkinWeights offset
    # matrix for skinning. Without the proper offset matrix, vertices
    # weighted to non-root bones get the bone's full world transform
    # applied without subtracting their bind position, producing scattered
    # bones and wrong mesh deformation during animation.
    skin_offset = bone.get("skin_offset")
    if skin_offset is None:
        skin_offset = _invert_dx_matrix(bind)
    _write_decoration_block(
        out, skin_offset=skin_offset, bind_translation=bind_translation
    )

    # Animation channels (only if animated)
    if animated and max_tick >= 1:
        # Position block
        _write_position_stride16(out, bone.get("pos_keys", {}), max_tick)

        # Find last position record's f0,f1 for the transition entry between
        pos_keys = bone.get("pos_keys", {})
        if pos_keys and max_tick >= 2:
            ticks = sorted(pos_keys.keys())
            prev_t = max_tick - 1
            if prev_t in pos_keys:
                _, ly, lz = pos_keys[prev_t]
            else:
                nearest = min(ticks, key=lambda k: abs(k - prev_t))
                _, ly, lz = pos_keys[nearest]
        elif pos_keys:
            ticks = sorted(pos_keys.keys())
            _, ly, lz = pos_keys[ticks[0]]
        else:
            ly = 0.0
            lz = 0.0

        # Write scale block (preceded by the transition entry)
        _write_scale_stride16(
            out,
            bone.get("scale_keys", {}),
            max_tick,
            last_pos_tick=max_tick,
            last_pos_y=ly,
            last_pos_z=lz,
        )

        # Closing transition entry between scale block and rotation block.
        # Empirically observed as 16 bytes of zeros.
        out += struct.pack("<4f", 0.0, 0.0, 0.0, 0.0)

        # Rotation block
        _write_rotation_stride20(out, bone.get("rot_keys", {}), max_tick)
    else:
        # Non-animated bone: write the 16-byte placeholder block instead of
        # animation records.
        _write_no_anim_placeholder(out)

    # Skin weights section (always present, may be empty)
    _write_skin_weights(out, bone.get("skin", []))

    # Bone block alignment trailer (variable size: typically 2 bytes for animated
    # bones, more for non-animated to maintain mod-4 alignment per bone).
    _write_bone_block_alignment_trailer(out, data_start_align)


# ---------- Top-level export entry point ----------


def encode_xcache_bytes(
    bones: List[dict], anim_frame_count: int, meshes: Optional[List[dict]] = None
) -> bytes:
    """Build a complete .xcache file as bytes from a list of bone dicts and
    optional mesh dicts. Writes the SEMS header, all bone blocks (with
    animation/skin data), and any mesh blocks."""
    out = bytearray()

    n_meshes = len(meshes) if meshes else 0
    total_entries = len(bones) + n_meshes

    # Header — bone_count includes Geo "bones" (mesh entries)
    _write_header(out, anim_frame_count, total_entries)

    # Each bone
    animated = anim_frame_count > 0
    max_tick = int(anim_frame_count) if animated else 0
    for bone in bones:
        _write_bone_block(out, bone, animated=animated, max_tick=max_tick)

    # Each mesh (built from scratch, not spliced)
    if meshes:
        for mesh in meshes:
            _write_mesh_block(out, mesh)

    return bytes(out)


def export_xcache_to_file(
    filepath: str,
    bones: List[dict],
    anim_frame_count: int,
    meshes: Optional[List[dict]] = None,
) -> int:
    """Write an .xcache file to disk.  Returns the number of bytes written."""
    data = encode_xcache_bytes(bones, anim_frame_count, meshes=meshes)
    with open(filepath, "wb") as f:
        f.write(data)
    return len(data)


# Blender bridge


def _matrix_to_dx_floats(mat):
    """Convert a mathutils.Matrix (4x4) into a list of 16 floats in DirectX
    row-major order (Blender's column-major matrix, transposed)."""
    # Transpose: DX row-major = Blender column-major when read sequentially
    return [float(mat[r][c]) for c in range(4) for r in range(4)]


def _build_xcache_parent_idx(bones_in_order, idx, parent_name):
    """Compute the relative parent_idx field for a bone at index `idx`
    in the topologically sorted bone list. Returns the xcache sentinel
    encoding: 2 for the first bone, 28 for the second, otherwise 1 if
    the parent is the previous bone, 0 if it's the root."""
    if idx == 0:
        return 2
    if idx == 1:
        return 28
    # Find parent's index
    if parent_name is None:
        return 0  # parent is root
    if idx >= 1 and bones_in_order[idx - 1].name == parent_name:
        return 1  # parent is previous bone in the list
    if bones_in_order[0].name == parent_name:
        return 0  # parent is root
    # Fall back to root sentinel — engine may complain but at least file parses
    return 0


def _topo_sort_bones(armature_bones):
    """Order Blender armature bones in depth-first parent-before-child order
    suitable for .xcache emission. Multiple roots are flattened with the
    first treated as bone[0] and the rest as its semantic children."""
    # Find roots
    roots = [b for b in armature_bones if b.parent is None]
    if not roots:
        return list(armature_bones)
    # If there are multiple roots, we put the first as bone[0] and treat the
    # rest as bone[0]'s children semantically (parent_idx == 0).
    ordered = []
    visited = set()

    def visit(bone):
        if bone.name in visited:
            return
        visited.add(bone.name)
        ordered.append(bone)
        for child in bone.children:
            visit(child)

    for r in roots:
        visit(r)
    # Catch any orphans (shouldn't happen but be safe)
    for b in armature_bones:
        if b.name not in visited:
            ordered.append(b)
            visited.add(b.name)
    return ordered


def collect_bones_from_armature(
    arm_obj,
    bl_to_dx_3,
    inv_scale,
    scene=None,
    anim_frame_start=1,
    anim_frame_end=1,
    export_animation=False,
):
    """Extract bone dicts (suitable for encode_xcache_bytes) from a Blender
    armature. Each dict carries name, parent_idx, FTM (parent-local),
    bind_pose (world), skin_offset, and optional animation channels."""

    arm_data = arm_obj.data
    bones = list(arm_data.bones)
    ordered = _topo_sort_bones(bones)
    name_to_idx = {b.name: i for i, b in enumerate(ordered)}

    # Build bone dicts (without animation first)
    bone_dicts = []
    for idx, bone in enumerate(ordered):
        # World bind pose (matrix_local is already armature-space for
        # both root and child bones, so one conversion covers both).
        bind_world = _bl_bone_to_dx_world(bone.matrix_local, bl_to_dx_3, inv_scale)
        bind_floats = _matrix_to_dx_floats(bind_world)

        # FrameTransformMatrix (parent-local).  For non-animated cases this is
        if bone.parent is None:
            ftm_local = bind_world
        else:
            parent_world = _bl_bone_to_dx_world(
                bone.parent.matrix_local, bl_to_dx_3, inv_scale
            )
            ftm_local = parent_world.inverted() @ bind_world
        ftm_floats = _matrix_to_dx_floats(ftm_local)

        parent_name = bone.parent.name if bone.parent else None
        parent_idx = _build_xcache_parent_idx(ordered, idx, parent_name)

        bone_dicts.append(
            {
                "name": bone.name,
                "parent_idx": parent_idx,
                "ftm": ftm_floats,
                "bind_pose": bind_floats,
                "skin_offset": _invert_dx_matrix(bind_floats),
                "pos_keys": {},
                "scale_keys": {},
                "rot_keys": {},
                "skin": [],
            }
        )

    # Animation baking
    anim_frame_count = 0
    if export_animation and scene is not None:
        orig_frame = scene.frame_current
        n_frames = anim_frame_end - anim_frame_start + 1
        if n_frames < 1:
            n_frames = 0
        anim_frame_count = n_frames

        if n_frames >= 1:
            for tick, fr in enumerate(
                range(anim_frame_start, anim_frame_end + 1), start=1
            ):
                scene.frame_set(fr)
                for pb in arm_obj.pose.bones:
                    if pb.name not in name_to_idx:
                        continue
                    bone_idx = name_to_idx[pb.name]
                    world_bl = pb.matrix.copy()
                    if pb.parent:
                        parent_world = pb.parent.matrix.copy()
                        local_bl = parent_world.inverted() @ world_bl
                        dx_local = local_bl
                        rot = dx_local.to_3x3()
                        t = dx_local.to_translation()
                        s = dx_local.to_scale()
                        q = rot.to_quaternion()
                    else:
                        # ROOT: write the ABSOLUTE converted world TRS.
                        # (See the axis-conversion note above: the importer
                        # divides its local_rest_q out of this quat, so the
                        # absolute rotation — not the matrix_basis offset —
                        # is what round-trips for roots whose rest rotation
                        # isn't identity in file space.)
                        dx_world = _bl_bone_to_dx_world(world_bl, bl_to_dx_3, inv_scale)
                        t = dx_world.to_translation()
                        s = dx_world.to_scale()
                        q = dx_world.to_3x3().to_quaternion()
                    # Conjugate on write: verified by round-trip (import ->
                    # export -> import reproduces joint positions to 1e-6
                    # with the importer applying file quaternions as-is).
                    bone_dicts[bone_idx]["rot_keys"][tick] = (-q.x, -q.y, -q.z, q.w)
                    bone_dicts[bone_idx]["scale_keys"][tick] = (s.x, s.y, s.z)
                    bone_dicts[bone_idx]["pos_keys"][tick] = (t.x, t.y, t.z)
            scene.frame_set(orig_frame)

    return bone_dicts, anim_frame_count


def collect_skin_weights(mesh_dicts, arm_obj, bone_dicts):
    """Populate the 'skin' field of each bone dict from the mesh dicts'
    Blender vertex groups.

    For single-mesh exports: each bone gets a flat list of (vi, weight)
    pairs, with vi indexing directly into the mesh's vert array.

    For multi-mesh exports (multiple mesh_dicts representing sub-meshes
    of one source xcache): each bone gets a list of (vi, weight,
    chunk_idx) triples. Vi values are CHUNK-LOCAL, not offset into a
    combined array; the chunk_idx tells the reader which sub-mesh the
    vi indexes into. This matches the original Bugsnax xcache format,
    so multi-mesh files round-trip with their sub-mesh structure
    intact.
    """
    name_to_idx = {bd["name"]: i for i, bd in enumerate(bone_dicts)}
    is_multi_mesh = len(mesh_dicts) > 1

    for chunk_idx, mesh_dict in enumerate(mesh_dicts):
        mesh_obj = mesh_dict.get("_blender_obj")
        bl_to_export = mesh_dict.get("_bl_to_export")
        if mesh_obj is None or bl_to_export is None:
            # Mesh dict wasn't produced by our blender-side helper — skip
            continue

        # Check this mesh is bound to arm_obj (skip otherwise — verts won't
        # have meaningful weights against this armature).
        bound = False
        if mesh_obj.parent is arm_obj:
            bound = True
        for mod in mesh_obj.modifiers:
            if mod.type == "ARMATURE" and getattr(mod, "object", None) is arm_obj:
                bound = True
                break
        if not bound:
            continue

        me = mesh_obj.data
        # Map vertex_group index → bone name
        vg_to_bone = {}
        for vg in mesh_obj.vertex_groups:
            if vg.name in name_to_idx:
                vg_to_bone[vg.index] = vg.name

        # Iterate Blender source vertices. Vi values are CHUNK-LOCAL —
        # they index into THIS mesh's vert array, not a combined one.
        # When multi-mesh, we tag each entry with chunk_idx so the
        # writer can set the trailer u16 to identify which sub-mesh
        # the entry belongs to.
        for bl_vi, v in enumerate(me.vertices):
            if bl_vi >= len(bl_to_export):
                continue
            export_vis = bl_to_export[bl_vi]
            if not export_vis:
                continue
            for grp in v.groups:
                bone_name = vg_to_bone.get(grp.group)
                if bone_name is None:
                    continue
                w = float(grp.weight)
                if w <= 0.0:
                    continue
                bone_skin = bone_dicts[name_to_idx[bone_name]]["skin"]
                for export_vi in export_vis:
                    if is_multi_mesh:
                        bone_skin.append((export_vi, w, chunk_idx))
                    else:
                        bone_skin.append((export_vi, w))


def collect_meshes_from_blender(
    mesh_objs, arm_obj, bl_to_dx_3, inv_scale, depsgraph=None, use_modifiers=True
):
    """Walk Blender mesh objects and produce mesh dicts ready for
    encode_xcache_bytes (name, ftm, verts, normals, uvs, faces).

    When use_modifiers is False (or no depsgraph is supplied), mesh data
    uses the raw bind-pose vertices. When True, the depsgraph-evaluated
    mesh is used — the caller (export_xcache_from_blender) temporarily
    disables ARMATURE modifiers first so armature deformation doesn't
    bake into the export. Safety: if evaluation changes the vertex
    count (subsurf, mirror, ...), skin weights authored on the raw
    verts can no longer be mapped, so we fall back to raw data for
    that object and emit a warning.

    Returns (mesh_dicts, warnings)."""
    meshes = []
    warnings = []
    for obj in mesh_objs:
        me_src = obj.data
        obj_eval = None
        if use_modifiers and depsgraph is not None and obj.modifiers:
            try:
                obj_eval = obj.evaluated_get(depsgraph)
                me_eval = obj_eval.to_mesh()
            except Exception as e:
                warnings.append(
                    f"'{obj.name}': modifier evaluation failed ({e}); "
                    f"exporting raw mesh data."
                )
                obj_eval = None
            else:
                if len(me_eval.vertices) != len(obj.data.vertices):
                    warnings.append(
                        f"'{obj.name}': modifiers change the vertex count "
                        f"({len(obj.data.vertices)} -> {len(me_eval.vertices)}), "
                        f"which breaks skin-weight mapping; exporting raw "
                        f"mesh data instead. Apply the modifier in Blender "
                        f"first if you want it baked."
                    )
                    obj_eval.to_mesh_clear()
                    obj_eval = None
                else:
                    me_src = me_eval

        # Triangulate via bmesh into a temp mesh so we have triangles only.
        bm = bmesh.new()
        bm.from_mesh(me_src)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        me_work = bpy.data.meshes.new("_xcache_export_tmp")
        bm.to_mesh(me_work)
        bm.free()
        me_work.update()
        me_work.calc_loop_triangles()

        n_verts_blender = len(me_work.vertices)

        # Mesh-object -> armature-space (or world-space when there is no
        # armature) transform, baked into the exported vertices below.
        _arm_world_inv = (
            arm_obj.matrix_world.inverted()
            if arm_obj is not None
            else Matrix.Identity(4)
        )
        _rel = _arm_world_inv @ obj.matrix_world
        _ident = Matrix.Identity(4)
        _rel_is_ident = all(
            abs(_rel[_r][_c] - _ident[_r][_c]) < 1e-6
            for _r in range(4)
            for _c in range(4)
        )
        _rel_flip_winding = False
        if _rel_is_ident:
            _rel = None
            _rel_nrm = None
        else:
            try:
                _rel_nrm = _rel.to_3x3().inverted().transposed()
            except Exception:
                _rel_nrm = _rel.to_3x3()
            # A negative-determinant transform (mirrored object, e.g. a
            # left/right eye pair made with scale.x = -1) reflects the
            # geometry, which reverses the effective triangle winding.
            # The normals are carried through the inverse-transpose and
            # still point outward, so Blender — which shades from the
            # stored custom normals — looks correct on a round-trip and
            # hides this. Anything that culls by winding (the engine)
            # sees the mirrored prop inside-out. Reverse the winding so
            # the two agree.
            _det = (
                _rel[0][0] * (_rel[1][1] * _rel[2][2] - _rel[1][2] * _rel[2][1])
                - _rel[0][1] * (_rel[1][0] * _rel[2][2] - _rel[1][2] * _rel[2][0])
                + _rel[0][2] * (_rel[1][0] * _rel[2][1] - _rel[1][1] * _rel[2][0])
            )
            _rel_flip_winding = _det < 0.0
            if _rel_flip_winding:
                warnings.append(
                    f"'{obj.name}': mirrored (negative scale); triangle "
                    f"winding was reversed to keep it from rendering "
                    f"inside-out."
                )

        # ---- Per-loop split normals ----
        # The .xcache vertex record stores ONE normal per vertex, so any
        # hard edge has to be expressed by splitting the vertex. Reading
        # v.normal (the smoothed per-vertex normal) silently discards
        # every authored hard edge that a UV seam doesn't happen to
        # coincide with: measured on the Bacon eyes, the source has 3
        # distinct normals at each rim position (90 degrees apart) and
        # the export came back with 2.03 on average, which rounds off
        # the disc rim and makes the prop look like it is sinking into
        # the surface it sits on. So read the real corner normals and
        # split on them as well as on UV.
        _loop_normals = None
        try:
            me_work.calc_normals_split()  # <=4.0; no-op/removed in 4.1+
        except Exception:
            pass
        try:
            # Blender 4.1+ exposes corner normals as a collection.
            _cn = me_work.corner_normals
            _loop_normals = [tuple(c.vector) for c in _cn]
        except Exception:
            try:
                _loop_normals = [tuple(lp.normal) for lp in me_work.loops]
            except Exception:
                _loop_normals = None
        if _loop_normals is not None and len(_loop_normals) != len(me_work.loops):
            _loop_normals = None
        if _loop_normals is None:
            warnings.append(
                f"'{obj.name}': split normals unavailable; exported with "
                f"smoothed vertex normals (hard edges may be lost)."
            )

        # ---- Vertex unrolling at UV / normal seams ----
        uv_layer = me_work.uv_layers.active.data if me_work.uv_layers.active else None

        # Per-vert distinct (uv, normal) keys. Each entry:
        #   ((uv_tuple, normal_tuple), [loop_idx, ...])
        UV_ROUND = 6
        NRM_ROUND = 4
        per_vert_uv_groups = [[] for _ in range(n_verts_blender)]
        # loop -> (blender_vi, group_idx_within_that_vert)
        loop_uv_assignment = [None] * len(me_work.loops)

        def _nrm_key(loop_index):
            if _loop_normals is None:
                return None
            n = _loop_normals[loop_index]
            return (
                round(float(n[0]), NRM_ROUND),
                round(float(n[1]), NRM_ROUND),
                round(float(n[2]), NRM_ROUND),
            )

        if uv_layer is not None:
            for loop in me_work.loops:
                vi = loop.vertex_index
                raw_uv = uv_layer[loop.index].uv
                key = (
                    (
                        round(float(raw_uv[0]), UV_ROUND),
                        round(float(raw_uv[1]), UV_ROUND),
                    ),
                    _nrm_key(loop.index),
                )
                groups = per_vert_uv_groups[vi]
                # Find existing group with matching (uv, normal)
                gi = -1
                for k, (existing_key, _loops) in enumerate(groups):
                    if existing_key == key:
                        gi = k
                        break
                if gi < 0:
                    gi = len(groups)
                    groups.append((key, [loop.index]))
                else:
                    groups[gi][1].append(loop.index)
                loop_uv_assignment[loop.index] = (vi, gi)
        elif _loop_normals is not None:
            # No UVs, but still split on hard edges.
            for loop in me_work.loops:
                vi = loop.vertex_index
                key = ((0.0, 0.0), _nrm_key(loop.index))
                groups = per_vert_uv_groups[vi]
                gi = -1
                for k, (existing_key, _loops) in enumerate(groups):
                    if existing_key == key:
                        gi = k
                        break
                if gi < 0:
                    gi = len(groups)
                    groups.append((key, [loop.index]))
                else:
                    groups[gi][1].append(loop.index)
                loop_uv_assignment[loop.index] = (vi, gi)
        else:
            # No UVs: each vert gets one (synthetic) group with no loops
            for vi in range(n_verts_blender):
                per_vert_uv_groups[vi].append(((0.0, 0.0), []))
            for loop in me_work.loops:
                loop_uv_assignment[loop.index] = (loop.vertex_index, 0)

        # Ensure every Blender vert is represented even if no loop refers to
        # it (e.g. an isolated vert).  This keeps skin-weight indexing stable.
        for vi in range(n_verts_blender):
            if not per_vert_uv_groups[vi]:
                per_vert_uv_groups[vi].append((((0.0, 0.0), None), []))

        # Build the export vertex array and the bl_vi -> [export_vi, ...] map.
        verts = []
        normals = []
        uvs = []
        bl_to_export = [[] for _ in range(n_verts_blender)]
        # (bl_vi, group_idx) -> export_vi
        group_to_export = {}
        for bl_vi in range(n_verts_blender):
            v = me_work.vertices[bl_vi]
            co = v.co if _rel is None else (_rel @ v.co)
            dx_co = (bl_to_dx_3 @ Vector(co)) * inv_scale
            for gi, (group_key, _loops) in enumerate(per_vert_uv_groups[bl_vi]):
                uv_key, nrm_key = group_key
                # Per-group normal: the corner normal this split exists
                # for. Falls back to the smoothed vertex normal only when
                # split normals were unavailable or no loop uses this vert.
                src_n = nrm_key if nrm_key is not None else tuple(v.normal)
                n = src_n if _rel_nrm is None else (_rel_nrm @ Vector(src_n))
                dx_n = bl_to_dx_3 @ Vector(n)
                _L = dx_n.length
                if _L > 1e-9:
                    dx_n = dx_n / _L
                export_vi = len(verts)
                verts.append((dx_co.x, dx_co.y, dx_co.z))
                normals.append((dx_n.x, dx_n.y, dx_n.z))
                # Importer applies (u, 1.0 - v) when reading UV from the
                # XNode tree; invert that here so the round-trip matches.
                uvs.append((uv_key[0], 1.0 - uv_key[1]))
                bl_to_export[bl_vi].append(export_vi)
                group_to_export[(bl_vi, gi)] = export_vi

        # Faces: for each loop in the triangle, pick the export vert that
        # matches the loop's UV.
        faces = []
        for tri in me_work.loop_triangles:
            tri_verts = []
            for li in tri.loops:
                assignment = loop_uv_assignment[li]
                if assignment is None:
                    # Fall back to the first export vert for this Blender vi
                    bl_vi = me_work.loops[li].vertex_index
                    tri_verts.append(bl_to_export[bl_vi][0])
                else:
                    bl_vi, gi = assignment
                    tri_verts.append(group_to_export[(bl_vi, gi)])
            if _rel_flip_winding:
                tri_verts.reverse()
            faces.append(tuple(tri_verts))

        # FTM matrix: identity for mesh frames in observed files (the mesh
        # geometry is already in armature/world space when emitted).
        ftm = [
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ]

        # Texture paths: pull from material slots if any of them have a
        tex_paths = []
        seen_paths = set()

        def _normalize_tex_path(p: str) -> str:
            """Strip Blender's relative-path prefixes and backslash-encode.
            Examples:
              '//BefficaBody_D.dds' -> 'BefficaBody_D.dds'
              '.\\BefficaBody_D.dds' -> 'BefficaBody_D.dds'
              './foo/bar.dds' -> 'foo/bar.dds'
              'Content/Models/.../X.dds' -> 'Content/Models/.../X.dds'
            Engine-style 'Content/...' paths are kept as-is.
            """
            if not p:
                return p
            p = p.replace("\\", "/")
            while p.startswith("./") or p.startswith("//"):
                p = p[2:]
            return p

        for mat in _effective_materials(obj):
            if mat is None:
                continue
            stashed = mat.get("_x_texture_filename")
            if isinstance(stashed, str) and stashed:
                stashed = _normalize_tex_path(stashed)
                if stashed and stashed not in seen_paths:
                    tex_paths.append(stashed)
                    seen_paths.add(stashed)
                    continue
            try:
                tree = mat.node_tree
                if tree is not None:
                    picked = None
                    for node in tree.nodes:
                        if node.type != "TEX_IMAGE":
                            continue
                        # Per-node engine-format path takes priority
                        node_stash = node.get("_x_texture_filename")
                        if isinstance(node_stash, str) and node_stash:
                            picked = node_stash
                            break
                        if node.image is not None:
                            p = node.image.filepath_raw or node.image.filepath or ""
                            if p:
                                picked = p
                                break
                    if picked:
                        picked = _normalize_tex_path(picked)
                        if picked and picked not in seen_paths:
                            tex_paths.append(picked)
                            seen_paths.add(picked)
            except Exception:
                pass

        # Mesh name: prefer the importer-stashed _x_mesh_name; else derive
        # from object name (append 'Geo' so it matches the engine convention).
        mesh_name = obj.data.get("_x_mesh_name") or obj.get("_x_mesh_name") or obj.name
        if not mesh_name.endswith("Geo"):
            mesh_name = mesh_name + "Geo"

        meshes.append(
            {
                "name": mesh_name,
                "parent_idx": 0,
                "ftm": ftm,
                "verts": verts,
                "normals": normals,
                "uvs": uvs,
                "faces": faces,
                "tex_paths": tex_paths,
                # Internal helpers consumed by collect_skin_weights so it can
                "_bl_to_export": bl_to_export,
                "_blender_obj": obj,
            }
        )

        # Cleanup
        bpy.data.meshes.remove(me_work)
        if obj_eval is not None:
            obj_eval.to_mesh_clear()

    return meshes, warnings


def _export_xcache_raw(
    context,
    filepath,
    use_selection=False,
    use_mesh_modifiers=True,
    global_scale=1.0,
    axis_forward="-Z",
    axis_up="Y",
    export_armature=True,
    export_weights=True,
    export_animation=True,
    anim_frame_start=1,
    anim_frame_end=250,
    **_,
):
    """Top-level entry point for exporting the current Blender scene state to
    a .xcache binary file. Collects bones (with animation), meshes, and
    skin weights, then writes the SEMS-format binary container."""
    scene = context.scene
    depsgraph = context.evaluated_depsgraph_get()
    objects = context.selected_objects if use_selection else list(context.scene.objects)

    # Blender -> file conversion. Must be the EXACT inverse of the
    # importer's conv (importer._axis_matrix, which no longer applies
    # any 180-deg axis_fix — that spin was dropped on the import side
    # so models face +Y). The old `axis_base @ axis_fix` here made
    # export∘import equal a 180-deg Z rotation instead of identity:
    # invisible on xcache round-trips (a consistent twist of binds,
    # verts, and root anim keeps the file self-consistent) but wrong
    # for scenes authored outside xcache, and it flipped round-tripped
    # models' in-game facing. Verified: imp_conv @ this == identity.
    axis_base = _axis_matrix(axis_forward, axis_up)
    conv_mat_4 = axis_base
    bl_to_dx_3 = conv_mat_4.to_3x3()
    inv_scale = 1.0 / global_scale if global_scale != 0.0 else 1.0

    armature_objs = [o for o in objects if o.type == "ARMATURE"]
    mesh_objs = [o for o in objects if o.type == "MESH"]

    # Honor the "Export Armature" toggle (previously accepted but
    # silently ignored — the armature was always exported).
    if not export_armature:
        armature_objs = []

    # Sort mesh objects by _x_submesh_idx if available, so split-mesh
    # imports round-trip with sub-meshes in their original order. Objects
    # without the property (e.g. user-created meshes) sort to the end,
    # preserving their relative scene order.
    def _submesh_key(o):
        idx = o.get("_x_submesh_idx")
        if idx is None:
            return (1, 0, o.name)  # bucket 1: no stash, after stashed
        return (0, int(idx), o.name)

    mesh_objs.sort(key=_submesh_key)

    if not armature_objs and not mesh_objs:
        return {"CANCELLED"}, ["No armature or mesh found in scene; nothing to export."]

    warnings = []

    # Skeleton + animation
    if armature_objs:
        arm_obj = armature_objs[0]
        bone_dicts, anim_frame_count = collect_bones_from_armature(
            arm_obj,
            bl_to_dx_3,
            inv_scale,
            scene=scene,
            anim_frame_start=anim_frame_start,
            anim_frame_end=anim_frame_end,
            export_animation=export_animation,
        )

        # Drop any "mesh-bone" entries from the skeletal bone list — those
        bone_dicts = [
            bd for bd in bone_dicts if not cache_parser._is_mesh_bone_name(bd["name"])
        ]
    else:
        # No armature: write an empty bone list with a single sentinel root.
        arm_obj = None
        bone_dicts = []
        anim_frame_count = 0
        warnings.append(
            "No armature found — exported file has no skeleton.  Most "
            "Bugsnax assets expect a skeleton; the engine may reject this."
        )

    # Mesh entries built from current scene (NOT spliced from any source file).
    #
    # When applying modifiers, ARMATURE modifiers are temporarily hidden
    # so pose deformation doesn't bake into the exported bind-pose
    # geometry; everything is restored in the finally block even if
    # collection raises.
    mesh_dicts = []
    if mesh_objs:
        _arm_mod_states = []
        _mod_depsgraph = None
        _prev_pose_position = None
        if arm_obj is not None:
            try:
                _prev_pose_position = arm_obj.data.pose_position
                arm_obj.data.pose_position = "REST"
                context.view_layer.update()
            except Exception:
                _prev_pose_position = None
        if use_mesh_modifiers:
            for _mo in mesh_objs:
                for _mod in _mo.modifiers:
                    if _mod.type == "ARMATURE" and _mod.show_viewport:
                        _arm_mod_states.append(_mod)
                        _mod.show_viewport = False
            try:
                if _arm_mod_states:
                    context.view_layer.update()
                _mod_depsgraph = context.evaluated_depsgraph_get()
            except Exception:
                _mod_depsgraph = depsgraph
        try:
            mesh_dicts, mesh_warnings = collect_meshes_from_blender(
                mesh_objs,
                arm_obj,
                bl_to_dx_3,
                inv_scale,
                depsgraph=_mod_depsgraph if use_mesh_modifiers else None,
                use_modifiers=use_mesh_modifiers,
            )
            warnings.extend(mesh_warnings)
        except Exception as e:
            warnings.append(
                f"Mesh export failed: {e}.  Exported file has skeleton + "
                f"animation only (no geometry)."
            )
            mesh_dicts = []
        finally:
            for _mod in _arm_mod_states:
                _mod.show_viewport = True
            if _prev_pose_position is not None:
                try:
                    arm_obj.data.pose_position = _prev_pose_position
                except Exception:
                    pass
            if _arm_mod_states or _prev_pose_position is not None:
                try:
                    context.view_layer.update()
                except Exception:
                    pass

    # Skin weights need both bone_dicts and mesh_dicts to exist
    if armature_objs and export_weights and mesh_dicts:
        collect_skin_weights(mesh_dicts, arm_obj, bone_dicts)

    # Strip internal-only keys before encoding so the encoder doesn't trip
    # on Blender objects that have no place in the output stream.
    for md in mesh_dicts:
        md.pop("_bl_to_export", None)
        md.pop("_blender_obj", None)

    # Sanitize names for the SEMS binary: dots and other non-word chars
    # (Blender's '.001' auto-suffixes) never appear in engine files and
    # break the parser's mesh-name discovery on re-import.
    def _sanitize_name(n: str) -> str:
        return re.sub(r"[^A-Za-z0-9_]", "_", n)

    _used_names: set = set()

    def _unique(n: str) -> str:
        base = n
        k = 2
        while n in _used_names:
            n = f"{base}_{k}"
            k += 1
        _used_names.add(n)
        return n

    for bd in bone_dicts:
        bd["name"] = _unique(_sanitize_name(bd["name"]))
    for md in mesh_dicts:
        md["name"] = _unique(_sanitize_name(md["name"]))

    export_xcache_to_file(
        filepath, bone_dicts, anim_frame_count, meshes=mesh_dicts or None
    )

    if mesh_dicts:
        total_verts = sum(len(m["verts"]) for m in mesh_dicts)
        total_tris = sum(len(m["faces"]) for m in mesh_dicts)
        warnings.append(
            f"Wrote {len(bone_dicts)} bone(s), {anim_frame_count} animation "
            f"frame(s), {len(mesh_dicts)} mesh(es) ({total_verts} vertices, "
            f"{total_tris} triangles). Material/flags block uses default "
            f"values — texture paths preserved from material custom "
            f"properties / image nodes if present."
        )

    return {"FINISHED"}, warnings


def export_xcache_from_blender(context, filepath, *args, **kwargs):
    """Export, first undoing the importer's io_directx_x-style adjustments
    (frame-1 rest skeleton, handedness mirror) so the file keeps the original
    bind pose and left-handed layout; they are re-applied afterwards."""
    from .importer import (MIRROR_FLAG, K_ORIG, unmirror_scene, mirror_scene,
                           restore_original_rest, reapply_frame1_rest)

    scene = context.scene
    flagged = [o for o in scene.objects if o.get(MIRROR_FLAG)]
    rested = [o for o in scene.objects if o.type == "ARMATURE" and K_ORIG in o]
    if not flagged and not rested:
        return _export_xcache_raw(context, filepath, *args, **kwargs)
    orig_frame = scene.frame_current
    if flagged:
        unmirror_scene(context, flagged)
    for o in rested:
        restore_original_rest(context, o)
    try:
        return _export_xcache_raw(context, filepath, *args, **kwargs)
    finally:
        for o in rested:
            reapply_frame1_rest(context, o)
        if flagged:
            mirror_scene(context, flagged)
        scene.frame_set(orig_frame)
