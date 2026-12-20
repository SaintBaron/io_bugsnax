"""Cache -> Blender import for all three Bugsnax cache formats.

* import_cache   -- .objcache / .daecache static mesh.
* import_xcache  -- .xcache skinned character
                    (mesh + armature + weights + animation).
"""

import json
import os
import math
import re
import traceback
import bpy
from mathutils import Matrix, Vector, Quaternion
from . import parser as cache_parser
from .parser import parse_xcache_file


# Search paths for textures referenced by the cache. Bugsnax stores
# asset-relative paths like "Content/Models/.../foo_D.dds" but the
# user's local file layout might differ.
_TEXTURE_SUBDIRS = ("", "Textures", "tex", "textures", "Content")
_TEXTURE_EXTS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".tga",
    ".dds",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
)


def _try_load_image(base_dir: str, asset_path: str):
    """Locate a texture on disk near `base_dir`, falling back to a 1x1
    placeholder image whose `filepath` keeps the original reference so
    it round-trips on export."""
    asset_path = asset_path.replace("\\", "/")
    asset_name = os.path.basename(asset_path)

    # Try the full path, then progressively shorter tails of it.
    tails = [asset_path]
    parts = asset_path.split("/")
    while len(parts) > 1:
        parts = parts[1:]
        tails.append("/".join(parts))

    candidates = []
    for tail in tails:
        stem, _ = os.path.splitext(tail)
        for sub in _TEXTURE_SUBDIRS:
            for ext in _TEXTURE_EXTS:
                candidates.append(os.path.join(base_dir, sub, stem + ext))
                # Also try up to three parent directories.
                parent = base_dir
                for _ in range(3):
                    parent = os.path.dirname(parent)
                    if not parent:
                        break
                    candidates.append(os.path.join(parent, sub, stem + ext))

    seen = set()
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        if os.path.isfile(c):
            try:
                return bpy.data.images.load(c, check_existing=True)
            except Exception:
                continue

    placeholder = bpy.data.images.new(asset_name, width=1, height=1, alpha=True)
    placeholder.filepath = os.path.join(base_dir, asset_path)
    placeholder.source = "FILE"
    return placeholder


# Per-image transparency cache (keyed by datablock name) so a texture
# reused across many materials is only inspected once.
_ALPHA_CACHE: dict = {}


def _image_has_transparency(img) -> bool:
    """Return True only if the image genuinely contains sub-1.0 alpha.

    Mirror of the .xcache importer's check, as a standalone function.
    Most diffuse textures are fully opaque; only foliage / cutout
    textures (common in daecache: leaves, bushes, palms) carry real
    transparency. We must not blend the opaque ones or every textured
    surface goes see-through.

    Never index img.pixels element-by-element (each access is a
    separate Python->C call). Read the whole buffer in one bulk call
    and slice the alpha channel. Cheapest checks first (no pixel read):
      1. None / 1x1 placeholder              -> opaque
      2. No alpha channel (depth 8/24, <4ch) -> opaque
    Any error -> assume opaque (safe default keeps the material solid).
    """
    try:
        if img is None:
            return False
        key = (img.name, tuple(img.size), getattr(img, "depth", 0))
        if key in _ALPHA_CACHE:
            return _ALPHA_CACHE[key]

        def _decide():
            if img.size[0] <= 1 and img.size[1] <= 1:
                return False
            depth = getattr(img, "depth", 0)
            channels = getattr(img, "channels", 0)
            if depth in (8, 24) or (channels and channels < 4):
                return False
            n = len(img.pixels)
            if n < 4 or channels < 4:
                return False
            try:
                import numpy as np

                buf = np.empty(n, dtype=np.float32)
                img.pixels.foreach_get(buf)
                alpha = buf[3::channels]
                return bool((alpha < 0.996).any())
            except Exception:
                try:
                    flat = img.pixels[:]
                    amin = 1.0
                    for a in flat[3::channels]:
                        if a < amin:
                            amin = a
                            if amin < 0.996:
                                break
                    return amin < 0.996
                except Exception:
                    return False

        result = _decide()
        _ALPHA_CACHE[key] = result
        return result
    except Exception:
        return False


def _build_material(
    mesh_name: str,
    textures: list,
    base_dir: str,
    tint_rgba: bytes,
    load_textures: bool,
    use_diffuse_alpha: bool = False,
):
    """Build a Principled-BSDF material with up to three texture slots
    (diffuse, normal, specular). Missing slots are skipped."""
    mat = bpy.data.materials.new(name=mesh_name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        return mat

    if tint_rgba and len(tint_rgba) >= 3:
        bsdf.inputs["Base Color"].default_value = (
            tint_rgba[0] / 255.0,
            tint_rgba[1] / 255.0,
            tint_rgba[2] / 255.0,
            1.0,
        )

    if not load_textures:
        return mat

    def _add_image_node(asset_path, x, y):
        if not asset_path:
            return None
        img = _try_load_image(base_dir, asset_path)
        if img is None:
            return None
        node = nodes.new("ShaderNodeTexImage")
        node.image = img
        node.location = (x, y)
        return node

    if len(textures) >= 1:
        diff = _add_image_node(textures[0], -400, 300)
        if diff is not None:
            links.new(diff.outputs["Color"], bsdf.inputs["Base Color"])

            # Connect the diffuse texture's alpha -> material Alpha when
            # "Use Diffuse Alpha" is on AND the texture genuinely carries
            # sub-1.0 alpha. daecache foliage (leaves, bushes, palms)
            # encodes cutout transparency in the diffuse alpha; opaque
            # textures are left fully solid so they don't go see-through.
            # Same approach as the .xcache importer: CLIP (alpha
            # threshold), not BLEND, so only the genuinely transparent
            # pixels are discarded and the rest stays solid and clean.
            if use_diffuse_alpha:
                try:
                    if _image_has_transparency(diff.image):
                        links.new(diff.outputs["Alpha"], bsdf.inputs["Alpha"])
                        mat.blend_method = "CLIP"
                        try:
                            mat.alpha_threshold = 0.5
                        except Exception:
                            pass
                        try:
                            mat.show_transparent_back = False
                        except Exception:
                            pass
                    else:
                        try:
                            mat.blend_method = "OPAQUE"
                        except Exception:
                            pass
                except Exception:
                    pass

    if len(textures) >= 2:
        norm = _add_image_node(textures[1], -400, 0)
        if norm is not None:
            try:
                norm.image.colorspace_settings.name = "Non-Color"
            except Exception:
                pass
            nmap = nodes.new("ShaderNodeNormalMap")
            nmap.location = (-180, 0)
            links.new(norm.outputs["Color"], nmap.inputs["Color"])
            links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if len(textures) >= 3:
        spec = _add_image_node(textures[2], -400, -300)
        if spec is not None:
            try:
                spec.image.colorspace_settings.name = "Non-Color"
            except Exception:
                pass
            # Blender 4.x renamed "Specular" to "Specular IOR Level".
            for input_name in ("Specular IOR Level", "Specular"):
                if input_name in bsdf.inputs:
                    links.new(spec.outputs["Color"], bsdf.inputs[input_name])
                    break

    return mat


def _build_mesh_object(
    mesh_data: cache_parser.CacheMesh, obj_name: str, global_scale: float
):
    """Build a Blender Object + Mesh from `mesh_data`."""
    me = bpy.data.meshes.new(obj_name)

    # Cache files are Y-up (DirectX / 3DS Max); rotate +90° about X
    # into Blender's Z-up: (x, y, z) → (x, -z, y). Baked into vertex
    # coordinates so the object's world matrix stays identity.
    s = global_scale
    verts = [(p[0] * s, -p[2] * s, p[1] * s) for p in mesh_data.positions]
    faces = [tuple(f) for f in mesh_data.faces]
    me.from_pydata(verts, [], faces)
    me.update()

    # Per-vertex split normals, rotated to match the position transform.
    if mesh_data.normals and hasattr(me, "normals_split_custom_set"):
        for poly in me.polygons:
            poly.use_smooth = True
        rotated = [(n[0], -n[2], n[1]) for n in mesh_data.normals]
        try:
            _lvis = [0] * len(me.loops)
            me.loops.foreach_get("vertex_index", _lvis)
        except Exception:
            _lvis = [lp.vertex_index for lp in me.loops]
        n_rot = len(rotated)
        loop_normals = [
            rotated[vi] if vi < n_rot else (0.0, 0.0, 1.0) for vi in _lvis
        ]
        try:
            if hasattr(me, "use_auto_smooth"):
                me.use_auto_smooth = True
            me.normals_split_custom_set(loop_normals)
        except Exception:
            pass

    # One bulk read of loop -> vertex mapping, reused by every layer
    # below. foreach_get/foreach_set are single Python->C calls; the
    # previous per-loop indexing was one call per corner per layer.
    n_loops = len(me.loops)
    loop_vis = [0] * n_loops
    try:
        me.loops.foreach_get("vertex_index", loop_vis)
    except Exception:
        loop_vis = [lp.vertex_index for lp in me.loops]

    def _set_uv_layer(layer, per_vert_uv, flip_v):
        flat = [0.0] * (n_loops * 2)
        n_src = len(per_vert_uv)
        for li, vi in enumerate(loop_vis):
            if vi < n_src:
                u, v = per_vert_uv[vi]
                flat[li * 2] = u
                flat[li * 2 + 1] = (1.0 - v) if flip_v else v
        try:
            layer.data.foreach_set("uv", flat)
        except Exception:
            for li in range(n_loops):
                layer.data[li].uv = (flat[li * 2], flat[li * 2 + 1])

    # Primary UV (V-flip to match Blender's convention).
    if mesh_data.uvs:
        _set_uv_layer(me.uv_layers.new(name="UVMap"), mesh_data.uvs, True)

    # Daecache extras as extra UV layers (preserved verbatim for export).
    for layer_name, src in (("UV2", mesh_data.uv2), ("UV3", mesh_data.uv3)):
        if not src:
            continue
        _set_uv_layer(me.uv_layers.new(name=layer_name), src, False)

    # Per-vertex colour as a corner BYTE_COLOR attribute.
    if mesh_data.colors:
        try:
            attr = me.color_attributes.new(
                name="Col", type="BYTE_COLOR", domain="CORNER"
            )
            flat = [1.0] * (n_loops * 4)
            n_src = len(mesh_data.colors)
            for li, vi in enumerate(loop_vis):
                if vi < n_src:
                    c = mesh_data.colors[vi]
                    if len(c) >= 4:
                        base = li * 4
                        flat[base] = c[0] / 255.0
                        flat[base + 1] = c[1] / 255.0
                        flat[base + 2] = c[2] / 255.0
                        flat[base + 3] = c[3] / 255.0
            try:
                attr.data.foreach_set("color", flat)
            except Exception:
                for li in range(n_loops):
                    attr.data[li].color = tuple(flat[li * 4 : li * 4 + 4])
        except Exception:
            pass

    return bpy.data.objects.new(obj_name, me)


def import_cache(
    context,
    filepath: str,
    global_scale: float = 1.0,
    import_textures: bool = True,
    use_diffuse_alpha: bool = False,
    **_,
):
    """Import .objcache or .daecache as a static mesh object."""
    mesh_data = cache_parser.parse_cache_file(filepath)
    base_dir = os.path.dirname(filepath)
    name_hint = os.path.splitext(os.path.basename(filepath))[0]

    obj = _build_mesh_object(mesh_data, name_hint, global_scale)
    context.collection.objects.link(obj)
    context.view_layer.objects.active = obj
    obj.select_set(True)

    has_tint = mesh_data.tint_rgba and mesh_data.tint_rgba[:3] not in (
        b"\xff\xff\xff",
        b"\x00\x00\x00",
    )
    if mesh_data.textures or has_tint:
        mat = _build_material(
            name_hint,
            mesh_data.textures,
            base_dir,
            mesh_data.tint_rgba,
            import_textures,
            use_diffuse_alpha=use_diffuse_alpha,
        )
        obj.data.materials.append(mat)

    return {"FINISHED"}, []


# ============================================================================
# .xcache  (SEMS skinned-character cache)
# Consolidated from the former xcache_importer.py. This is the frozen,
# reverse-engineered SEMS logic (validated against a large Bugsnax dev
# corpus); only its module header was merged — the logic is unchanged.
# ============================================================================

_KEY_TYPE_VALUES = {
    # Per Microsoft Learn AnimationKey spec, keyType values are:
    #   0 = rotation (4-float quaternion)
    #   1 = scale    (3-float vector)
    #   2 = position (3-float vector)
    #   3 = matrix   (16-float 4x4)
    # Bugsnax xcache files also use keyType=4 for matrix tracks
    # (an engine-specific extension/deviation). Both 3 and 4 are
    # treated as 16-float matrix keys downstream.
    0: 4,
    1: 3,
    2: 3,
    3: 16,
    4: 16,
}


def _mat4_from_list(vals):
    if len(vals) < 16:
        return Matrix.Identity(4)
    return Matrix(
        [
            [vals[0], vals[1], vals[2], vals[3]],
            [vals[4], vals[5], vals[6], vals[7]],
            [vals[8], vals[9], vals[10], vals[11]],
            [vals[12], vals[13], vals[14], vals[15]],
        ]
    ).transposed()


class _SyntheticKeyNode:
    """Minimal object mimicking an XNode AnimationKey for synthetic tracks."""

    __slots__ = ("_nums",)

    def __init__(self, nums_list):
        self._nums = nums_list

    def nums(self):
        return self._nums


def _compose_type4_from_trs(rot_node, scale_node, trans_node):
    """Compose per-channel TRS animation keys into a single type-4 (matrix)
    key sequence.

    This is an optimization for files where rotation, scale, and translation
    tracks share identical tick sequences (e.g. Bugsnax xcache exports).
    For files where the tracks have different key densities — e.g. Project
    Zomboid, where scale is often just 2 keys while rotation has 21 — the
    composition cannot be done by simple index-pairing without distorting
    the animation. In that case we return None and let the caller fall back
    to per-track processing, which handles arbitrary key densities correctly
    via Blender's separate F-curve channels.
    """

    def _parse(node, expected):
        nums = node.nums()
        if len(nums) < 2:
            return None
        count = int(nums[1])
        out = []
        i = 2
        while i < len(nums) and len(out) < count:
            if i + 1 >= len(nums):
                break
            tick = nums[i]
            i += 1
            i += 1
            if i + expected > len(nums):
                break
            out.append((tick, nums[i : i + expected]))
            i += expected
        return out

    rot_frames = _parse(rot_node, 4)
    scale_frames = _parse(scale_node, 3)
    trans_frames = _parse(trans_node, 3)
    if not rot_frames or not scale_frames or not trans_frames:
        return None

    # Bail out unless all three tracks have the SAME tick sequence.  This
    # is the only case where simple index-pairing produces a correct
    # composition. Track-count mismatch (or matching counts with diverging
    # ticks) means the file stores TRS at different sample densities and
    # the per-track path must handle them independently.
    if len(rot_frames) != len(scale_frames) or len(rot_frames) != len(trans_frames):
        return None
    for (rt, _), (st, _), (tt, _) in zip(rot_frames, scale_frames, trans_frames):
        if rt != st or rt != tt:
            return None

    n = len(rot_frames)
    if n == 0:
        return None

    out_nums = [4.0, float(n)]
    for i in range(n):
        tick, rot_vals = rot_frames[i]
        _, scale_vals = scale_frames[i]
        _, trans_vals = trans_frames[i]

        # The direct key_type==0 path (below, in the per-track branch)
        # reads these same file floats as
        # `Quaternion((vals[0], -vals[1], -vals[2], -vals[3]))` — negating
        # the vector part to convert the file's quaternion convention into
        # Blender's. This synthesis path built the matrix straight from
        # the raw (w, x, y, z) with no negation, which is the exact
        # matrix transpose (i.e. the inverse rotation) of what the direct
        # path produces for the same input: verified R_direct @ R_synth
        # != I but R_direct.T == R_synth to machine precision for a
        # representative quaternion. Every bone whose file only stores
        # separate rotation/scale/position tracks (types 0/1/2, no native
        # matrix track) — which in practice is nearly every bone, since
        # the writer never emits a native type-3/4 track — took this
        # synthesis path and so had its rotation baked in reverse.
        # File quaternions are (w, x, y, z) applied directly; verified
        # against a known-good .x rig (0.0 joint-position error over 368 frames).
        # Do NOT negate the vector part: that inverts every rotation.
        w, x, y, z = rot_vals[0], rot_vals[1], rot_vals[2], rot_vals[3]
        sx, sy, sz = scale_vals[:3]
        tx, ty, tz = trans_vals[:3]

        r00 = 1.0 - 2.0 * (y * y + z * z)
        r01 = 2.0 * (x * y - z * w)
        r02 = 2.0 * (x * z + y * w)
        r10 = 2.0 * (x * y + z * w)
        r11 = 1.0 - 2.0 * (x * x + z * z)
        r12 = 2.0 * (y * z - x * w)
        r20 = 2.0 * (x * z - y * w)
        r21 = 2.0 * (y * z + x * w)
        r22 = 1.0 - 2.0 * (x * x + y * y)

        r00 *= sx
        r01 *= sx
        r02 *= sx
        r10 *= sy
        r11 *= sy
        r12 *= sy
        r20 *= sz
        r21 *= sz
        r22 *= sz

        out_nums.extend(
            [
                tick,
                16.0,
                r00,
                r01,
                r02,
                0.0,
                r10,
                r11,
                r12,
                0.0,
                r20,
                r21,
                r22,
                0.0,
                tx,
                ty,
                tz,
                1.0,
            ]
        )

    return _SyntheticKeyNode(out_nums)


def _axis_matrix(axis_forward, axis_up):
    _AXES = {
        "X": (1, 0, 0),
        "-X": (-1, 0, 0),
        "Y": (0, 1, 0),
        "-Y": (0, -1, 0),
        "Z": (0, 0, 1),
        "-Z": (0, 0, -1),
    }
    import numpy as np

    fwd = np.array(_AXES[axis_forward], float)
    upv = np.array(_AXES[axis_up], float)
    rgt = np.cross(fwd, upv)
    F = np.column_stack([rgt, upv, fwd])
    B = np.column_stack([(1, 0, 0), (0, 0, 1), (0, 1, 0)])
    M3 = (B @ np.linalg.inv(F)).astype(float)
    return Matrix(
        [[float(M3[r, c]) for c in range(3)] + [0] for r in range(3)] + [[0, 0, 0, 1]]
    )


def _collect_offset_matrices(root_node):
    bind_poses = {}

    def walk(node):
        if node.kind == "SkinWeights":
            bone_name = next((v for t, v in node.values if t == "STR"), None)
            if bone_name is None:
                bone_name = next((v for t, v in node.values if t == "WORD"), None)
            nums = node.nums()
            if bone_name and nums:
                n = int(nums[0])
                # matrixOffset comes after n vis + n weights.
                # For empty SW (n=0), it's at index 1.
                mo_start = 1 + n + n
                if len(nums) < mo_start + 16:
                    for child in node.children:
                        walk(child)
                    return
                offset_vals = nums[mo_start : mo_start + 16]
                # Validate: skip identity matrices (likely uninit) and
                # singular matrices. A non-trivial bind matrix has a
                # finite determinant != 1.0 in the rotation part OR
                # a non-zero translation. Identity matrices belong
                # to bones that never moved from world origin OR
                # placeholders that the file never filled in.
                offset_mat = _mat4_from_list(offset_vals)
                # Identity check: any non-trivial bind matrix has elements
                # that differ from identity by more than rounding noise.
                # Identity means "no bind data" — skip and let FTM fallback
                # handle this bone.
                ident = Matrix.Identity(4)
                diff = offset_mat - ident
                is_identity = (
                    max(abs(diff[r][c]) for r in range(4) for c in range(4)) < 1e-5
                )
                if is_identity:
                    for child in node.children:
                        walk(child)
                    return
                try:
                    bind_poses[bone_name] = offset_mat.inverted()
                except ValueError:
                    pass
        for child in node.children:
            walk(child)

    walk(root_node)
    return bind_poses


def _collect_ftm_globals(frame_node, parent_mat=None):
    if parent_mat is None:
        parent_mat = Matrix.Identity(4)
    ftm = frame_node.child("FrameTransformMatrix")
    local_mat = _mat4_from_list(ftm.nums()) if ftm else Matrix.Identity(4)
    global_mat = parent_mat @ local_mat
    result = {frame_node.name: global_mat}
    for child in frame_node.children:
        if child.kind == "Frame":
            result.update(_collect_ftm_globals(child, global_mat))
    return result


def _compute_animation_frame_range(root):
    min_f = None
    max_f = None
    for anim_set in [n for n in root.children if n.kind == "AnimationSet"]:
        for anim_node in anim_set.children_of("Animation"):
            for key_node in anim_node.children_of("AnimationKey"):
                nums = key_node.nums()
                if len(nums) < 2:
                    continue
                key_type = int(nums[0])
                key_count = int(nums[1])
                expected = _KEY_TYPE_VALUES.get(key_type)
                if expected is None:
                    continue

                i = 2
                for _ in range(key_count):
                    if i + 1 >= len(nums):
                        break
                    tick = nums[i]
                    i += 2
                    if i + expected > len(nums):
                        break
                    i += expected
                    if min_f is None or tick < min_f:
                        min_f = tick
                    if max_f is None or tick > max_f:
                        max_f = tick
    if min_f is None:
        return None
    return int(round(min_f)), int(round(max_f))


def _build_cross_content_search_paths(basename: str, anchor_dir: str) -> list:
    """Return candidate absolute paths for a texture that may live in a
    different subfolder than the file being imported.

    Bugsnax textures are stored at full engine paths such as:
        Content/Models/Bugs/Banana/Banana_D.dds

    When the xcache is in e.g. Content/Characters/Banana/ the existing
    four search paths don't reach the Models/ subtree.  This function
    adds three more tiers:

      1. Derive a likely subdirectory name from the texture stem by
         stripping common material suffixes (_D, _N, _S, _AO, …) and
         probe that named sibling folder at every ancestor level up to
         5 hops.  This is the highest-priority hit for the standard
         Bugsnax layout: Banana_D.dds → probe …/Banana/Banana_D.dds.

      2. Scan all sibling directories at the same level as anchor_dir.

      3. Walk up to find a "Content" ancestor and do a depth-2 scan of
         every folder inside it (e.g. Content/Models/Bugs/*/Banana_D.dds).
    """
    candidates = []
    stem_full = os.path.splitext(basename)[0]  # "Banana_D"

    # Strip common material-map suffixes to get the likely folder name.
    dir_stem = (
        re.sub(
            r"_(?:D|N|S|R|E|M|AO|ARM|Mask|Roughness|Metalness|Normal|Diffuse|Specular)$",
            "",
            stem_full,
            flags=re.IGNORECASE,
        )
        or stem_full
    )  # "Banana"

    # 1. Stem-named sibling at each ancestor level (highest priority)
    ancestor = anchor_dir
    for _ in range(5):
        parent = os.path.dirname(ancestor)
        if not parent or parent == ancestor:
            break
        candidates.append(os.path.join(parent, dir_stem, basename))
        ancestor = parent

    # 2. All peer sibling directories at anchor_dir's level
    parent = os.path.dirname(anchor_dir)
    if parent and parent != anchor_dir:
        try:
            for sibling in os.listdir(parent):
                sib_path = os.path.join(parent, sibling)
                if os.path.isdir(sib_path):
                    candidates.append(os.path.join(sib_path, basename))
        except OSError:
            pass

    # 3. Walk up to find a "Content" ancestor, depth-2 scan inside it
    content_root = None
    check = anchor_dir
    for _ in range(6):
        if os.path.basename(check).lower() == "content":
            content_root = check
            break
        up = os.path.dirname(check)
        if not up or up == check:
            break
        check = up

    if content_root:
        try:
            for top in os.listdir(content_root):
                top_path = os.path.join(content_root, top)
                if not os.path.isdir(top_path):
                    continue
                # Direct stem-named subdir: e.g. Content/Models/Bugs/Banana/
                candidates.append(os.path.join(top_path, dir_stem, basename))
                try:
                    for sub in os.listdir(top_path):
                        sub_path = os.path.join(top_path, sub)
                        if os.path.isdir(sub_path):
                            candidates.append(os.path.join(sub_path, basename))
                except OSError:
                    continue
        except OSError:
            pass

    return candidates


def _import_xcache_raw(
    context,
    filepath,
    global_scale=1.0,
    axis_forward="-Z",
    axis_up="Y",
    import_normals=True,
    import_uvs=True,
    import_materials=True,
    import_textures=True,
    import_armature=True,
    import_weights=True,
    import_animation=True,
    anim_fps=0.0,
    set_frame_range=True,
    rest_pose_source="BIND",
    infer_sharps=True,
    sharp_angle_deg=75.0,
    lock_root_translation=False,
    lock_leaf_translation=False,
    smooth_shade_from_faces=False,
    weld_duplicate_verts=True,
    use_diffuse_alpha=True,
    split_submeshes=True,
    **_,
):
    print(f"[io_bugsnax] importing {filepath!r} (parser={__import__('os').path.abspath(__file__)})")

    # rest_pose_source default ('BIND') is now used as-is for both
    # .x and .xcache files. Verified empirically (vert centroid vs
    # bind-position vs FTM-position distance) that mesh data in both
    # formats is authored in BIND pose: inv(matrixOffset) puts bones
    # where the verts already are, so the mesh appears at rest
    # correctly without any vertex rebinding. FTM in these files is
    # an animation snapshot (Watermelon's extended-ragdoll legs,
    # LidOpen blendshapes scaled to 0.001) — using it as the rest
    # matrix forces the rebind to drag verts into FTM-space, which
    # for Watermelon visibly stretches the body and scatters the leg
    # geometry into floating fragments.
    #
    # 'FRAME_TRANSFORM' from the user falls through unchanged for
    # power users who want Fragmotion-style FTM-rest behaviour.

    root = parse_xcache_file(
        filepath,
        split_submeshes=split_submeshes,
    )

    base_dir = os.path.dirname(filepath)

    # ----- Passthrough text capture -----
    # The exporter doesn't natively re-emit template declarations or
    # "auxiliary" frames like PZ's Translation_Data (which exists at the
    # top level of the file but isn't part of the skeleton or mesh
    # hierarchy). To make round-trip lossless, capture those blocks as
    # raw source text now and stash them so the exporter can spit them
    # back out verbatim. This only works for the text .x format; binary
    # .x and .xcache have no template equivalent.
    passthrough_templates = []
    passthrough_frames = {}
    passthrough_decldata = {}  # mesh_name -> raw DeclData block text
    passthrough_xskinheader = {}  # mesh_name -> raw XSkinMeshHeader block text
    passthrough_animations = {}  # target_name -> raw Animation block text
    try:
        with open(filepath, "rb") as _fh:
            _raw = _fh.read(64)
        if _raw[:16] == b"xof 0303txt 0032":
            with open(filepath, "r", encoding="latin-1", errors="replace") as _fh:
                _full_text = _fh.read()

            def _extract_braced_block(text, start_idx):
                # Given index pointing at a `{`, walk the matching brace.
                depth = 0
                j = start_idx
                while j < len(text):
                    if text[j] == "{":
                        depth += 1
                    elif text[j] == "}":
                        depth -= 1
                        if depth == 0:
                            return j + 1
                    j += 1
                return j

            # All `template Foo { ... }` declarations
            for _m in re.finditer(r"\btemplate\s+\w+\s*\{", _full_text):
                _start = _m.start()
                _open_brace = _full_text.index("{", _start)
                _end = _extract_braced_block(_full_text, _open_brace)
                passthrough_templates.append(_full_text[_start:_end].rstrip())

            # Any top-level Frame in the source file
            top_frame_names = {c.name for c in root.children if c.kind == "Frame"}
            for _m in re.finditer(r"(?m)^\s*Frame\s+(\w+)\s*\{", _full_text):
                _name = _m.group(1)
                if _name not in top_frame_names:
                    continue
                _start = _full_text.find("Frame", _m.start())
                _open_brace = _full_text.index("{", _start)
                _end = _extract_braced_block(_full_text, _open_brace)
                passthrough_frames[_name] = _full_text[_start:_end].rstrip()

            # Per-mesh DeclData and XSkinMeshHeader
            for _m in re.finditer(r"(?m)^\s*Mesh\s+(\w+)\s*\{", _full_text):
                _mesh_name = _m.group(1)
                _mesh_start = _full_text.find("Mesh", _m.start())
                _mesh_open = _full_text.index("{", _mesh_start)
                _mesh_end = _extract_braced_block(_full_text, _mesh_open)
                _mesh_text = _full_text[_mesh_start:_mesh_end]
                for _kind, _stash in [
                    ("DeclData", passthrough_decldata),
                    ("XSkinMeshHeader", passthrough_xskinheader),
                ]:
                    _km = re.search(r"\b" + _kind + r"\s*\{", _mesh_text)
                    if _km is None:
                        continue
                    _ks = _km.start()
                    _ko = _mesh_text.index("{", _ks)
                    _ke = _extract_braced_block(_mesh_text, _ko)
                    _stash[_mesh_name] = _mesh_text[_ks:_ke].rstrip()

            # Per-target Animation blocks (so non-bone frames like
            # Translation_Data still get a track on round-trip)
            for _m in re.finditer(r"AnimationSet\s+\w+\s*\{", _full_text):
                _line_start = _full_text.rfind("\n", 0, _m.start()) + 1
                if "template" in _full_text[_line_start : _m.start()]:
                    continue
                _as_start = _m.start()
                _as_open = _full_text.index("{", _as_start)
                _as_end = _extract_braced_block(_full_text, _as_open)
                _as_text = _full_text[_as_start:_as_end]
                for _am in re.finditer(r"Animation\s*\{", _as_text):
                    _aline_start = _as_text.rfind("\n", 0, _am.start()) + 1
                    if "template" in _as_text[_aline_start : _am.start()]:
                        continue
                    _a_start = _am.start()
                    _a_open = _as_text.index("{", _a_start)
                    _a_end = _extract_braced_block(_as_text, _a_open)
                    _a_text = _as_text[_a_start:_a_end]
                    _ref = re.search(r"\{\s*(\w+)\s*\}", _a_text)
                    if _ref:
                        passthrough_animations[_ref.group(1)] = _a_text.rstrip()
                break
    except Exception:
        passthrough_templates = []
        passthrough_frames = {}
        passthrough_decldata = {}
        passthrough_xskinheader = {}
        passthrough_animations = {}

    state = _ImportState(
        base_dir=base_dir,
        global_scale=global_scale,
        import_normals=import_normals,
        import_uvs=import_uvs,
        import_materials=import_materials,
        import_textures=import_textures,
        import_armature=import_armature,
        import_weights=import_weights,
        import_animation=import_animation,
        anim_fps=anim_fps,
        rest_pose_source=rest_pose_source,
        infer_sharps=infer_sharps,
        sharp_angle_deg=sharp_angle_deg,
        lock_root_translation=lock_root_translation,
        lock_leaf_translation=lock_leaf_translation,
        smooth_shade_from_faces=smooth_shade_from_faces,
        weld_duplicate_verts=weld_duplicate_verts,
        use_diffuse_alpha=use_diffuse_alpha,
        split_submeshes=split_submeshes,
    )
    state._passthrough_decldata = passthrough_decldata
    state._passthrough_xskinheader = passthrough_xskinheader

    # When the source is a .xcache binary, record the absolute path so that
    # _build_mesh can stash it on each created mesh object for exporter use.
    if filepath.lower().endswith(".xcache"):
        state._source_xcache_path = os.path.abspath(filepath)

    # Create a collection named after the file (without extension) and link it
    # into the active scene so all imported objects land there together rather
    # than loose in the top-level scene collection.
    import_col_name = os.path.splitext(os.path.basename(filepath))[0]
    import_col = bpy.data.collections.new(import_col_name)
    context.scene.collection.children.link(import_col)
    state._import_collection = import_col

    file_ticks_per_second = None
    for node in root.children:
        if node.kind == "AnimTicksPerSecond":
            nums = node.nums()
            if nums:
                file_ticks_per_second = nums[0]
                state.ticks_per_second = nums[0]

    if anim_fps and anim_fps > 0:
        # User-specified FPS: use that as the target Blender scene FPS,
        # and scale tick values from the file's resolution to match.
        target_fps = anim_fps
        if file_ticks_per_second and file_ticks_per_second > 0:
            state.tick_scale = float(target_fps) / float(file_ticks_per_second)
        state.ticks_per_second = target_fps
    elif file_ticks_per_second is not None and file_ticks_per_second > 240:
        # High-precision tick rate (e.g. Project Zomboid uses 4800) —
        # Blender's scene FPS field is integer with effective max around
        # 240 in normal use, and using 4800 as the frame-number unit makes
        # the timeline confusing (animations that are <1 second land at
        # frames 0..3200 instead of 0..20).
        # Normalize to 30 fps: scale tick values down so animation length
        # in frames matches duration-in-seconds × 30.
        target_fps = 30.0
        state.tick_scale = target_fps / float(file_ticks_per_second)
        state.ticks_per_second = target_fps

    mat_nodes = [n for n in root.children if n.kind == "Material"]
    for node in mat_nodes:
        state.parse_material(node, base_dir)

    frame_nodes = [n for n in root.children if n.kind == "Frame"]

    if import_armature and frame_nodes:
        bind_poses = _collect_offset_matrices(root)
        ftm_globals = {}
        for fn in frame_nodes:
            ftm_globals.update(_collect_ftm_globals(fn))

        # SkinWeights matrixOffset is the inverse bind pose (the mesh
        # was authored against this), and FTM is the bone position at
        # the first animation keyframe. For Bugsnax xcache and some .x
        # files these disagree; matrixOffset is the ground truth for
        # binding, FTM drives rest-pose orientation. Bones without
        # SkinWeights data fall back to FTM.

        # Axis conversion DirectX (left-handed, Y-up) → Blender
        # (right-handed, Z-up). Previously a further 180° spin about Z
        # was applied here, which left imported characters facing -Y.
        # Dropped so models face +Y (forward) as requested.
        conv_mat = _axis_matrix(axis_forward, axis_up)

        state.build_armature(frame_nodes, context, bind_poses, ftm_globals, conv_mat)

        # Stash passthrough text on the armature so the exporter can
        # re-emit templates and auxiliary frames verbatim on round-trip.
        if state.armature_obj is not None:
            arm_data = state.armature_obj.data
            if passthrough_templates:
                arm_data["_x_templates"] = "\n\n".join(passthrough_templates)

            def _frame_owns_skeleton_or_mesh(node):
                if node.name in state._skel_root_names:
                    return True
                for ch in node.children:
                    if ch.kind == "Mesh":
                        return True
                    if ch.kind == "Frame" and _frame_owns_skeleton_or_mesh(ch):
                        return True
                return False

            aux_blocks = []
            aux_anim_blocks = []
            for fn in frame_nodes:
                if _frame_owns_skeleton_or_mesh(fn):
                    continue
                txt = passthrough_frames.get(fn.name)
                if txt:
                    aux_blocks.append(txt)
                anim_txt = passthrough_animations.get(fn.name)
                if anim_txt:
                    aux_anim_blocks.append(anim_txt)
            if aux_blocks:
                arm_data["_x_aux_frames"] = "\n\n".join(aux_blocks)
            if aux_anim_blocks:
                arm_data["_x_aux_animations"] = "\n\n".join(aux_anim_blocks)

    for anim_set in [n for n in root.children if n.kind == "AnimationSet"]:
        for anim_node in anim_set.children_of("Animation"):
            ref = anim_node.child("REF")
            if not ref:
                continue
            bname = next((v for t, v in ref.values if t == "WORD"), None)
            if not bname:
                continue
            for key_node in anim_node.children_of("AnimationKey"):
                knums = key_node.nums()
                if len(knums) < 2 or int(knums[0]) != 1:
                    continue
                scale_vals = []
                i = 2
                while i < len(knums):
                    if i + 1 >= len(knums):
                        break
                    i += 1
                    i += 1
                    if i + 3 > len(knums):
                        break
                    scale_vals.append(knums[i])
                    i += 3
                if scale_vals and all(abs(v) < 0.01 for v in scale_vals):
                    state._always_hidden_bones.add(bname)

    for node in root.children:
        if node.kind == "Frame":
            try:
                state.import_frame_meshes(node, context)
            except Exception:
                # Per-top-level-frame failures should not abort the import
                # — other frames may still produce useful geometry. Print
                # the traceback so the failure is diagnosable from the
                # system console instead of vanishing silently.
                print(f"[io_bugsnax] frame '{node.name}' mesh import failed:")
                traceback.print_exc()

    if import_animation:
        anim_sets = [n for n in root.children if n.kind == "AnimationSet"]
        for node in anim_sets:
            # Per-AnimationSet failures should not abort the import —
            # the skeleton and meshes are already in scene by this point
            # and a partial set of animation channels is more useful than
            # losing the whole import.
            try:
                state.import_animation_set(node, context)
            except Exception:
                print(f"[io_bugsnax] AnimationSet '{node.name}' import failed:")
                traceback.print_exc()

    if import_animation and set_frame_range:
        frame_range = _compute_animation_frame_range(root)
        if frame_range:
            fstart, fend = frame_range
            # Apply the same tick → frame scale used for animation keys, so
            # the scene frame range matches where the keys actually land.
            if state.tick_scale != 1.0:
                fstart = int(round(fstart * state.tick_scale))
                fend = int(round(fend * state.tick_scale))

            if fend < fstart:
                fend = fstart
            context.scene.frame_start = fstart
            context.scene.frame_end = fend
            context.scene.frame_set(fstart)

    return {"FINISHED"}


def import_xcache(context, filepath, match_directx_handedness=True, rest_from_frame1=True, **kwargs):
    """Import an .xcache. With match_directx_handedness (default) the result is
    reflected exactly like io_directx_x does, so both importers produce the
    same model (facing, left/right) for the same asset."""
    before_objs = set(bpy.data.objects)
    before_acts = set(bpy.data.actions)
    res = _import_xcache_raw(context, filepath, **kwargs)
    new_objs = [o for o in bpy.data.objects if o not in before_objs]
    new_acts = [a for a in bpy.data.actions if a not in before_acts]
    if rest_from_frame1:
        for o in new_objs:
            if o.type == "ARMATURE":
                try:
                    apply_frame1_rest(context, o, new_objs)
                except Exception:
                    traceback.print_exc()
    if match_directx_handedness:
        mirror_scene(context, new_objs, new_acts)
        fr = context.scene.frame_current
        context.scene.frame_set(fr)
    return res


# ============================================================================
# io_directx_x compatibility: frame-1 rest pose + handedness mirror
#
# Rest pose: a .x file stores the frame-1 pose as its frame matrices, so
# io_directx_x builds the rest skeleton of every UNSKINNED bone (root, hips,
# jar, ...) from frame 1 of the animation, while skinned bones keep their bind
# pose. An .xcache only holds the bind pose. apply_frame1_rest() reproduces
# the .x behaviour: it moves the unskinned bones' rest to their frame-1 pose
# and re-bakes the animation so every world pose and the skinned mesh are
# unchanged. The original rest is stored on the armature so the exporter can
# put it back.
#
# Mirror: .xcache data is left-handed (DirectX). io_directx_x reflects it; a
# plain axis conversion only rotates it, so the model would face the other
# way with left/right swapped. mirror_scene() applies the same reflection
# (X-reflection conjugation + 180 degree turn about Z); unmirror_scene() is
# its exact inverse and is used by the exporter.
# ============================================================================

K_ORIG = "_bugsnax_rest_orig"
K_F1 = "_bugsnax_rest_f1"


class edit_mode:
    """Enter armature edit mode even if the object is hidden / unselected,
    then restore its visibility and the previously active object."""

    def __init__(self, context, arm_obj):
        self.context, self.o = context, arm_obj

    def __enter__(self):
        vl = self.context.view_layer
        self.prev = vl.objects.active
        self.hv, self.hh = self.o.hide_viewport, self.o.hide_get()
        self.o.hide_viewport = False
        self.o.hide_set(False)
        vl.objects.active = self.o
        bpy.ops.object.mode_set(mode="EDIT")
        return self

    def __exit__(self, *exc):
        bpy.ops.object.mode_set(mode="OBJECT")
        self.o.hide_set(self.hh)
        self.o.hide_viewport = self.hv
        self.context.view_layer.objects.active = self.prev
        return False


def _fcurves(action):
    out = {}
    colls = []
    if hasattr(action, "fcurves"):
        colls.append(action.fcurves)
    for layer in getattr(action, "layers", ()):
        for strip in layer.strips:
            for cb in getattr(strip, "channelbags", ()):
                colls.append(cb.fcurves)
    for c in colls:
        for fc in c:
            out[(fc.data_path, fc.array_index)] = fc
    return out


def skinned_bone_names(arm_obj, scene_objs):
    names = set()
    bones = {b.name for b in arm_obj.data.bones}
    for o in scene_objs:
        if o.type != "MESH":
            continue
        if not any(m.type == "ARMATURE" and m.object == arm_obj for m in o.modifiers) and o.parent != arm_obj:
            continue
        gi = {vg.index: vg.name for vg in o.vertex_groups if vg.name in bones}
        for v in o.data.vertices:
            for g in v.groups:
                if g.weight > 0.0 and g.group in gi:
                    names.add(gi[g.group])
    return names


def _rebase(context, arm_obj, targets):
    """targets: {bone name: 4x4 armature-space matrix_local}. World poses at
    every keyed frame are preserved by re-baking pose-bone channels."""
    sc = context.scene
    act = arm_obj.animation_data.action if arm_obj.animation_data else None
    fcs = _fcurves(act) if act else {}
    frames = sorted({kp.co[0] for fc in fcs.values() for kp in fc.keyframe_points})
    if not frames:
        frames = [float(sc.frame_current)]
    keep_frame = sc.frame_current
    world = {}
    for f in frames:
        sc.frame_set(int(round(f)))
        context.view_layer.update()
        world[f] = {pb.name: pb.matrix.copy() for pb in arm_obj.pose.bones}
    # move rest bones
    with edit_mode(context, arm_obj):
        for eb in arm_obj.data.edit_bones:
            eb.use_connect = False
        for name, M in targets.items():
            arm_obj.data.edit_bones[name].matrix = M
    # re-bake basis transforms
    def basis_of(pb, f):
        W = world[f][pb.name]
        if pb.parent:
            rel = pb.parent.bone.matrix_local.inverted() @ pb.bone.matrix_local
            return rel.inverted() @ world[f][pb.parent.name].inverted() @ W
        return pb.bone.matrix_local.inverted() @ W

    import numpy as np

    farr = np.array(frames, dtype=np.float64)
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
        f0 = frames[0]
        has = any(k in fcs for k in (
            ('pose.bones["%s"].location' % pb.name, 0),
            ('pose.bones["%s"].rotation_quaternion' % pb.name, 0)))
        if not has:
            pb.matrix_basis = basis_of(pb, f0)
            continue
        cols = {"location": [], "rotation_quaternion": [], "scale": []}
        prevq = None
        for f in frames:
            loc, q, sca = basis_of(pb, f).decompose()
            if prevq is not None:
                q.make_compatible(prevq)
            prevq = Quaternion(q)
            cols["location"].append(tuple(loc))
            cols["rotation_quaternion"].append(tuple(q))
            cols["scale"].append(tuple(sca))
        for path, rows in cols.items():
            arr = np.array(rows, dtype=np.float64)
            dp = 'pose.bones["%s"].%s' % (pb.name, path)
            for i in range(arr.shape[1]):
                fc = fcs.get((dp, i))
                if fc is None:
                    continue
                kps = fc.keyframe_points
                n = len(kps)
                if not n:
                    continue
                buf = np.empty(2 * n, dtype=np.float32)
                kps.foreach_get("co", buf)
                idx = np.searchsorted(farr, buf[0::2].astype(np.float64) - 1e-6)
                idx = np.clip(idx, 0, len(farr) - 1)
                vals = arr[idx, i].astype(np.float32)
                buf[1::2] = vals
                kps.foreach_set("co", buf)
                for h in ("handle_left", "handle_right"):
                    hb = np.empty(2 * n, dtype=np.float32)
                    kps.foreach_get(h, hb)
                    hb[1::2] = vals
                    kps.foreach_set(h, hb)
    for fc in fcs.values():
        fc.update()
    sc.frame_set(keep_frame)
    context.view_layer.update()


def _dump(d):
    return json.dumps({k: [list(r) for r in m] for k, m in d.items()})


def _load(s):
    return {k: Matrix(v) for k, v in json.loads(s).items()}


def apply_frame1_rest(context, arm_obj, scene_objs):
    if arm_obj.animation_data is None or arm_obj.animation_data.action is None:
        return False
    skinned = skinned_bone_names(arm_obj, scene_objs)
    act = arm_obj.animation_data.action
    frames = sorted({kp.co[0] for fc in _fcurves(act).values() for kp in fc.keyframe_points})
    if not frames:
        return False
    sc = context.scene
    keep = sc.frame_current
    sc.frame_set(int(round(frames[0])))
    context.view_layer.update()
    orig, tgt = {}, {}
    for pb in arm_obj.pose.bones:
        if pb.name in skinned:
            continue
        m = pb.matrix.copy()
        loc, rot, _s = m.decompose()
        orig[pb.name] = pb.bone.matrix_local.copy()
        tgt[pb.name] = Matrix.Translation(loc) @ rot.to_matrix().to_4x4()
    sc.frame_set(keep)
    if not tgt:
        return False
    _rebase(context, arm_obj, tgt)
    arm_obj[K_ORIG] = _dump(orig)
    arm_obj[K_F1] = _dump({n: arm_obj.data.bones[n].matrix_local.copy() for n in tgt})
    return True


def restore_original_rest(context, arm_obj):
    """Undo apply_frame1_rest (used by the exporter). Returns True if undone."""
    if K_ORIG not in arm_obj:
        return False
    _rebase(context, arm_obj, _load(arm_obj[K_ORIG]))
    return True


def reapply_frame1_rest(context, arm_obj):
    if K_F1 not in arm_obj:
        return False
    _rebase(context, arm_obj, _load(arm_obj[K_F1]))
    return True


MIRROR_FLAG = "_bugsnax_mirrored"
_R = Matrix.Identity(4)
_R[0][0] = -1.0
_G = Matrix.Rotation(math.pi, 4, "Z")


def _flip_x_fcurves(action):
    import numpy as np

    colls = []
    if hasattr(action, "fcurves"):
        colls.append(action.fcurves)
    for layer in getattr(action, "layers", ()):
        for strip in layer.strips:
            for cb in getattr(strip, "channelbags", ()):
                colls.append(cb.fcurves)
    for coll in colls:
        for fc in coll:
            leaf = fc.data_path.rsplit(".", 1)[-1]
            if not ((leaf == "location" and fc.array_index == 0) or
                    (leaf == "rotation_quaternion" and fc.array_index in (2, 3))):
                continue
            kps = fc.keyframe_points
            n = len(kps)
            if not n:
                continue
            buf = np.empty(2 * n, dtype=np.float32)
            for attr in ("co", "handle_left", "handle_right"):
                kps.foreach_get(attr, buf)
                buf[1::2] *= -1.0
                kps.foreach_set(attr, buf)
            fc.update()


def _reflect(context, arms, meshes, actions):
    # meshes: reflect vertex data (and re-wind faces) in world X
    seen = set()
    for o in meshes:
        me = o.data
        if me.as_pointer() in seen:
            continue
        seen.add(me.as_pointer())
        W = o.matrix_world.copy()
        M = W.inverted_safe() @ _R @ W
        had_custom = me.has_custom_normals
        old_n = None
        if had_custom:
            cn = me.corner_normals
            old_n = [
                {me.loops[li].vertex_index: Vector(cn[li].vector)
                 for li in range(p.loop_start, p.loop_start + p.loop_total)}
                for p in me.polygons
            ]
        me.transform(M)
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
        bm.to_mesh(me)
        bm.free()
        if had_custom:
            new = [None] * len(me.loops)
            for p in me.polygons:
                d = old_n[p.index]
                for li in range(p.loop_start, p.loop_start + p.loop_total):
                    v = d[me.loops[li].vertex_index]
                    new[li] = (-v.x, v.y, v.z)
            me.normals_split_custom_set(new)
        me.update()
    # armatures: edit bones head/tail/roll
    for o in arms:
        if o.data.as_pointer() in seen:
            continue
        seen.add(o.data.as_pointer())
        with edit_mode(context, o):
            tgt = {}
            for eb in o.data.edit_bones:
                h, t = eb.head, eb.tail
                tgt[eb.name] = (Vector((-h.x, h.y, h.z)), Vector((-t.x, t.y, t.z)), -eb.roll)
            for eb in o.data.edit_bones:
                h, t, r = tgt[eb.name]
                eb.head, eb.tail, eb.roll = h, t, r
        for pb in o.pose.bones:
            pb.matrix_basis = _R @ pb.matrix_basis.copy() @ _R
    for a in actions:
        _flip_x_fcurves(a)


def _targets(objs):
    arms = [o for o in objs if o.type == "ARMATURE"]
    meshes = [o for o in objs if o.type == "MESH"]
    return arms, meshes


def _actions_of(arms, extra):
    acts = []
    def add(a):
        if a is not None and a not in acts:
            acts.append(a)
    for o in arms:
        ad = o.animation_data
        if ad:
            add(ad.action)
            for tr in ad.nla_tracks:
                for st in tr.strips:
                    add(st.action)
    for a in extra or ():
        add(a)
    return acts


def mirror_scene(context, objs, actions=None):
    objs = [o for o in objs if not o.get(MIRROR_FLAG)]
    arms, meshes = _targets(objs)
    _reflect(context, arms, meshes, _actions_of(arms, actions))
    for o in objs:
        if o.parent is None or o.parent not in objs:
            o.matrix_world = _G @ o.matrix_world
    for o in objs:
        o[MIRROR_FLAG] = True
    context.view_layer.update()


def unmirror_scene(context, objs, actions=None):
    objs = [o for o in objs if o.get(MIRROR_FLAG)]
    if not objs:
        return []
    for o in objs:
        if o.parent is None or o.parent not in objs:
            o.matrix_world = _G.inverted() @ o.matrix_world
    context.view_layer.update()
    arms, meshes = _targets(objs)
    _reflect(context, arms, meshes, _actions_of(arms, actions))
    for o in objs:
        del o[MIRROR_FLAG]
    context.view_layer.update()
    return objs


def _write_keyframe_points(fc, pts):
    """Write pts [(frame, value), ...] onto an empty fcurve as linear keys.

    Deliberately NOT: fc.keyframe_points.add(n) followed by a per-point
    `kp.co = (fr, v)` loop. Every point .add() creates starts at the
    default co=(0, 0); Blender can re-sort keyframe_points by frame as
    soon as ANY point's .co changes, which invalidates the index
    correspondence between `pts` and `fc.keyframe_points[-len(pts):]`
    partway through the loop. In practice this corrupted exactly the
    first one or two points of location curves (confirmed: a full
    offline replay of the TRS-to-matrix-basis pipeline against a real
    xcache file reproduced every value correctly starting at the second
    keyframe, while the first was replaced by extra, wrong entries) -
    everything after the first couple of points was unaffected, which
    is the signature of this exact pitfall. foreach_set writes every
    point's co/interpolation in one shot, with no partial-write window
    for Blender to reorder anything.
    """
    n = len(pts)
    flat = [0.0] * (2 * n)
    flat[0::2] = [p[0] for p in pts]
    flat[1::2] = [p[1] for p in pts]
    fc.keyframe_points.add(n)
    fc.keyframe_points.foreach_set("co", flat)
    # 'LINEAR' interpolation enum value is 1 in every Blender 2.8+.
    fc.keyframe_points.foreach_set("interpolation", [1] * n)
    fc.update()


def _get_or_create_fcurve(action, anim_data, data_path, index, group_name, datablock=None):
    # Blender 4.4 introduced layered Actions (layers/strips/slots/
    # channelbags) and, from the same release, Action.fcurve_ensure_for_
    # datablock() as the engine-maintained "find or create" call for
    # exactly this job: given the animated datablock (our armature
    # object) plus a data path and array index, it creates whatever
    # layer/strip/slot/channelbag is missing and returns the right
    # F-Curve. An earlier version of this function hand-rolled that
    # lookup (manually picking a slot, then calling
    # bpy_extras.anim_utils.action_ensure_channelbag_for_slot) instead of
    # using this call - the layered-action internals shifted shape across
    # 4.4+ point releases, and that hand-rolled path could resolve to a
    # transient/alternate channelbag for the first couple of fcurves
    # created on a bone before settling down. That is the confirmed cause
    # of the stray/garbage leading keyframe seen on freshly-imported
    # location curves (e.g. Gingerbread's pupil bones getting one extra,
    # wrong leading point) - deferring to Blender's own helper removes
    # the failure mode entirely rather than patching around it.
    if hasattr(action, "fcurve_ensure_for_datablock") and datablock is not None:
        try:
            # group_name was added to this call's signature in Blender
            # 5.0 (previously just datablock/data_path/index).
            fc = action.fcurve_ensure_for_datablock(
                datablock, data_path, index=index, group_name=group_name
            )
        except TypeError:
            fc = action.fcurve_ensure_for_datablock(datablock, data_path, index=index)
        # Blender's new-fcurve extrapolation is a USER PREFERENCE (Edit >
        # Preferences > Animation), not a fixed default. If it's set to
        # anything other than Constant on the artist's machine, every
        # imported curve inherits it, and frame 0 - one frame before our
        # first real key at tick 1 - gets linearly extrapolated from the
        # slope between the first two keys instead of holding the first
        # key's value. Pin it to Constant unconditionally (found or
        # freshly created) so playback outside the keyed range always
        # holds, regardless of the user's prefs.
        fc.extrapolation = "CONSTANT"
        return fc

    if hasattr(action, "fcurves"):
        # Legacy (pre-4.4) Action API: Action.fcurves is directly
        # readable/writable, with no slot/layer concept.
        fc = action.fcurves.find(data_path, index=index)
        if fc is None:
            fc = action.fcurves.new(data_path, index=index, action_group=group_name)
            fc.extrapolation = "CONSTANT"
        return fc

    # No fcurve_ensure_for_datablock (so pre-4.4) and no legacy .fcurves
    # either - shouldn't happen on any supported Blender version, but
    # fall back to the old hand-rolled channelbag lookup rather than
    # crashing outright.
    from bpy_extras import anim_utils

    slot = getattr(anim_data, "action_slot", None) if anim_data is not None else None
    if slot is None or slot not in list(action.slots):
        slot = (
            action.slots[0]
            if len(action.slots)
            else action.slots.new(id_type="OBJECT", name=action.name)
        )
    cb = anim_utils.action_ensure_channelbag_for_slot(action, slot)
    fc = cb.fcurves.find(data_path, index=index)
    if fc is None:
        fc = cb.fcurves.new(data_path, index=index, group_name=group_name)
        fc.extrapolation = "CONSTANT"
    return fc


def _decode_decl_data(decl_node, expected_vert_count):
    """Decode a DeclData node into per-vertex normals and UVs.

    DirectX's DeclData packs an arbitrary list of per-vertex elements
    (positions, normals, tangents, UVs, etc.) into a single DWORD
    stream, with a small element table at the start describing the
    layout. PZ / 3DS Max biped exports use this instead of separate
    MeshNormals and MeshTextureCoords blocks.

    Layout per the DirectX template:
        DWORD nElements;
        VertexElement Elements[nElements];   # 4 DWORDs each (Type, Method, Usage, UsageIndex)
        DWORD nDWords;
        DWORD data[nDWords];                 # raw stream, reinterpret as floats per the type table

    Element Type codes used here:
        1 = D3DDECLTYPE_FLOAT2 (2 floats)
        2 = D3DDECLTYPE_FLOAT3 (3 floats)
        3 = D3DDECLTYPE_FLOAT4 (4 floats)

    Element Usage codes used here:
        0 = POSITION   3 = NORMAL   5 = TEXCOORD   6 = TANGENT

    Returns (per_vert_normals, per_vert_uvs) where each is a list of
    tuples or None if not present in the layout. Returns None overall
    if the data is malformed.
    """
    import struct

    nums = decl_node.nums()
    if not nums:
        return None
    try:
        n_elements = int(nums[0])
        if n_elements <= 0 or n_elements > 32:
            return None
        # Element table: 4 ints per element
        if 1 + n_elements * 4 + 1 > len(nums):
            return None
        elements = []
        i = 1
        for _ in range(n_elements):
            t = int(nums[i])
            i += 1
            m = int(nums[i])
            i += 1
            u = int(nums[i])
            i += 1
            ui = int(nums[i])
            i += 1
            elements.append((t, m, u, ui))
        n_dwords = int(nums[i])
        i += 1
        if i + n_dwords > len(nums):
            return None
        # Reinterpret each DWORD's 32 bits as a float.
        floats = []
        for j in range(n_dwords):
            raw = int(nums[i + j]) & 0xFFFFFFFF
            floats.append(struct.unpack("<f", struct.pack("<I", raw))[0])

        # Compute per-vertex stride in floats and locate normal / UV
        # offsets within each vertex.
        type_floats = {1: 2, 2: 3, 3: 4}
        stride = 0
        norm_off = None
        uv_off = None
        for t, _m, u, _ui in elements:
            n_f = type_floats.get(t)
            if n_f is None:
                # Unknown / unsupported type — bail
                return None
            if u == 3 and norm_off is None and n_f == 3:
                norm_off = (stride, 3)
            elif u == 5 and uv_off is None and n_f >= 2:
                uv_off = (stride, 2)
            stride += n_f
        if stride == 0:
            return None
        if n_dwords % stride != 0:
            return None
        n_verts = n_dwords // stride
        if expected_vert_count and n_verts != expected_vert_count:
            # Layout doesn't match the mesh vertex count — refuse to
            # apply rather than risk corrupting unrelated data.
            return None

        per_vert_normals = None
        if norm_off is not None:
            off, count = norm_off
            per_vert_normals = []
            for v in range(n_verts):
                base = v * stride + off
                per_vert_normals.append(
                    (floats[base], floats[base + 1], floats[base + 2])
                )
        per_vert_uvs = None
        if uv_off is not None:
            off, _ = uv_off
            per_vert_uvs = []
            for v in range(n_verts):
                base = v * stride + off
                per_vert_uvs.append((floats[base], floats[base + 1]))
        return (per_vert_normals, per_vert_uvs)
    except Exception:
        return None


def _apply_custom_normals(me, loop_normals):
    # Length check is mandatory: passing a wrongly-sized list to
    # normals_split_custom_set causes Blender to read past the
    # mesh's loop buffer in C, producing undefined memory in the
    # custom-normal cache. The crash doesn't fire here — it fires
    # later, the next time the viewport or edit-mode toggle reads
    # those normals — and shows up as a segfault deep inside
    # bm_mesh_loops_calc_normals. Skip the call entirely on
    # mismatch; geometry-derived normals are correct enough.
    n_loops = len(me.loops)
    if len(loop_normals) != n_loops:
        # Make sure auto-smooth is off and any stale custom normals
        # are dropped, so geometry-derived shading takes over cleanly.
        _clear_custom_split_normals(me)
        return

    # Validate mesh structure before the C call. Queen.xcache has 3
    # degenerate source faces ([0,0,0], [2,0,0], [6434,6432,6432])
    # which we filter at parse time, but bmesh.ops.weld_verts can
    # also produce post-weld degeneracies (zero-area tris when two
    # verts of a triangle weld together). The C-side
    # normals_split_custom_set walks the loop topology and segfaults
    # when it hits a polygon with collapsed corners. me.validate()
    # detects and repairs these in pure-Python land before the call.
    try:
        if hasattr(me, "validate"):
            me.validate(verbose=False, clean_customdata=False)
    except Exception:
        pass
    # validate() can re-arrange or remove loops, invalidating our
    # loop_normals list. Re-check length.
    n_loops_post = len(me.loops)
    if n_loops_post != n_loops:
        _clear_custom_split_normals(me)
        return

    # Sanitise every normal: must be finite and unit-length. Bad
    # values (NaN, inf, near-zero, denormalised) survive the size
    # check but get baked into Blender's loop-normal cache as
    # garbage, then crash the C solver later when edit-mode toggles
    # or the viewport rebuilds the mesh. Replace anything suspect
    # with (0, 0, 1) — geometry will still shade reasonably.
    safe_normals = []
    for n in loop_normals:
        if n is None or len(n) != 3:
            safe_normals.append((0.0, 0.0, 1.0))
            continue
        nx, ny, nz = float(n[0]), float(n[1]), float(n[2])
        if not (math.isfinite(nx) and math.isfinite(ny) and math.isfinite(nz)):
            safe_normals.append((0.0, 0.0, 1.0))
            continue
        mag = (nx * nx + ny * ny + nz * nz) ** 0.5
        if mag < 1e-6:
            safe_normals.append((0.0, 0.0, 1.0))
            continue
        # Always renormalise — even mostly-unit normals can drift to
        # 0.9999 or 1.0001, and the C solver is strict.
        inv = 1.0 / mag
        safe_normals.append((nx * inv, ny * inv, nz * inv))

    # Clear any stale custom split normals BEFORE setting new ones.
    # If the mesh already has loop normals from a previous import
    # or modifier evaluation, they linger in a C-side cache that
    # `normals_split_custom_set` doesn't always overwrite cleanly.
    try:
        if hasattr(me, "free_normals_split"):
            me.free_normals_split()
    except Exception:
        pass

    if hasattr(me, "normals_split_custom_set"):
        # use_auto_smooth must be ON before normals_split_custom_set
        # is called — otherwise the data is stored but ignored by the
        # solver, and edit-mode toggle re-evaluates with stale data.
        if hasattr(me, "use_auto_smooth"):
            me.use_auto_smooth = True
        try:
            me.normals_split_custom_set(safe_normals)
        except Exception:
            # If even the sanitised set fails, drop custom normals
            # entirely. Smooth-shading from face normals is the
            # safe fallback.
            _clear_custom_split_normals(me)
            return
    else:
        attr = me.attributes.get("custom_normal")
        if attr is None:
            attr = me.attributes.new("custom_normal", "FLOAT_VECTOR", "CORNER")
        for i, n in enumerate(safe_normals):
            attr.data[i].vector = n


def _clear_custom_split_normals(me):
    """Remove any custom per-loop normals on the mesh and disable
    auto-smooth, so Blender renders using face-averaged normals (the
    standard "shade smooth" appearance)."""
    try:
        # Pre-4.x: there's an explicit "free custom split normals" call,
        # plus a use_auto_smooth toggle. Disabling auto-smooth makes the
        # poly use_smooth flag drive the result directly.
        if hasattr(me, "free_normals_split"):
            me.free_normals_split()
        if hasattr(me, "use_auto_smooth"):
            me.use_auto_smooth = False
    except Exception:
        pass
    try:
        # 4.1+: custom normals live in a CORNER FLOAT_VECTOR attribute
        # (or sometimes the mesh attribute "custom_normal"). Drop them
        # so geometry-derived normals win.
        attr = me.attributes.get("custom_normal")
        if attr is not None:
            me.attributes.remove(attr)
    except Exception:
        pass
    try:
        # Belt-and-braces: apply identity-ish normals via the split-normals
        # API to nuke any cached overrides Blender may have already
        # baked. Using me.calc_normals() / me.update() forces a recompute.
        if hasattr(me, "calc_normals"):
            me.calc_normals()
        me.update()
    except Exception:
        pass


class _ImportState:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        self.materials: dict = {}
        self.armature_obj: object = None
        self.ticks_per_second: float = 30.0
        self.tick_scale: float = 1.0  # multiplier from file ticks → Blender frames
        self.created_objects: list = []
        self._conv_mat = Matrix.Identity(4)
        self._always_hidden_bones: set = set()
        self._skel_root_names: set = set()
        self._bone_rebind: dict = {}
        # Per-mesh source-text passthroughs (filled in by import_x);
        # default to empty so non-import code paths don't crash.
        self._passthrough_decldata: dict = {}
        self._passthrough_xskinheader: dict = {}
        # Source xcache path — set when importing a .xcache file so the
        # exporter can splice the original binary mesh blocks on round-trip.
        self._source_xcache_path: str = ""
        # Blender collection that receives all objects from this import.
        # Set by import_x immediately after state construction.
        self._import_collection = None

    def parse_material(self, node, base_dir):
        name = node.name or "Material"
        # Per-import cache: if THIS import session already created a
        # material with this name (e.g. via a REF resolution earlier
        # in the same file), reuse it. We deliberately DON'T check
        # bpy.data.materials.get(name) here — that would reuse a
        # material from a PREVIOUS bulk-import iteration. Maya-exported
        # .x files all tend to name their materials "blinn1", "lambert1"
        # etc., so cross-file name collisions are the norm rather than
        # the exception. Reusing them would mean every file after the
        # first inherits the first file's textures.
        existing = self.materials.get(name)
        if existing:
            return existing
        # If a material with this name exists globally (e.g. from a
        # previous import in the same Blender session), let Blender
        # auto-suffix the new one to "blinn1.001". The shader graph
        # then gets THIS file's texture data, not the previous file's.
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True

        bsdf = next(
            (n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"),
            None,
        )
        out_node = next(
            (n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL"),
            None,
        )
        if bsdf is None:
            bsdf = mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
        if out_node is None:
            out_node = mat.node_tree.nodes.new("ShaderNodeOutputMaterial")

        if not any(
            lnk.from_node == bsdf and lnk.to_node == out_node
            for lnk in mat.node_tree.links
        ):
            mat.node_tree.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

        nums = node.nums()
        if len(nums) >= 4:
            r, g, b, a = nums[0], nums[1], nums[2], nums[3]
            bsdf.inputs["Base Color"].default_value = (r, g, b, a)

            mat["_x_face_color"] = (r, g, b, a)
        if len(nums) >= 5:
            shininess = nums[4]
            # The .x format pre-dates PBR.  Most exporters (Blender's old
            raw_roughness = max(
                0.0, min(1.0, 1.0 - math.log(max(shininess, 1e-6)) / math.log(128.0))
            )
            ROUGHNESS_FLOOR = 0.5
            roughness = ROUGHNESS_FLOOR + raw_roughness * (1.0 - ROUGHNESS_FLOOR)
            bsdf.inputs["Roughness"].default_value = roughness
            mat["_x_power"] = shininess
        if len(nums) >= 8:
            sr, sg, sb = nums[5], nums[6], nums[7]
            spec_val = (sr + sg + sb) / 3.0
            # Same rationale as above — the raw spec value in .x files is
            spec_val = min(spec_val, 0.2)
            spec_input = bsdf.inputs.get("Specular IOR Level") or bsdf.inputs.get(
                "Specular"
            )
            if spec_input:
                spec_input.default_value = spec_val
            mat["_x_specular"] = (sr, sg, sb)
        if len(nums) >= 11:
            mat["_x_emissive"] = (nums[8], nums[9], nums[10])

        # Stash the texture filename on the material *unconditionally*
        tex_node = node.child("TextureFileName") or node.child("TextureFilename")
        original_tex_name = None
        if tex_node:
            strs = tex_node.strings()
            if strs:
                original_tex_name = strs[0].replace("\\\\", "\\")
                mat["_x_texture_filename"] = original_tex_name

        # Fallback for xcache files that embed no texture paths (e.g. Queen.xcache):
        # derive candidate names from the material / asset name and let the directory
        # search below find a match.  We do NOT write these to _x_texture_filename
        # because they are guesses, not authoritative paths from the file.
        convention_tex_candidates = []
        if not original_tex_name and self.import_textures:
            mat_name = node.name or ""
            # e.g. "QueenMaterial1" -> "Queen", "QueenMaterial" -> "Queen"
            base = re.sub(r"Material\d*$", "", mat_name) or mat_name
            # Try common Bugsnax/Horsepower texture naming patterns:
            #   Queen.dds, Queen_D.dds, QueenMaterial1.dds, Queen_1_D.dds, …
            convention_tex_candidates = [
                f"{base}.dds",
                f"{base}_D.dds",
                f"{mat_name}.dds",
                f"{mat_name}_D.dds",
            ]
            # Extract material index suffix if present (e.g. "1" from "QueenMaterial1")
            idx_match = re.search(r"(\d+)$", mat_name)
            if idx_match:
                idx = idx_match.group(1)
                convention_tex_candidates += [
                    f"{base}_{idx}.dds",
                    f"{base}_{idx}_D.dds",
                ]

        if self.import_textures and (original_tex_name or convention_tex_candidates):
            # Build the primary search list from the explicit path (if any).
            search_paths = []
            full_path = None  # canonical "intended" path for placeholder
            if original_tex_name:
                tex_path = original_tex_name.replace("\\", os.sep).replace("/", os.sep)
                full_path = os.path.join(base_dir, tex_path)
                tex_basename = os.path.basename(tex_path)
                tex_subparts = tex_path.split(os.sep)

                # 1. Exact path from the file, anchored at base_dir
                search_paths.append(full_path)

                # 2. Progressively shorter tails of the engine path under
                #    base_dir (e.g. "Apple/Apple_D.dds", "Apple_D.dds")
                for cut in range(1, len(tex_subparts)):
                    search_paths.append(os.path.join(base_dir, *tex_subparts[cut:]))

                # 3. Common texture subfolders next to the xcache
                for sub in ("Textures", "textures", "Tex", "tex"):
                    search_paths.append(os.path.join(base_dir, sub, tex_basename))

                # 4. Walk up to 3 directory levels above base_dir
                ancestor = base_dir
                for _ in range(3):
                    parent = os.path.dirname(ancestor)
                    if not parent or parent == ancestor:
                        break
                    ancestor = parent
                    search_paths.append(os.path.join(ancestor, tex_path))
                    search_paths.append(os.path.join(ancestor, tex_basename))

                # 5. Cross-content search: sibling character/model folders and
                #    a depth-2 scan under any "Content" ancestor.  Handles the
                #    Bugsnax layout where textures live at
                #    Content/Models/Bugs/<CharName>/<CharName>_D.dds while the
                #    xcache is in Content/Characters/<CharName>/.
                search_paths.extend(
                    _build_cross_content_search_paths(tex_basename, base_dir)
                )

            # For each candidate location, also try alternate extensions.
            alt_exts = [
                ".png",
                ".jpg",
                ".jpeg",
                ".tga",
                ".dds",
                ".bmp",
                ".tif",
                ".tiff",
                ".webp",
            ]

            def _expand_candidates(p):
                yield p
                stem, _ext = os.path.splitext(p)
                for ext in alt_exts:
                    yield stem + ext

            # Per-session cache: original name -> resolved path (or None
            # for a confirmed miss). Avoids re-running the full search
            # fan-out for a texture already resolved this session.
            _resolve_cache = getattr(self, "_tex_resolve_cache", None)
            if _resolve_cache is None:
                _resolve_cache = self._tex_resolve_cache = {}
            _cache_key = original_tex_name or (
                convention_tex_candidates[0] if convention_tex_candidates else None
            )
            img = None
            if _cache_key is not None and _cache_key in _resolve_cache:
                _cached_path = _resolve_cache[_cache_key]
                if _cached_path:
                    try:
                        img = bpy.data.images.load(_cached_path, check_existing=True)
                    except Exception:
                        img = None
                if img is not None:
                    if not original_tex_name:
                        mat["_x_texture_filename"] = os.path.basename(_cached_path)
                    search_paths = []  # skip the fan-out below
            tried = set()
            for sp in search_paths:
                for candidate in _expand_candidates(sp):
                    if candidate in tried:
                        continue
                    tried.add(candidate)
                    if os.path.exists(candidate):
                        try:
                            img = bpy.data.images.load(candidate, check_existing=True)
                        except Exception:
                            img = None
                        if img is not None:
                            # Record the successfully resolved path so the
                            # exporter can round-trip it, and cache the
                            # resolution for this session.
                            if not original_tex_name:
                                mat["_x_texture_filename"] = os.path.basename(candidate)
                            if _cache_key is not None:
                                _resolve_cache[_cache_key] = candidate
                            break
                if img is not None:
                    break
            if img is None and _cache_key is not None and search_paths:
                # Remember the miss too, so bulk imports don't redo the
                # entire directory fan-out per material.
                _resolve_cache.setdefault(_cache_key, None)

            # Always create a TEX_IMAGE node and connect it to the BSDF so
            # the user can re-link manually if auto-search failed.
            if img is None and original_tex_name:
                # Only create a placeholder for explicitly-named textures —
                # convention guesses that don't exist shouldn't pollute the
                # image datablocks with junk 1×1 placeholders.
                if full_path is None:
                    full_path = os.path.join(base_dir, original_tex_name)
                try:
                    placeholder_name = os.path.basename(original_tex_name) or name
                    img = bpy.data.images.get(placeholder_name)
                    if img is None:
                        img = bpy.data.images.new(
                            placeholder_name,
                            width=1,
                            height=1,
                            alpha=False,
                        )
                    # Point the placeholder at the path we wanted —
                    try:
                        img.filepath = full_path
                        img.source = "FILE"
                    except Exception:
                        pass
                except Exception:
                    img = None

            if img is not None:
                tex_img_node = mat.node_tree.nodes.new("ShaderNodeTexImage")
                tex_img_node.image = img
                # Stash the original (engine-format) path on the
                tex_img_node["_x_texture_filename"] = original_tex_name
                try:
                    mat.node_tree.links.new(
                        tex_img_node.outputs["Color"],
                        bsdf.inputs["Base Color"],
                    )
                except Exception:
                    pass

                # Connect texture alpha → material Alpha when the
                # "Use Diffuse Alpha" option is on. Many Bugsnax
                # textures encode transparency in the diffuse alpha
                # channel (leaf cutouts, eye highlights, etc.) but MOST
                # are fully opaque (alpha == 1 everywhere).
                #
                # We must only switch a material into a transparent
                # blend mode when its texture genuinely contains
                # sub-1.0 alpha. Otherwise every textured material
                # becomes see-through. (The old code used 'HASHED' for
                # all of them — that happened to look fine on opaque
                # textures because nothing gets discarded at alpha==1,
                # but it made the genuinely-transparent ones grainy.
                # Switching everything to 'BLEND' instead made the
                # opaque ones transparent. The right answer is to detect
                # real transparency per-texture and only blend those,
                # using smooth BLEND so they aren't grainy.)
                if getattr(self, "use_diffuse_alpha", False):
                    try:
                        has_alpha = self._image_has_transparency(img)
                        if has_alpha:
                            mat.node_tree.links.new(
                                tex_img_node.outputs["Alpha"],
                                bsdf.inputs["Alpha"],
                            )
                            # Use 'CLIP' (alpha threshold), NOT 'BLEND'.
                            #
                            # These are cutout-style textures: mostly
                            # opaque, with specific transparent regions.
                            # BLEND composites the WHOLE surface through
                            # alpha — so any pixels whose alpha is a bit
                            # under 1.0 (and the mesh interior, via back
                            # faces) make the entire part look
                            # see-through. CLIP instead keeps every
                            # pixel at/above the threshold fully solid
                            # and only discards the genuinely
                            # transparent pixels below it. Result: only
                            # the specific transparent areas are
                            # transparent, the rest is solid, and there's
                            # no HASHED-style graininess.
                            mat.blend_method = "CLIP"
                            try:
                                # 0.5: alpha >= 0.5 stays solid, < 0.5 is
                                # cut out. Keeps near-opaque pixels solid.
                                mat.alpha_threshold = 0.5
                            except Exception:
                                pass
                            # show_transparent_back is a BLEND concept and
                            # made closed meshes look hollow; ensure it's
                            # off for the clip path.
                            try:
                                mat.show_transparent_back = False
                            except Exception:
                                pass
                        else:
                            # Opaque texture: leave the material opaque
                            # and do NOT wire alpha, so it renders solid.
                            try:
                                mat.blend_method = "OPAQUE"
                            except Exception:
                                pass
                    except Exception:
                        pass

        self.materials[name] = mat
        return mat

    def _image_has_transparency(self, img) -> bool:
        """Return True only if the image genuinely contains sub-1.0 alpha.

        Most Bugsnax diffuse textures are fully opaque (alpha == 1
        everywhere); only a handful carry real transparency. We must not
        blend the opaque ones or every textured surface goes see-through.

        Performance: NEVER index img.pixels element-by-element — each
        access is a separate Python→C call and is ruinously slow on big
        textures. We read the whole pixel buffer in one bulk call
        (foreach_get into a numpy/array buffer) and slice the alpha
        channel. Results are cached per image datablock so a texture
        reused across many materials is only inspected once.

        Cheapest checks first (no pixel read at all):
          1. None / 1×1 placeholder            → opaque
          2. No alpha channel (depth 8/24, <4 ch) → opaque
        Any error → assume opaque (safe default keeps material solid).
        """
        try:
            if img is None:
                return False

            # Per-image cache (keyed by datablock name) — same texture
            # across many materials is inspected only once.
            cache = getattr(self, "_alpha_cache", None)
            if cache is None:
                cache = self._alpha_cache = {}
            key = (img.name, tuple(img.size), getattr(img, "depth", 0))
            if key in cache:
                return cache[key]

            def _decide():
                if img.size[0] <= 1 and img.size[1] <= 1:
                    return False
                depth = getattr(img, "depth", 0)
                channels = getattr(img, "channels", 0)
                if depth in (8, 24) or (channels and channels < 4):
                    return False
                n = len(img.pixels)  # length read is cheap
                if n < 4 or channels < 4:
                    return False

                # Bulk-read the entire pixel buffer in ONE call.
                buf = None
                try:
                    import numpy as np

                    buf = np.empty(n, dtype=np.float32)
                    img.pixels.foreach_get(buf)
                    alpha = buf[3::channels]  # every channel-th value, offset 3
                    # Any meaningfully sub-1.0 alpha → real transparency.
                    return bool((alpha < 0.996).any())
                except Exception:
                    # Fallback without numpy: still ONE bulk copy via
                    # slicing img.pixels[:] (one C call), then a plain
                    # Python min over the alpha slice.
                    try:
                        flat = img.pixels[:]  # single bulk copy to a list
                        amin = 1.0
                        for a in flat[3::channels]:
                            if a < amin:
                                amin = a
                                if amin < 0.996:
                                    break
                        return amin < 0.996
                    except Exception:
                        return False

            result = _decide()
            cache[key] = result
            return result
        except Exception:
            return False

    def build_armature(self, frame_nodes, context, bind_poses, ftm_globals, conv_mat):
        self._conv_mat = conv_mat
        self._bind_poses = bind_poses  # stashed for _build_mesh LBS pre-transform

        use_ftm_rest = self.rest_pose_source == "FRAME_TRANSFORM"
        self._bone_rebind = {}

        # A Frame is a skeleton root if it isn't carrying a Mesh.
        # (Testing for "has Frame children" used to drop leaf bones
        # in flat-hierarchy skeletons.)
        skel_roots = [
            f for f in frame_nodes if not any(c.kind == "Mesh" for c in f.children)
        ]

        self._skel_root_names = {f.name for f in skel_roots}

        arm_data = bpy.data.armatures.new("Armature")
        arm_data.display_type = "STICK"
        arm_obj = bpy.data.objects.new("Armature", arm_data)
        self._import_collection.objects.link(arm_obj)
        self.armature_obj = arm_obj
        self.created_objects.append(arm_obj)
        arm_obj.matrix_world = Matrix.Identity(4)

        context.view_layer.objects.active = arm_obj
        bpy.ops.object.mode_set(mode="EDIT")

        bone_count = [0]
        fallback_count = [0]

        def add_bone(frame_node, parent_edit_bone):
            name = frame_node.name or "Bone"

            if use_ftm_rest:
                # FTM-rest path: bone.matrix_local = FTM_global. Anim
                # keys are absolute local TRS replacements for FTM.
                # `_bone_rebind` is a safety net for files where FTM
                # and SkinWeights bind disagree; identity when they
                # agree (the common case after the parser fix).
                #
                # When FTM and bind disagree (e.g. Watermelon's
                # BigFrontLeg / BigBackLeg Hip+Knee chain whose FTM
                # is an extended pose, or LidOpen blendshape bones
                # whose FTM has basis scale 0.001), placing both bone
                # and verts in FTM space keeps them aligned at rest.
                # The rebind transforms BIND-space verts to FTM-space
                # so they line up with the FTM-positioned bone. Mixing
                # the two (Knee at bind, Hip at FTM) breaks the chain.

                new_rest_bl = (
                    conv_mat @ ftm_globals[name] if name in ftm_globals else None
                )
                old_bind_bl = (
                    conv_mat @ bind_poses[name] if name in bind_poses else None
                )
                if new_rest_bl is None:
                    new_rest_bl = old_bind_bl
                if new_rest_bl is None:
                    rest_mat = Matrix.Identity(4)
                else:
                    rest_mat = new_rest_bl

                if old_bind_bl is not None and new_rest_bl is not old_bind_bl:
                    try:
                        self._bone_rebind[name] = new_rest_bl @ old_bind_bl.inverted()
                    except ValueError:
                        pass
                if name not in bind_poses:
                    fallback_count[0] += 1
            else:
                if name in bind_poses:
                    rest_mat = conv_mat @ bind_poses[name]
                elif name in ftm_globals:
                    rest_mat = conv_mat @ ftm_globals[name]
                    fallback_count[0] += 1
                else:
                    rest_mat = Matrix.Identity(4)

            eb = arm_data.edit_bones.new(name)
            if self.global_scale != 1.0:
                scaled = rest_mat.copy()
                scaled.translation *= self.global_scale
                rest_mat = scaled

            eb.matrix = rest_mat
            if (eb.tail - eb.head).length < 1e-4:
                eb.tail = eb.head + rest_mat.to_3x3() @ Vector((0, 0.1, 0))

            # Workaround for Blender's mat3_to_vec_roll singular branch.
            #
            # When the bone Y axis (head→tail) is very close to world ±Y,
            # Blender's vec_roll_to_mat3_normalized branches on
            # theta_alt = nor.x² + nor.z² > (2.5e-4)² = 6.25e-8. The
            # standard and singular branches produce matrices differing by
            # ~90° around bone-local Y. In symmetric models (Shishkabob)
            # the bones in a symmetric set can sit on opposite sides of the
            # threshold due to floating-point noise — one bone gets rotated
            # 90° relative to its siblings even though we passed in
            # numerically equivalent rest matrices.
            #
            # Workaround: read back eb.matrix; if Blender's stored X axis
            # differs from the target, search roll offsets of ±90/180/270°
            # for the one that reproduces the target X. Uses Blender's own
            # reconstruction in the search loop, so it's robust to whichever
            # branch fires.
            try:
                target_x = rest_mat.to_3x3().col[0].normalized()
                actual_x = eb.matrix.to_3x3().col[0].normalized()
                if actual_x.dot(target_x) < 0.99:
                    base_roll = eb.roll
                    best_diff = float("inf")
                    best_roll = base_roll
                    # Candidates are k * 90° for k in {-1, 0, 1, 2}; this
                    # covers all four distinct roll offsets modulo 2π.
                    for delta in (0.0, math.pi / 2, math.pi, -math.pi / 2):
                        eb.roll = base_roll + delta
                        diff = (
                            eb.matrix.to_3x3().col[0].normalized() - target_x
                        ).length
                        if diff < best_diff:
                            best_diff = diff
                            best_roll = base_roll + delta
                    eb.roll = best_roll
            except Exception:
                # Leave the bone as Blender stored it on failure.
                pass

            eb.use_connect = False
            if parent_edit_bone:
                eb.parent = parent_edit_bone

            bone_count[0] += 1

            for child in frame_node.children:
                if child.kind == "Frame":
                    add_bone(child, eb)

        for fn in skel_roots:
            add_bone(fn, None)

        bpy.ops.object.mode_set(mode="OBJECT")

    def import_frame_meshes(self, frame_node, context, parent_matrix=None):
        if parent_matrix is None:
            parent_matrix = Matrix.Identity(4)
        ftm = frame_node.child("FrameTransformMatrix")
        local_mat = _mat4_from_list(ftm.nums()) if ftm else Matrix.Identity(4)
        world_mat = parent_matrix @ local_mat
        for child in frame_node.children:
            if child.kind == "Mesh":
                # Per-mesh failures should not abort the entire import.
                # A skeleton-only result (or a partial set of meshes) is
                # more useful than nothing.
                try:
                    self._build_mesh(child, context, world_mat, frame_node.name)
                except Exception:
                    print(
                        f"[io_bugsnax] mesh '{child.name or frame_node.name}' "
                        f"build failed:"
                    )
                    traceback.print_exc()
            elif child.kind == "Frame":
                self.import_frame_meshes(child, context, world_mat)

    def _build_mesh(self, mesh_node, context, world_mat, frame_name):
        name_hint = mesh_node.name or frame_name or "Mesh"

        nums = mesh_node.nums()
        if not nums:
            return

        vcount = int(nums[0])
        verts = []
        idx = 1
        for _ in range(vcount):
            if idx + 3 > len(nums):
                break
            verts.append((nums[idx], nums[idx + 1], nums[idx + 2]))
            idx += 3

        if idx >= len(nums):
            return
        fcount = int(nums[idx])
        idx += 1
        faces = []
        for _ in range(fcount):
            if idx >= len(nums):
                break
            n = int(nums[idx])
            idx += 1
            face = [int(nums[idx + j]) for j in range(n)]
            idx += n
            faces.append(face)

        # Filter out degenerate faces: faces with fewer than 3 unique
        # vertex indices, or OOB indices. Queen.xcache has 3 such
        # faces (e.g. [0,0,0], [2,0,0]) that Blender's from_pydata
        # would silently keep as zero-area polygons. Later when
        # normals_split_custom_set is called the C-side reads through
        # those broken loops and segfaults. Tracking which source
        # face index each kept face came from lets us continue to
        # apply face-indexed metadata (MeshNormals per-face indices,
        # material per-face indices, face_to_submesh) without
        # off-by-one errors.
        _kept_face_src_idx = []  # post-filter idx -> source face idx
        _filtered_faces = []
        for fsi, face in enumerate(faces):
            if len(face) < 3:
                continue
            if len(set(face)) < 3:
                # Duplicate index within face — e.g. [0,0,0], [2,0,0].
                # Not a valid polygon.
                continue
            _filtered_faces.append(face)
            _kept_face_src_idx.append(fsi)
        faces = _filtered_faces

        me = bpy.data.meshes.new(name_hint)
        obj = bpy.data.objects.new(name_hint, me)
        self._import_collection.objects.link(obj)
        self.created_objects.append(obj)

        # Stash the original DeclData and XSkinMeshHeader source-text
        # blobs (if this file has them) so the exporter can re-emit the
        # exact original bytes on round-trip.  We index by the mesh
        # node's name in the source file.
        _src_mesh_name = mesh_node.name or ""
        if _src_mesh_name:
            decl_text = self._passthrough_decldata.get(_src_mesh_name)
            if decl_text:
                obj["_x_decldata"] = decl_text
            xs_text = self._passthrough_xskinheader.get(_src_mesh_name)
            if xs_text:
                obj["_x_xskinheader"] = xs_text
            # Record the original file's vertex count too: if the user
            # later edits the mesh and the count changes, the exporter
            # will know the stashed DeclData no longer applies.
            obj["_x_orig_vert_count"] = vcount
            # Stash the original mesh name so the exporter can look it up.
            obj["_x_mesh_name"] = _src_mesh_name
        # Stash the wrapping Frame's name too. In .x text format the
        # Maya export convention is to nest the Mesh inside a Frame
        # where the Frame is named e.g. "WatermelonGeo3" and the
        # Mesh inside is named "WatermelonGeo3Shape". On round-trip
        # the exporter needs both names: Frame name for the outer
        # wrapper, Mesh name for the inner block. Without this stash
        # the exporter falls back to the Blender object name (which
        # the importer set to the Mesh name) and the round-trip
        # produces a Frame named "WatermelonGeo3Shape" instead of
        # the original "WatermelonGeo3".
        if frame_name and frame_name != _src_mesh_name:
            obj["_x_frame_name"] = frame_name

        # Store the source filepath for xcache round-trip.
        if hasattr(self, "_source_xcache_path") and self._source_xcache_path:
            obj["_x_source_xcache"] = self._source_xcache_path
            # Track sub-mesh order within this source xcache so the
            # exporter can emit per-mesh SkinWeights chunks in the
            # original order with correct chunk-index trailers. Counter
            # lives on the importer state, reset per import.
            if not hasattr(self, "_submesh_counter"):
                self._submesh_counter = 0
            obj["_x_submesh_idx"] = self._submesh_counter
            self._submesh_counter += 1

        # If this mesh came from a multi-material .x split (parser-level
        # _split_x_mesh_by_material post-process), stash the split-group
        # provenance. The .x exporter uses these to re-merge the split
        # objects back into a single Mesh node with a multi-material
        # MeshMaterialList — matching the original .x file structure.
        # `split_source_mesh` is the name of the ORIGINAL pre-split
        # mesh (e.g. 'BoatGeoLowShape'). `split_group_idx` is this
        # object's position in the split (0 = first material's faces).
        node_meta = getattr(mesh_node, "meta", None)
        if node_meta and "split_source_mesh" in node_meta:
            obj["_x_split_source_mesh"] = node_meta["split_source_mesh"]
            obj["_x_split_group_idx"] = node_meta["split_group_idx"]
            obj["_x_split_group_total"] = node_meta["split_group_total"]

        M = self._conv_mat
        s = self.global_scale
        if M != Matrix.Identity(4) or s != 1.0:
            verts = [((M @ Vector(v)) * s).to_tuple() for v in verts]
        me.from_pydata(verts, [], faces)
        me.update()
        # Snapshot of source vert positions — used later as the weld
        # key, BEFORE any rebinding micro-displaces them. Without this
        # snapshot, bone-rebind moves verts at the same source XYZ
        # apart by ~1e-6, and the rounded-position weld key no longer
        # groups them.
        _source_positions = list(verts)

        _pending_loop_normals = None
        _pending_per_vi_normal = None
        normals_node = mesh_node.child("MeshNormals")
        if self.import_normals and normals_node:
            norms = normals_node.nums()
            if norms:
                ncount = int(norms[0])
                normals_list = []
                ni = 1
                conv_rot = self._conv_mat.to_3x3()
                for _ in range(ncount):
                    if ni + 3 > len(norms):
                        break
                    n_raw = Vector((norms[ni], norms[ni + 1], norms[ni + 2]))
                    normals_list.append((conv_rot @ n_raw).normalized().to_tuple())
                    ni += 3

                if ni < len(norms):
                    ni += 1

                # Build a per-(pre-vert, per-corner) normal table that
                # survives the weld. After weld we re-walk me.polygons
                # and look up the normal by the surviving vert's index.
                # NOTE: the file's face-normal-index block is sized to
                # the SOURCE face count (incl. degenerates). We pre-
                # parse all of it into a source-indexed array, then
                # extract entries for the post-filter face order via
                # _kept_face_src_idx so face_norm_indices stays
                # aligned with `faces`.
                _source_face_norm_indices = []
                _src_ni = ni
                for _fsi in range(fcount):
                    if _src_ni >= len(norms):
                        _source_face_norm_indices.append([])
                        continue
                    _src_cc = int(norms[_src_ni])
                    _src_ni += 1
                    _src_idxs = [
                        int(norms[_src_ni + k]) if _src_ni + k < len(norms) else 0
                        for k in range(_src_cc)
                    ]
                    _src_ni += _src_cc
                    _source_face_norm_indices.append(_src_idxs)
                ni = _src_ni
                face_norm_indices = [
                    _source_face_norm_indices[fsi] for fsi in _kept_face_src_idx
                ]
                # Pad missing entries with [0]*cc so downstream loops
                # don't crash on short lists.
                for k, face in enumerate(faces):
                    if len(face_norm_indices[k]) < len(face):
                        face_norm_indices[k] = list(face_norm_indices[k]) + [0] * (
                            len(face) - len(face_norm_indices[k])
                        )

                # Per-pre-vi normal lookup: average all the corner
                # normals that referenced this pre-vi. (For most verts
                # the corner normals are identical anyway; this just
                # picks something reasonable when they differ.)
                pre_vi_normal: dict = {}
                for face_idx, face in enumerate(faces):
                    for corner_idx, pre_vi in enumerate(face):
                        if corner_idx >= len(face_norm_indices[face_idx]):
                            continue
                        ni_val = face_norm_indices[face_idx][corner_idx]
                        if ni_val < len(normals_list):
                            pre_vi_normal.setdefault(pre_vi, normals_list[ni_val])
                _pending_per_vi_normal = pre_vi_normal
                # Keep the pre-weld loop_normals build for the
                # no-weld path (no armature). The post-weld path
                # rebuilds from _pending_per_vi_normal instead.
                loop_normals = []
                for poly, norm_idxs in zip(me.polygons, face_norm_indices):
                    for corner, _ in enumerate(poly.loop_indices):
                        ni_val = norm_idxs[corner] if corner < len(norm_idxs) else 0
                        loop_normals.append(
                            normals_list[ni_val]
                            if ni_val < len(normals_list)
                            else (0.0, 0.0, 1.0)
                        )
                _pending_loop_normals = loop_normals

        uv_node = mesh_node.child("MeshTextureCoords")
        if self.import_uvs and uv_node:
            uvnums = uv_node.nums()
            uvcount = int(uvnums[0]) if uvnums else 0
            # Per Microsoft Learn MeshTextureCoords spec, nTextureCoords
            # MUST equal nVertices. Log a warning if they disagree,
            # then proceed with the smaller of the two to avoid
            # out-of-range UVs.
            uvs = []
            ui = 1
            for _ in range(uvcount):
                if ui + 2 > len(uvnums):
                    break
                uvs.append((uvnums[ui], 1.0 - uvnums[ui + 1]))
                ui += 2
            uv_layer = me.uv_layers.new(name="UVMap")
            try:
                _n_loops = len(me.loops)
                _lvis = [0] * _n_loops
                me.loops.foreach_get("vertex_index", _lvis)
                _flat = [0.0] * (_n_loops * 2)
                _n_uv = len(uvs)
                for _li, _vi in enumerate(_lvis):
                    if _vi < _n_uv:
                        _flat[_li * 2] = uvs[_vi][0]
                        _flat[_li * 2 + 1] = uvs[_vi][1]
                uv_layer.data.foreach_set("uv", _flat)
            except Exception:
                for poly in me.polygons:
                    for loop_idx in poly.loop_indices:
                        vi = me.loops[loop_idx].vertex_index
                        if vi < len(uvs):
                            uv_layer.data[loop_idx].uv = uvs[vi]

        # PZ / 3DS Max biped exports often skip MeshNormals and
        # MeshTextureCoords entirely, packing per-vertex normals,
        # tangents, and UVs into a DeclData block instead. If we have a
        # DeclData node and didn't already get normals/UVs from the
        # standard blocks, decode it.
        decl_node = mesh_node.child("DeclData")
        if decl_node is not None and (
            (_pending_loop_normals is None and self.import_normals)
            or (not me.uv_layers and self.import_uvs)
        ):
            decoded = _decode_decl_data(decl_node, vcount)
            if decoded is not None:
                per_vert_normals, per_vert_uvs = decoded
                if (
                    per_vert_normals is not None
                    and self.import_normals
                    and _pending_loop_normals is None
                ):
                    conv_rot = self._conv_mat.to_3x3()
                    converted = [
                        (conv_rot @ Vector(n)).normalized().to_tuple()
                        for n in per_vert_normals
                    ]
                    loop_normals = []
                    for poly in me.polygons:
                        for loop_idx in poly.loop_indices:
                            vi = me.loops[loop_idx].vertex_index
                            if vi < len(converted):
                                loop_normals.append(converted[vi])
                            else:
                                loop_normals.append((0.0, 0.0, 1.0))
                    _pending_loop_normals = loop_normals
                if per_vert_uvs is not None and self.import_uvs and not me.uv_layers:
                    uv_layer = me.uv_layers.new(name="UVMap")
                    for poly in me.polygons:
                        for loop_idx in poly.loop_indices:
                            vi = me.loops[loop_idx].vertex_index
                            if vi < len(per_vert_uvs):
                                u, v = per_vert_uvs[vi]
                                uv_layer.data[loop_idx].uv = (u, 1.0 - v)

        mat_list_node = mesh_node.child("MeshMaterialList")
        if self.import_materials and mat_list_node:
            mat_nums = mat_list_node.nums()
            if mat_nums:
                face_mat_count = int(mat_nums[1]) if len(mat_nums) > 1 else 0
                # Per Microsoft Learn MeshMaterialList spec, nFaceIndexes
                # MUST equal the parent mesh's nFaces. Log a warning if
                # they disagree, then clamp to avoid mis-assigning
                # materials to non-existent faces.
                face_mat_indices = [
                    int(mat_nums[2 + i])
                    for i in range(min(face_mat_count, fcount))
                    if 2 + i < len(mat_nums)
                ]

                # If degenerate faces were filtered before from_pydata,
                # the surviving mesh polygons no longer match the
                # source face order 1:1. Re-extract the per-face
                # material indices in the surviving-face order.
                if len(_kept_face_src_idx) != fcount:
                    face_mat_indices = [
                        face_mat_indices[fsi] if fsi < len(face_mat_indices) else 0
                        for fsi in _kept_face_src_idx
                    ]

                inline_mats = []
                for child in mat_list_node.children:
                    if child.kind == "Material":
                        inline_mats.append(self.parse_material(child, self.base_dir))

                ref_mats = []
                for child in mat_list_node.children:
                    if child.kind == "REF":
                        ref_name = next(
                            (v for t, v in child.values if t == "WORD"), None
                        )
                        if ref_name and ref_name in self.materials:
                            ref_mats.append(self.materials[ref_name])

                source = inline_mats or ref_mats or list(self.materials.values())
                seen, used_mats = set(), []
                for m in source:
                    if m.name not in seen:
                        seen.add(m.name)
                        used_mats.append(m)

                for m in used_mats:
                    me.materials.append(m)
                for i, poly in enumerate(me.polygons):
                    if i < len(face_mat_indices):
                        poly.material_index = face_mat_indices[i]

        if self.import_weights and self.armature_obj:
            sw_nodes = mesh_node.children_of("SkinWeights")

            pre_weld_skin = []
            placeholder_bones = []  # Bones with SkinWeights but n=0
            for sw in sw_nodes:
                bone_name = next((v for t, v in sw.values if t == "STR"), None)
                if bone_name is None:
                    bone_name = next((v for t, v in sw.values if t == "WORD"), None)
                sw_nums = sw.nums()
                if not bone_name:
                    continue
                if not sw_nums:
                    continue
                influence_count = int(sw_nums[0])
                # Empty SkinWeights placeholders: bone is declared as
                # part of the mesh's skin set but has zero painted
                # weights. These exist in some files (e.g. Watermelon's
                # BigFrontLeg / BigBackLeg Hip bones) to keep the
                # XSkinMeshHeader bone count consistent with the
                # engine's expectations. Track them so we can create
                # an empty vertex group later, which preserves the
                # placeholder for round-trip export.
                if influence_count == 0:
                    placeholder_bones.append(bone_name)
                    continue
                # Guard against truncated data: require enough values
                # for indices + weights + (offset matrix). Without this,
                # files with a corrupted influence_count would IndexError
                # and abort the whole import.
                needed = 1 + influence_count * 2
                if len(sw_nums) < needed:
                    influence_count = max(0, (len(sw_nums) - 1) // 2)
                    if influence_count == 0:
                        placeholder_bones.append(bone_name)
                        continue
                indices = [int(sw_nums[1 + i]) for i in range(influence_count)]
                weights = [
                    sw_nums[1 + influence_count + i] for i in range(influence_count)
                ]
                pre_weld_skin.append((bone_name, list(zip(indices, weights))))

            obj.matrix_world = Matrix.Identity(4)
            obj.parent = self.armature_obj

            # A chunk with no NONZERO skin weights is static geometry —
            # (empty placeholder SkinWeights blocks don't count: the
            # parser regenerates one per bone from the bone list, so
            # every unrigged chunk carries a full set of them) —
            # a prop that was object-parented in the source scene rather
            # than rigged, so the exporter had no vertex groups to write
            # and the file legitimately contains none.
            #
            # Such a chunk must keep the position its vertices already
            # encode. Giving it an armature modifier does the opposite:
            # with no vertex groups to drive it, _assign_fallback_weights
            # binds every vert 100% to the SKELETON ROOT, and since the
            # importer sets the scene to the animation's first frame, the
            # prop is immediately swung by the root's pose delta —
            # measured on the Bacon export, props sitting 1.6 units from
            # their local bone were being dragged by a root 13.9 units
            # away. Nothing in the file asks for that binding; it is
            # invented here. So: no modifier, no vertex groups, no
            # fallback. Object-parenting to the armature keeps the prop
            # travelling with the model as a whole while its geometry
            # stays exactly where the file puts it.
            if not pre_weld_skin:
                # Preserve the file's empty-SkinWeights placeholders as
                # empty vertex groups (round-trip fidelity) — they carry
                # no weights, so they bind nothing.
                for bone_name in placeholder_bones:
                    if bone_name not in obj.vertex_groups:
                        obj.vertex_groups.new(name=bone_name)
                for poly in obj.data.polygons:
                    poly.use_smooth = True
                obj.data.update()
                if getattr(self, "smooth_shade_from_faces", False):
                    _clear_custom_split_normals(obj.data)
                elif _pending_loop_normals is not None:
                    _apply_custom_normals(obj.data, _pending_loop_normals)
                    if self.infer_sharps:
                        self._infer_sharps_from_normal_list(
                            obj.data, _pending_loop_normals
                        )
                return

            arm_mod = obj.modifiers.new("Armature", "ARMATURE")
            arm_mod.object = self.armature_obj
            arm_mod.use_vertex_groups = True

            # Linear blend skinning, matching both Blender's default and
            # what the engine does. This was hardcoded True, which switches
            # Blender to DUAL QUATERNION skinning — a different deformation
            # algorithm. It is invisible to any file-level comparison
            # (weights, joints and bind matrices all round-trip exactly, and
            # evaluating them with LBS gives identical results), but in the
            # viewport it bulges the posed mesh outward in every direction:
            # measured on the Bacon strip at frame 1, the posed bounds grew
            # by up to 0.078 units on every axis except X, which was enough
            # to swallow static props sitting just off the surface.
            arm_mod.use_deform_preserve_volume = False

            do_weld = getattr(self, "weld_duplicate_verts", False)

            if do_weld:
                # Optional: weld duplicate-position verts so bone-deformation
                # boundaries don't visibly separate when animated (the xcache
                # stores UV/normal seams + skin-set boundaries as separate
                # verts at the same XYZ). OFF by default — only matters when
                # animating, and weld blends weights that approximate skin
                # boundaries rather than preserving the file's exact authoring.
                self._weld_and_assign_skin(
                    obj,
                    me,
                    pre_weld_skin,
                    _source_positions,
                    _pending_per_vi_normal,
                    _pending_loop_normals,
                )
            else:
                # Default: no weld. Assign skin weights per-vert directly,
                # exactly as authored. Per-loop normals from MeshNormals
                # get applied later by the unwelded-shading path below.
                self._assign_skin_no_weld(obj, pre_weld_skin)

            # Create empty vertex groups for placeholder bones. These
            # are bones declared as part of the skin set in the source
            # file but with zero painted weights (e.g. Watermelon's
            # BigFrontLeg/BigBackLeg Hip bones). Creating an empty VG
            # preserves the placeholder so a subsequent export emits
            # the same empty SkinWeights block, keeping the XSkinMesh
            # Header bone count consistent on round-trip.
            for bone_name in placeholder_bones:
                if bone_name not in obj.vertex_groups:
                    obj.vertex_groups.new(name=bone_name)

            # Apply vertex-position rebind AFTER weight assignment:
            # rebind uses pre-weld source positions for the key, while
            # pos_to_post_vis uses actual mesh positions. Running rebind
            # first puts them in different spaces → empty pre_to_post map
            # → all verts fall back to ROOT weight → mesh looks unweighted.
            if self._bone_rebind:
                vert_accum = [None] * len(me.vertices)
                vert_weight_sum = [0.0] * len(me.vertices)
                for bone_name, influences in pre_weld_skin:
                    rebind = self._bone_rebind.get(bone_name)
                    if rebind is None:
                        continue
                    for vi, w in influences:
                        if vi >= len(vert_accum):
                            continue
                        contrib = rebind * w
                        if vert_accum[vi] is None:
                            vert_accum[vi] = contrib
                        else:
                            vert_accum[vi] += contrib
                        vert_weight_sum[vi] += w
                for vi, accum in enumerate(vert_accum):
                    if accum is None or vert_weight_sum[vi] <= 0.0:
                        continue
                    v_old = me.vertices[vi].co
                    v_h = Vector((v_old.x, v_old.y, v_old.z, 1.0))
                    v_new = accum @ v_h
                    ws = vert_weight_sum[vi]
                    me.vertices[vi].co = Vector(
                        (v_new.x / ws, v_new.y / ws, v_new.z / ws)
                    )
                me.update()

            for poly in obj.data.polygons:
                poly.use_smooth = True
            obj.data.update()
            if getattr(self, "smooth_shade_from_faces", False):
                _clear_custom_split_normals(obj.data)
            elif _pending_loop_normals is not None and not do_weld:
                # Unwelded path: pre-built _pending_loop_normals is
                # already sized to match the mesh's loop count (no
                # weld changed the geometry).
                _apply_custom_normals(obj.data, _pending_loop_normals)
                if self.infer_sharps:
                    self._infer_sharps_from_normal_list(obj.data, _pending_loop_normals)

        else:
            obj.matrix_world = Matrix.Identity(4)

            for poly in obj.data.polygons:
                poly.use_smooth = True
            obj.data.update()
            if getattr(self, "smooth_shade_from_faces", False):
                _clear_custom_split_normals(obj.data)
            elif _pending_loop_normals is not None:
                _apply_custom_normals(obj.data, _pending_loop_normals)
                if self.infer_sharps:
                    self._infer_sharps_from_normal_list(obj.data, _pending_loop_normals)

    def _assign_skin_no_weld(self, obj, pre_weld_skin):
        """Default path: assign skin weights per-vert, no welding.

        Each pre-vert keeps its exact file-authored bone weighting.
        Verts at the same XYZ position with different skin sets stay
        separate; the file's per-loop normals make this invisible at
        rest pose. The trade-off is that animation may show micro-
        gaps at skin-set boundaries, since duplicate-position verts
        weighted to different bones move with their respective bones.
        Acceptable for almost all viewing/editing tasks.
        """
        n_actual = len(obj.data.vertices)
        # Batch per-bone: build {bone -> {vi -> weight}} then write
        # each VG exactly once.
        accum: dict = {}
        for bone_name, influences in pre_weld_skin:
            bone_map = accum.setdefault(bone_name, {})
            for vi, w in influences:
                if vi >= n_actual:
                    continue
                if not (0.0 <= w <= 100.0):
                    continue
                # Duplicate vi within one bone (Beffica's
                # LowerJaw_Aux has 45 of these): keep the LAST
                # weight, matching the engine's "last writer wins"
                # semantics that we already verified against the
                # dev .x.
                bone_map[vi] = w
        for bone_name, bone_map in accum.items():
            if not bone_map:
                continue
            vg = obj.vertex_groups.get(bone_name) or obj.vertex_groups.new(
                name=bone_name
            )
            for vi, w in bone_map.items():
                vg.add([vi], w, "REPLACE")

        # Per-vert normalization (some xcache files store
        # unnormalized weights — Honey's root + wing bones sum to 2.0
        # at body verts).
        rewrites = []
        for v in obj.data.vertices:
            if not v.groups:
                continue
            total = sum(g.weight for g in v.groups)
            if total <= 0.001:
                continue
            if 0.99 <= total <= 1.01:
                continue
            inv = 1.0 / total
            for g in v.groups:
                rewrites.append((v.index, g.group, g.weight * inv))
        for vi, group_idx, new_w in rewrites:
            obj.vertex_groups[group_idx].add([vi], new_w, "REPLACE")

        # Fallback for unweighted verts: assign them to the same
        # bone as their geometrically-nearest weighted vert. This
        # prevents verts with no skin data from staying glued to
        # world origin when the armature animates. The xcache
        # encoding sometimes drops weights for verts that appear
        # at UV/normal seam duplicates of weighted verts; without
        # this fallback those duplicates would tear away from the
        # mesh during posing.
        self._assign_fallback_weights(obj)

    def _assign_fallback_weights(self, obj):
        """For each vertex with no vertex-group weights, copy weights
        from the geometrically-nearest weighted vertex.

        Mirrors what Blender's "Skinning > Quick Fill" would do, but
        targeted: only fills empties, never overwrites authored data.
        Preserves local rigidity — unrigged geometry inside a sleeve
        moves with the sleeve, not with the armature root.

        Falls back to the first armature root bone (if any) for verts
        with no nearby weighted neighbor (isolated decorative geometry,
        free-floating verts).
        """
        n_verts = len(obj.data.vertices)
        if n_verts == 0:
            return

        # Find unweighted and weighted vert indices
        weighted = []
        unweighted = []
        for v in obj.data.vertices:
            if v.groups and any(g.weight > 0 for g in v.groups):
                weighted.append(v.index)
            else:
                unweighted.append(v.index)
        if not unweighted:
            return
        if not weighted:
            # No weighted verts at all — assign everything to skel
            # root if we have one.
            fallback_bone = self._pick_fallback_root_bone(obj)
            if fallback_bone is None:
                return
            vg = obj.vertex_groups.get(fallback_bone) or obj.vertex_groups.new(
                name=fallback_bone
            )
            for vi in unweighted:
                vg.add([vi], 1.0, "REPLACE")
            return

        # Build per-vert position arrays
        positions = [tuple(v.co) for v in obj.data.vertices]

        # For each unweighted vert, find nearest weighted vert.
        # Bucket by rounded XYZ for O(1) lookup on exact-position
        # duplicates (UV/normal seam duplicates — common case, often
        # 100% on clothing patches).
        pos_buckets: dict = {}
        for vi in weighted:
            p = positions[vi]
            k = (round(p[0], 4), round(p[1], 4), round(p[2], 4))
            pos_buckets.setdefault(k, []).append(vi)

        # For truly-isolated unweighted verts, use a KD-tree
        # (mathutils.kdtree, ships with Blender) for log-time
        # nearest-neighbor instead of an O(n²) Python brute-force
        # scan. Queen.xcache has ~2000 truly-isolated verts; brute
        # force is ~12M Python iterations = many seconds.
        try:
            from mathutils import kdtree

            _kd = kdtree.KDTree(len(weighted))
            for local_idx, src_vi in enumerate(weighted):
                p = positions[src_vi]
                _kd.insert((p[0], p[1], p[2]), local_idx)
            _kd.balance()
        except Exception:
            _kd = None

        # Collect per-bone fallback assignments.
        #
        # Note: an earlier version of this function had a side-aware
        # filter that refused to assign left-side bones to right-side
        # verts. That was a band-aid for the real bug, which was in
        # the parser: it was reading "chunk-membership" entries as
        # blend weights, inflating per-vert weight sums to 2.0+ and
        # causing leg-influences-body deformation. With the parser
        # now correctly filtering on trailer == pad, the fallback
        # can safely copy weights from the geometrically-nearest
        # weighted vertex without side restrictions.
        per_bone_fallback: dict = {}

        for vi in unweighted:
            p = positions[vi]
            k = (round(p[0], 4), round(p[1], 4), round(p[2], 4))
            cands = pos_buckets.get(k)
            if cands:
                src_vi = cands[0]
            elif _kd is not None:
                # Nearest weighted vert via KD-tree
                _co, _local_idx, _dist = _kd.find((p[0], p[1], p[2]))
                src_vi = weighted[_local_idx]
            else:
                # KD-tree unavailable; brute-force fallback
                best_vi = weighted[0]
                best_d2 = float("inf")
                px, py, pz = p[0], p[1], p[2]
                for wvi in weighted:
                    wx, wy, wz = positions[wvi]
                    dx = wx - px
                    dy = wy - py
                    dz = wz - pz
                    d2 = dx * dx + dy * dy + dz * dz
                    if d2 < best_d2:
                        best_d2 = d2
                        best_vi = wvi
                src_vi = best_vi
            # Copy weights from src_vi
            src_vert = obj.data.vertices[src_vi]
            for g in src_vert.groups:
                if g.weight <= 0:
                    continue
                group_idx = g.group
                # Resolve group name from index
                bone_name = obj.vertex_groups[group_idx].name
                per_bone_fallback.setdefault(bone_name, []).append((vi, g.weight))

        # Apply
        for bone_name, entries in per_bone_fallback.items():
            vg = obj.vertex_groups.get(bone_name) or obj.vertex_groups.new(
                name=bone_name
            )
            for vi, w in entries:
                vg.add([vi], w, "REPLACE")

        # Fallback-weighted verts need the same rebind applied to them
        # as the explicitly-weighted verts — otherwise the mesh splits
        # between two coordinate spaces (post-rebind FTM-rest vs
        # pre-rebind mesh source). Same accumulation logic as the
        # main rebind block in _build_mesh.
        rebind = getattr(self, "_bone_rebind", None) or {}
        if rebind:
            vi_to_accum = {}  # vi -> 4x4 accumulator
            vi_to_wsum = {}  # vi -> total weight applied
            for bone_name, entries in per_bone_fallback.items():
                bone_rebind = rebind.get(bone_name)
                if bone_rebind is None:
                    continue
                for vi, w in entries:
                    if vi >= len(obj.data.vertices):
                        continue
                    contrib = bone_rebind * w
                    if vi in vi_to_accum:
                        vi_to_accum[vi] += contrib
                    else:
                        vi_to_accum[vi] = contrib
                    vi_to_wsum[vi] = vi_to_wsum.get(vi, 0.0) + w
            for vi, accum in vi_to_accum.items():
                ws = vi_to_wsum[vi]
                if ws <= 0:
                    continue
                v_old = obj.data.vertices[vi].co
                v_h = Vector((v_old.x, v_old.y, v_old.z, 1.0))
                v_new = accum @ v_h
                obj.data.vertices[vi].co = Vector(
                    (v_new.x / ws, v_new.y / ws, v_new.z / ws)
                )

    def _pick_fallback_root_bone(self, obj):
        """Return a bone name to use as the catch-all for unweighted
        verts when no weighted verts exist on the mesh. Prefers a
        skeleton root if one is registered, else returns None.
        """
        roots = getattr(self, "_skel_root_names", None) or set()
        if roots:
            return sorted(roots)[0]
        # Last resort: find any armature bone
        arm = getattr(self, "armature_obj", None)
        if arm and arm.data and arm.data.bones:
            return arm.data.bones[0].name
        return None

    def _weld_and_assign_skin(
        self,
        obj,
        me,
        pre_weld_skin,
        source_positions,
        pending_per_vi_normal,
        pending_loop_normals,
    ):
        """Optional path: weld duplicate-position verts and merge
        their per-bone weights. Triggered by the
        "Weld Duplicate Vertices" import option. Use when animating
        the mesh, to avoid visible gaps at skin-set boundaries.

        Welds purely by position; collapses 9424 verts → ~2370 for
        Beffica. Skin weights from all collapsed pre-verts are
        summed, then re-normalised per vert.
        """
        import bmesh as _bmesh

        # Source positions snapshot, taken before any bone-rebind
        # micro-displacements, ensures the weld key groups what was
        # ORIGINALLY a single XYZ.
        pre_weld_positions = list(source_positions)
        _pre_count = len(pre_weld_positions)

        # Weld key: position + full weight signature. Two verts merge
        # only if they sit at the same XYZ AND carry identical bone
        # influences. UV/normal seam duplicates have identical weights
        # so they collapse correctly; blendshape alternates (e.g. eyelid
        # verts weighted to UpperLidOpen vs UpperLidClosed at the same
        # XYZ) have different weight signatures and stay separate.
        EPS = 5

        vi_to_weights: dict = {}
        for bone_name, influences in pre_weld_skin:
            for vi, w in influences:
                vi_to_weights.setdefault(vi, []).append((bone_name, round(w, EPS)))
        vi_weight_sig = [
            tuple(sorted(vi_to_weights.get(vi, []))) for vi in range(_pre_count)
        ]

        key_to_vis: dict = {}
        for vi in range(_pre_count):
            p = pre_weld_positions[vi]
            key = (
                round(p[0], EPS),
                round(p[1], EPS),
                round(p[2], EPS),
                vi_weight_sig[vi],
            )
            key_to_vis.setdefault(key, []).append(vi)

        # Two-sided sheets (flags, cloth, foliage cards) draw front and back
        # from the same positions with opposed normals. Welding those would
        # fuse the two sides and average their normals to nothing, so verts
        # at one position only merge when their normals face the same way
        # (io_directx_x keeps the sides apart the same way).
        if pending_per_vi_normal:
            split = {}
            for key, vs in key_to_vis.items():
                if len(vs) < 2:
                    split[(key, 0)] = vs
                    continue
                reps = []          # (normal, [vi, ...]) one per side
                for vi in vs:
                    n = pending_per_vi_normal.get(vi)
                    for rn, members in reps:
                        if n is None or rn is None or (
                                n[0] * rn[0] + n[1] * rn[1] + n[2] * rn[2]) > -0.5:
                            members.append(vi)
                            break
                    else:
                        reps.append((n, [vi]))
                for i, (_, members) in enumerate(reps):
                    split[(key, i)] = members
            key_to_vis = split

        # Build pre_to_post mapping
        keeper_pre_vis = sorted(min(vs) for vs in key_to_vis.values())
        keep_to_post = {keep: i for i, keep in enumerate(keeper_pre_vis)}
        pre_to_keep = {}
        for vs in key_to_vis.values():
            keep = min(vs)
            for vi in vs:
                pre_to_keep[vi] = keep
        pre_to_post = {vi: keep_to_post[pre_to_keep[vi]] for vi in range(_pre_count)}

        # Apply weld via bmesh
        _bm = _bmesh.new()
        _bm.from_mesh(obj.data)
        _bm.verts.ensure_lookup_table()

        targetmap = {}
        for vs in key_to_vis.values():
            if len(vs) < 2:
                continue
            keep = min(vs)
            if keep >= len(_bm.verts):
                continue
            keep_v = _bm.verts[keep]
            for other in vs:
                if other != keep and other < len(_bm.verts):
                    targetmap[_bm.verts[other]] = keep_v

        if targetmap:
            try:
                _bmesh.ops.weld_verts(_bm, targetmap=targetmap)
            except Exception:
                _bm.free()
                raise
        _bm.verts.ensure_lookup_table()
        try:
            _bm.to_mesh(obj.data)
        except Exception:
            _bm.free()
            raise
        _bm.free()
        obj.data.update()

        # Rebuild pre_to_post from the post-weld mesh: bmesh weld may
        # reorder surviving verts, so we can't use the pre-weld sort
        # order. Match by (position + weight signature) to correctly
        # handle blendshape alternates (two post-verts at the same XYZ
        # but with different bone influences) — a position-only key
        # would clobber one bone's weights with another's.
        pos_to_post_vis: dict = {}  # pos_key -> list of post_vi
        for v in obj.data.vertices:
            pk = (round(v.co.x, EPS), round(v.co.y, EPS), round(v.co.z, EPS))
            pos_to_post_vis.setdefault(pk, []).append(v.index)

        # Build inverse: for each position that has multiple post-verts,
        # we need to know which pre-vert keeper maps to which post-vert.
        # Since the weld preserved the keeper (min pre-vi in each group),
        # and bmesh may have reindexed, we match by finding which
        # post-vi each keeper's position resolves to in order.
        # For positions with only one post-vert this is unambiguous.
        # For positions with multiple post-verts (blendshape alternates),
        # we assign them in keeper order (sorted ascending).
        keeper_for_pk: dict = {}  # pos_key -> [keeper_pre_vi, ...]
        for vis in key_to_vis.values():
            keep = min(vis)
            p = pre_weld_positions[keep]
            pk = (round(p[0], EPS), round(p[1], EPS), round(p[2], EPS))
            keeper_for_pk.setdefault(pk, []).append(keep)
        for pk in keeper_for_pk:
            keeper_for_pk[pk].sort()

        # Map each keeper pre-vi to its post-vi by position-slot index.
        keeper_to_post: dict = {}
        for pk, keepers in keeper_for_pk.items():
            post_vis_at_pk = sorted(pos_to_post_vis.get(pk, []))
            for i, keeper in enumerate(keepers):
                if i < len(post_vis_at_pk):
                    keeper_to_post[keeper] = post_vis_at_pk[i]

        pre_to_post = {}
        for vi in range(_pre_count):
            keeper = pre_to_keep.get(vi)
            if keeper is not None and keeper in keeper_to_post:
                pre_to_post[vi] = keeper_to_post[keeper]

        # Accumulate skin weights from all collapsed pre-verts.
        # We take the MAX weight per (bone, post_vi) instead of
        # summing — multiple skin layers in Queen.xcache encode the
        # same final weight redundantly, so summing inflates each
        # bone's influence by 5-10x and then per-vert normalization
        # crushes max-weights to ~0.15 across all bones. Taking
        # max preserves the original authored influence.
        # For 2-chunk files like Honey (where mesh1 and mesh2 are
        # disjoint vertex sets that the welder sometimes collapses
        # at the boundary), max is also correct: same-position
        # boundary verts each independently encode their full
        # influence; max picks the strongest of the two layers.
        n_actual = len(obj.data.vertices)
        accum: dict = {}  # bone_name -> {post_vi: max_weight}
        for bone_name, influences in pre_weld_skin:
            bone_map = accum.setdefault(bone_name, {})
            for pre_vi, w in influences:
                post_vi = pre_to_post.get(pre_vi)
                if post_vi is None or post_vi >= n_actual:
                    continue
                if not (w >= 0.0 and w <= 100.0):
                    continue
                if post_vi in bone_map:
                    if w > bone_map[post_vi]:
                        bone_map[post_vi] = w
                else:
                    bone_map[post_vi] = w
        for bone_name, bone_map in accum.items():
            if not bone_map:
                continue
            vg = obj.vertex_groups.get(bone_name) or obj.vertex_groups.new(
                name=bone_name
            )
            for post_vi, w in bone_map.items():
                if w > 100.0:
                    w = 100.0
                vg.add([post_vi], w, "REPLACE")

        # Per-vert normalization
        rewrites = []
        for v in obj.data.vertices:
            if not v.groups:
                continue
            total = sum(g.weight for g in v.groups)
            if total <= 0.001:
                continue
            if 0.99 <= total <= 1.01:
                continue
            inv = 1.0 / total
            for g in v.groups:
                rewrites.append((v.index, g.group, g.weight * inv))
        for vi, group_idx, new_w in rewrites:
            obj.vertex_groups[group_idx].add([vi], new_w, "REPLACE")

        # Fallback for unweighted post-weld verts (mirrors the
        # no-weld path). Verts left empty after dedup get weights
        # from their nearest weighted neighbor.
        self._assign_fallback_weights(obj)

        # Rebuild post-weld custom normals by averaging across
        # collapsed pre-verts. Uses the corrected pre_to_post built
        # from actual post-weld mesh positions (above).
        if pending_per_vi_normal is not None:
            post_vi_normals: dict = {}
            for pre_vi, post_vi in pre_to_post.items():
                n = pending_per_vi_normal.get(pre_vi)
                if n is None:
                    continue
                post_vi_normals.setdefault(post_vi, []).append(n)
            post_vi_to_normal: dict = {}
            for post_vi, ns in post_vi_normals.items():
                if len(ns) == 1:
                    post_vi_to_normal[post_vi] = ns[0]
                    continue
                sx = sum(n[0] for n in ns)
                sy = sum(n[1] for n in ns)
                sz = sum(n[2] for n in ns)
                mag = (sx * sx + sy * sy + sz * sz) ** 0.5
                if mag > 1e-9:
                    post_vi_to_normal[post_vi] = (sx / mag, sy / mag, sz / mag)
                else:
                    post_vi_to_normal[post_vi] = ns[0]
            post_loop_normals = []
            for poly in obj.data.polygons:
                for loop_idx in poly.loop_indices:
                    post_vi = obj.data.loops[loop_idx].vertex_index
                    n = post_vi_to_normal.get(post_vi)
                    post_loop_normals.append(n if n is not None else (0.0, 0.0, 1.0))
            _apply_custom_normals(obj.data, post_loop_normals)
            if self.infer_sharps:
                self._infer_sharps_from_normal_list(obj.data, post_loop_normals)
        elif pending_loop_normals is not None:
            # Fallback: file had no MeshNormals, only DeclData
            _apply_custom_normals(obj.data, pending_loop_normals)
            if self.infer_sharps:
                self._infer_sharps_from_normal_list(obj.data, pending_loop_normals)

    def _infer_sharps_from_normal_list(self, me, loop_normals):
        threshold_cos = math.cos(math.radians(self.sharp_angle_deg))

        if hasattr(me, "calc_normals"):
            me.calc_normals()
        else:
            me.update()

        edge_to_polys = {}
        for poly in me.polygons:
            for i in range(poly.loop_total):
                li = poly.loop_start + i
                ei = me.loops[li].edge_index
                edge_to_polys.setdefault(ei, []).append(poly.index)

        for edge in me.edges:
            polys = edge_to_polys.get(edge.index, [])
            if len(polys) != 2:
                continue
            p0 = me.polygons[polys[0]]
            p1 = me.polygons[polys[1]]
            n0 = p0.normal
            n1 = p1.normal
            cos_a = max(-1.0, min(1.0, n0.dot(n1)))
            if cos_a < threshold_cos:
                edge.use_edge_sharp = True

        # Drop file-authored loop normals so Blender smooth-shades across
        # faces, breaking only at the sharp edges we just marked.
        _clear_custom_split_normals(me)
        for poly in me.polygons:
            poly.use_smooth = True
        if hasattr(me, "use_auto_smooth"):
            me.use_auto_smooth = True
        me.update()

    def import_animation_set(self, anim_set_node, context):
        if not self.armature_obj:
            return

        arm_obj = self.armature_obj
        scene = context.scene

        target_fps = int(round(self.ticks_per_second))
        if scene.render.fps != target_fps:
            scene.render.fps = target_fps

        arm_obj.animation_data_create()
        anim_data = arm_obj.animation_data

        if anim_data.action is not None:
            track = anim_data.nla_tracks.new()
            track.name = anim_data.action.name
            start_frame = int(anim_data.action.frame_range[0])
            track.strips.new(anim_data.action.name, start_frame, anim_data.action)
            anim_data.action = None

        action = bpy.data.actions.new(anim_set_node.name or "Action")

        if hasattr(action, "slots"):
            slot = action.slots.new(id_type="OBJECT", name=arm_obj.name)
            anim_data.action = action
            anim_data.action_slot = slot
        else:
            anim_data.action = action

        context.view_layer.objects.active = arm_obj

        bpy.ops.object.mode_set(mode="POSE")

        anim_nodes = anim_set_node.children_of("Animation")
        keyframe_errors = 0

        for _anim_idx, anim_node in enumerate(anim_nodes):
            ref = anim_node.child("REF")
            if not ref:
                continue
            bone_name = next((v for t, v in ref.values if t == "WORD"), None)
            if not bone_name:
                continue
            if bone_name not in arm_obj.pose.bones:
                continue

            pose_bone = arm_obj.pose.bones[bone_name]
            key_nodes = anim_node.children_of("AnimationKey")

            _tracks_by_type = {}
            for _kn in key_nodes:
                _kn_nums = _kn.nums()
                if len(_kn_nums) >= 2:
                    _tracks_by_type[int(_kn_nums[0])] = _kn
            if (
                0 in _tracks_by_type
                and 1 in _tracks_by_type
                and 2 in _tracks_by_type
                and 3 not in _tracks_by_type
                and 4 not in _tracks_by_type
            ):
                _synth = _compose_type4_from_trs(
                    _tracks_by_type[0], _tracks_by_type[1], _tracks_by_type[2]
                )
                if _synth is not None:
                    key_nodes = [_synth]

            for key_node in key_nodes:
                key_nums = key_node.nums()
                if len(key_nums) < 2:
                    continue

                key_type = int(key_nums[0])
                key_count = int(key_nums[1])
                expected_vals = _KEY_TYPE_VALUES.get(key_type)
                if expected_vals is None:
                    continue

                all_key_vals = []
                i = 2
                while i < len(key_nums):
                    if i + 1 >= len(key_nums):
                        break
                    frame_tick = key_nums[i]
                    i += 1
                    i += 1
                    if i + expected_vals > len(key_nums):
                        break
                    all_key_vals.append((frame_tick, key_nums[i : i + expected_vals]))
                    i += expected_vals
                    if len(all_key_vals) >= key_count:
                        break

                local_rest_q = None
                is_skel_root = bone_name in self._skel_root_names

                # Compute the bone's local rest rotation/translation. These
                # are wrapped in try/except because a degenerate rest pose
                # (singular matrix on an imported armature) would otherwise
                # raise and abort the entire animation channel for this
                # bone. Falling back to identity gives no per-bone animation
                # but keeps the rest of the import working.
                if key_type == 0:
                    pb = pose_bone
                    try:
                        if pb.parent:
                            local_rest_bl = (
                                pb.parent.bone.matrix_local.inverted()
                                @ pb.bone.matrix_local
                            )
                            local_rest_q = local_rest_bl.to_quaternion()
                        elif is_skel_root:
                            # The skeleton root has no Blender parent, but its
                            # bind pose may have a non-identity rotation (e.g.
                            # Celery's ROOT is tilted ~2.2°, SweetFry's ~3°).
                            # For those, we need to subtract the bind rotation
                            # from abs_q so that pose_q represents the animated
                            # rotation relative to the bind — the same thing
                            # the non-root branch does implicitly.
                            #
                            # bone.matrix_local = conv @ src_bind_col, so the
                            # un-conv'd bind rotation is conv.inv @ matrix_local.
                            # For characters with identity ROOT bind (Apple,
                            # ChiDog, Lizbert, etc.) this is identity and
                            # local_rest_q is identity — matching the previous
                            # behaviour exactly.
                            _src_bind_bl = (
                                self._conv_mat.inverted() @ pb.bone.matrix_local
                            )
                            local_rest_q = _src_bind_bl.to_3x3().to_quaternion()
                        else:
                            local_rest_q = pb.bone.matrix_local.to_quaternion()
                    except (ValueError, ZeroDivisionError):
                        local_rest_q = Quaternion((1.0, 0.0, 0.0, 0.0))

                if key_type == 2:
                    pb = pose_bone
                    try:
                        if pb.parent:
                            _t2_local_rest = (
                                pb.parent.bone.matrix_local.inverted()
                                @ pb.bone.matrix_local
                            )
                            _t2_lock = self.lock_leaf_translation and not pb.children
                        else:
                            _t2_local_rest = pb.bone.matrix_local
                            _t2_lock = self.lock_root_translation
                        _t2_rest_head = _t2_local_rest.to_translation()
                        _t2_rest_rot_inv = _t2_local_rest.to_3x3().inverted()
                    except (ValueError, ZeroDivisionError):
                        _t2_local_rest = Matrix.Identity(4)
                        _t2_lock = False
                        _t2_rest_head = Vector((0.0, 0.0, 0.0))
                        _t2_rest_rot_inv = Matrix.Identity(3)
                    _t2_conv3 = self._conv_mat.to_3x3()

                chan_data: dict = {}

                prev_pose_q = None

                for frame_tick, vals in all_key_vals:
                    # Scale file ticks to Blender frame numbers. tick_scale
                    # is normally 1.0; for files with very high tick rates
                    # (e.g. PZ's 4800/sec) it normalizes the timeline to a
                    # sane FPS so the animation isn't spread across
                    # thousands of frames.
                    frame = float(frame_tick) * self.tick_scale
                    try:
                        if key_type == 0:
                            abs_q = Quaternion((vals[0], vals[1], vals[2], vals[3]))
                            pose_q = local_rest_q.inverted() @ abs_q
                            if prev_pose_q is not None:
                                pose_q.make_compatible(prev_pose_q)
                            prev_pose_q = Quaternion(pose_q)

                            for ci, v in enumerate(pose_q):
                                chan_data.setdefault(ci, []).append((frame, v))

                        elif key_type == 1:
                            for ci, v in enumerate(vals[:3]):
                                chan_data.setdefault(ci, []).append((frame, v))

                        elif key_type == 2:
                            if _t2_lock:
                                loc = Vector((0.0, 0.0, 0.0))
                            elif pose_bone.parent:
                                anim_t = Vector((vals[0], vals[1], vals[2]))
                                loc = _t2_rest_rot_inv @ (anim_t - _t2_rest_head)
                            else:
                                anim_t = _t2_conv3 @ (
                                    Vector((vals[0], vals[1], vals[2]))
                                    * self.global_scale
                                )
                                loc = _t2_rest_rot_inv @ (anim_t - _t2_rest_head)

                            for ci, v in enumerate(loc):
                                chan_data.setdefault(ci, []).append((frame, v))

                        elif key_type in (3, 4):
                            # Matrix key per spec (3) or engine
                            # extension (4). Either way the value is
                            # a flat 16-float 4x4 transform.

                            dx_local = _mat4_from_list(vals)
                            if pose_bone.parent:
                                matrix_basis = (
                                    pose_bone.bone.matrix_local.inverted()
                                    @ pose_bone.parent.bone.matrix_local
                                    @ dx_local
                                )
                            else:
                                matrix_basis = (
                                    pose_bone.bone.matrix_local.inverted()
                                    @ self._conv_mat
                                    @ dx_local
                                )
                            mb_loc = matrix_basis.to_translation()
                            mb_rot = matrix_basis.to_quaternion()
                            mb_sca = matrix_basis.to_scale()
                            if prev_pose_q is not None:
                                mb_rot.make_compatible(prev_pose_q)
                            prev_pose_q = Quaternion(mb_rot)

                            for ci, v in enumerate(mb_loc):
                                chan_data.setdefault(10 + ci, []).append((frame, v))
                            for ci, v in enumerate(mb_rot):
                                chan_data.setdefault(20 + ci, []).append((frame, v))
                            for ci, v in enumerate(mb_sca):
                                chan_data.setdefault(30 + ci, []).append((frame, v))

                    except Exception:
                        keyframe_errors += 1
                        if keyframe_errors == 1:
                            print(f"[io_bugsnax] keyframe conversion failed for bone '{bone_name}' (key type {key_type}); further errors counted silently")
                            traceback.print_exc()

                _ROT_PATH = 'pose.bones["%s"].rotation_quaternion'
                _SCALE_PATH = 'pose.bones["%s"].scale'
                _LOC_PATH = 'pose.bones["%s"].location'
                _data_path_map = {
                    0: (_ROT_PATH, range(4)),
                    1: (_SCALE_PATH, range(3)),
                    2: (_LOC_PATH, range(3)),
                }
                if key_type in (0, 1, 2):
                    path_tmpl, indices = _data_path_map[key_type]
                    path = path_tmpl % bone_name
                    # Only assign when it actually changes: this is set
                    # once per key_type in the native path (up to 3x per
                    # bone), and a reassignment that changes nothing is
                    # still a property write Blender's own auto-key /
                    # keying-set machinery can react to - part of the
                    # defensive fix above for the stray frame-0 point.
                    if pose_bone.rotation_mode != "QUATERNION":
                        pose_bone.rotation_mode = "QUATERNION"
                    for ci in indices:
                        pts = chan_data.get(ci)
                        if not pts:
                            continue
                        fc = _get_or_create_fcurve(
                            action, anim_data, path, ci, bone_name, datablock=arm_obj
                        )
                        # Defensive: clear any point(s) already on this
                        # curve before writing ours (a no-op on a fresh
                        # fcurve, the normal case).
                        if len(fc.keyframe_points):
                            fc.keyframe_points.clear()
                        _write_keyframe_points(fc, pts)
                elif key_type in (3, 4):
                    # Only assign when it actually changes: this is set
                    # once per key_type in the native path (up to 3x per
                    # bone), and a reassignment that changes nothing is
                    # still a property write Blender's own auto-key /
                    # keying-set machinery can react to - part of the
                    # defensive fix above for the stray frame-0 point.
                    if pose_bone.rotation_mode != "QUATERNION":
                        pose_bone.rotation_mode = "QUATERNION"
                    for offset, path_tmpl, indices in [
                        (10, _LOC_PATH, range(3)),
                        (20, _ROT_PATH, range(4)),
                        (30, _SCALE_PATH, range(3)),
                    ]:
                        path = path_tmpl % bone_name
                        for ci in indices:
                            pts = chan_data.get(offset + ci)
                            if not pts:
                                continue
                            fc = _get_or_create_fcurve(
                                action, anim_data, path, ci, bone_name, datablock=arm_obj
                            )
                            # See the matching comment in the key_type in
                            # (0, 1, 2) branch above: clear any stray
                            # point before writing our authoritative data.
                            if len(fc.keyframe_points):
                                fc.keyframe_points.clear()
                            _write_keyframe_points(fc, pts)

        bpy.ops.object.mode_set(mode="OBJECT")

