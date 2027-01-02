"""Blender side of front_mesh.py: one mesh per material for the fronts that were read from the videos, one per sign sheet."""
import bpy
import numpy as np

from blender_names import NAMES

# roughness, metallic, share of dirt
LOOK = {"paint": (0.75, 0, 0.22), "tile": (0.28, 0, 0.14), "brick": (0.85, 0, 0.25), "stone": (0.35, 0, 0.12), "concrete": (0.9, 0, 0.28), "metal": (0.38, 0.35, 0.12), "sheet": (0.45, 0.1, 0.2),
        "plastic": (0.4, 0, 0.08), "wood": (0.6, 0, 0.18), "light": (0.5, 0, 0), "dark": (0.9, 0, 0), "cloth": (0.95, 0, 0.1), "clear_plastic": (0.15, 0, 0.1)}


def solid(Nodes, name):
    m = Nodes("front_" + name)
    tint = m.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="tint").outputs["Color"]
    if name.startswith("glass"):
        tone = {"glass": (0.10, 0.12, 0.125), "glass_dark": (0.022, 0.027, 0.03), "glass_frosted": (0.42, 0.46, 0.47), "glass_mirror": (0.10, 0.14, 0.18)}[name]
        m.bsdf.inputs["Specular IOR Level"].default_value = 0.8
        return m.done((*tone, 1), 0.35 if name == "glass_frosted" else 0.04, 0.5 if name == "glass_mirror" else 0.0)
    rough, metal, dirt = LOOK[name]
    colour = tint
    if name in ("tile", "brick", "stone", "paint", "concrete"):
        uv = m.node("ShaderNodeSeparateXYZ")
        m.put(uv.inputs[0], m.node("ShaderNodeUVMap", uv_map="metres").outputs[0])
        size = m.node("ShaderNodeSeparateXYZ")
        m.put(size.inputs[0], m.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="tile").outputs["Vector"])
        wide, tall = m.math("MAXIMUM", size.outputs[0], 0.001), m.math("MAXIMUM", size.outputs[1], 0.001)
        row = m.math("DIVIDE", uv.outputs[1], tall)
        shift = m.math("MULTIPLY", m.math("MODULO", m.math("FLOOR", row), 2.0), m.math("MULTIPLY", 0.5, m.math("GREATER_THAN", m.math("DIVIDE", wide, tall), 1.8)))
        col = m.math("ADD", m.math("DIVIDE", uv.outputs[0], wide), shift)
        gap = 0.0035  # half a joint of 7 mm
        in_x = m.between(m.math("FRACT", col), m.math("DIVIDE", gap, wide), m.math("SUBTRACT", 1.0, m.math("DIVIDE", gap, wide)))
        in_y = m.between(m.math("FRACT", row), m.math("DIVIDE", gap, tall), m.math("SUBTRACT", 1.0, m.math("DIVIDE", gap, tall)))
        far = m.node("ShaderNodeCameraData").outputs["View Distance"]  # joints are finer than a pixel far away: fade them
        fade = m.math("MINIMUM", m.math("MAXIMUM", m.math("SUBTRACT", 1.0, m.math("DIVIDE", m.math("SUBTRACT", far, m.math("MULTIPLY", tall, 120.0)), m.math("MULTIPLY", tall, 350.0))), 0.0), 1.0)
        line = m.math("MULTIPLY", m.math("MULTIPLY", m.math("SUBTRACT", 1.0, m.math("MULTIPLY", in_x, in_y)), m.math("GREATER_THAN", size.outputs[0], 0.005)), fade)
        cell = m.node("ShaderNodeTexWhiteNoise", noise_dimensions="2D")
        at = m.node("ShaderNodeCombineXYZ")
        m.put(at.inputs[0], m.math("FLOOR", col))
        m.put(at.inputs[1], m.math("FLOOR", row))
        m.put(cell.inputs["Vector"], at.outputs[0])
        vary = m.math("ADD", 0.94, m.math("MULTIPLY", cell.outputs["Value"], 0.12))
        joint = m.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="joint").outputs["Color"]
        colour = m.mix(line, m.scaled(tint, vary), joint)
    if name == "sheet":
        uv = m.node("ShaderNodeSeparateXYZ")
        m.put(uv.inputs[0], m.node("ShaderNodeUVMap", uv_map="metres").outputs[0])
        colour = m.scaled(colour, m.math("ADD", m.math("MULTIPLY", m.math("PINGPONG", uv.outputs[0], 0.04), 6.0), 0.86))
    if dirt:
        colour = m.scaled(colour, m.noise(0.9, 1 - dirt, 1 + dirt * 0.4, 7.0))
    if name == "light":
        m.put(m.bsdf.inputs["Emission Color"], tint)
        m.bsdf.inputs["Emission Strength"].default_value = 0.8
    if name == "clear_plastic":
        m.bsdf.inputs["Alpha"].default_value = 0.55
    return m.done(colour, rough, metal)


def signs(Nodes, file, lit):
    m = Nodes(f"front_signs_{file.stem}{'_lit' if lit else ''}")
    tex = m.node("ShaderNodeTexImage", image=bpy.data.images.load(str(file), check_existing=True))
    m.put(tex.inputs[0], m.node("ShaderNodeUVMap", uv_map="sheet").outputs[0])
    m.put(m.bsdf.inputs["Alpha"], tex.outputs["Alpha"])
    if lit:  # box signs are bright by day as well, but not switched on
        m.put(m.bsdf.inputs["Emission Color"], tex.outputs["Color"])
        m.bsdf.inputs["Emission Strength"].default_value = 0.06
    return m.done(tex.outputs["Color"], 0.32)


def quads(name, v, where, material, uv, layer):
    n, mid = len(v) // 4, v.mean(0)
    me = bpy.data.meshes.new(name)
    me.vertices.add(4 * n)
    me.vertices.foreach_set("co", (v - mid).astype(np.float32).ravel())
    me.loops.add(4 * n)
    me.loops.foreach_set("vertex_index", np.arange(4 * n, dtype=np.int32))
    me.polygons.add(n)
    me.polygons.foreach_set("loop_start", np.arange(0, 4 * n, 4, dtype=np.int32))
    me.update(calc_edges=True)
    me.uv_layers.new(name=layer).data.foreach_set("uv", uv.ravel())
    me.materials.append(material)
    ob = bpy.data.objects.new(name, me)
    ob.location = mid
    where.objects.link(ob)
    return ob, me


def add(folder, Nodes, where):
    if not (folder / "fronts.npz").exists():
        return
    a = np.load(folder / "fronts.npz")
    v, corner = a["v"].reshape(-1, 4, 3), a["uv"].reshape(-1, 4, 2)
    for i in np.unique(a["mat"]):
        pick = a["mat"] == i
        ob, me = quads("fronts_" + NAMES[i], v[pick].reshape(-1, 3), where, solid(Nodes, NAMES[i]), corner[pick], "metres")
        n = int(pick.sum())
        me.attributes.new("tint", "FLOAT_COLOR", "FACE").data.foreach_set("color", np.column_stack([a["rgb"][pick], np.ones(n)]).astype(np.float32).ravel())
        me.attributes.new("joint", "FLOAT_COLOR", "FACE").data.foreach_set("color", np.column_stack([a["joint"][pick], np.ones(n)]).astype(np.float32).ravel())
        me.attributes.new("tile", "FLOAT_VECTOR", "FACE").data.foreach_set("vector", np.column_stack([a["tile"][pick], np.zeros(n)]).astype(np.float32).ravel())
        ob["class"], ob["from"] = "front", "walk video"
    sv, su = a["sign_v"].reshape(-1, 4, 3), a["sign_uv"].reshape(-1, 4, 2)
    for sheet in np.unique(a["sign_sheet"]):
        for lit in (False, True):
            pick = (a["sign_sheet"] == sheet) & (a["sign_lit"] == lit)
            if pick.any():
                ob, _ = quads(f"front_signs_{sheet}_{int(lit)}", sv[pick].reshape(-1, 3), where, signs(Nodes, folder / f"signs_{sheet}.png", lit), su[pick], "sheet")
                ob["class"] = "shop_sign"
