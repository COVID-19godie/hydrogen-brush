"""Blender-side script to probe Blender version, render engine, and MPFB2 availability."""
from __future__ import annotations

import json
import addon_utils
import bpy


def main() -> None:
    mpfb_found = False
    mpfb_module = None
    for mod in addon_utils.modules():
        name = getattr(mod, "__name__", "")
        if "mpfb" in name.lower():
            mpfb_found = True
            mpfb_module = name
            break

    engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    payload = {
        "blender_version": ".".join(str(x) for x in bpy.app.version),
        "available": mpfb_found,
        "mpfb_module": mpfb_module,
        "render_engines": engines,
    }
    print("__ANATOMY_JSON__:" + json.dumps(payload))


if __name__ == "__main__":
    main()
