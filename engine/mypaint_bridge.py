"""ctypes loader and constants for libmypaint and _mypaint_bridge.so."""
from __future__ import annotations

import ctypes
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SO_PATH = ROOT_DIR / "engine" / "_mypaint_bridge.so"
LIBMYPAINT_PATH = Path("/opt/homebrew/opt/libmypaint/lib/libmypaint.dylib")
BRUSH_ROOT = Path("/opt/homebrew/opt/mypaint-brushes/share/mypaint-data/2.0/brushes")

SETTING_OPAQUE = 0
SETTING_RADIUS_LOGARITHMIC = 3
SETTING_HARDNESS = 4
SETTING_DABS_PER_BASIC_RADIUS = 6
SETTING_DABS_PER_ACTUAL_RADIUS = 7
SETTING_COLOR_H = 20
SETTING_COLOR_S = 21
SETTING_COLOR_V = 22


def _load_libs():
    libmp = ctypes.CDLL(str(LIBMYPAINT_PATH), mode=ctypes.RTLD_GLOBAL)
    bridge = ctypes.CDLL(str(SO_PATH))

    libmp.mypaint_brush_new.restype = ctypes.c_void_p
    libmp.mypaint_brush_unref.argtypes = [ctypes.c_void_p]
    libmp.mypaint_brush_from_defaults.argtypes = [ctypes.c_void_p]
    libmp.mypaint_brush_from_string.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    libmp.mypaint_brush_from_string.restype = ctypes.c_int
    libmp.mypaint_brush_set_base_value.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
    libmp.mypaint_brush_get_base_value.argtypes = [ctypes.c_void_p, ctypes.c_int]
    libmp.mypaint_brush_get_base_value.restype = ctypes.c_float

    bridge.mp_layer_create.argtypes = [ctypes.c_int, ctypes.c_int]
    bridge.mp_layer_create.restype = ctypes.c_void_p
    bridge.mp_layer_destroy.argtypes = [ctypes.c_void_p]
    bridge.mp_layer_clear.argtypes = [ctypes.c_void_p]
    bridge.mp_layer_fill_rgba.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8]
    bridge.mp_layer_to_rgba8.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    bridge.mp_layer_from_rgba8.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    bridge.mp_stroke_points.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    return libmp, bridge


_LIBMP, _BRIDGE = _load_libs()
