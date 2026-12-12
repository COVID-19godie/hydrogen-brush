"""Reference loading, lineart diagnostics, photo lighting, region analysis, and palette mixin."""

from __future__ import annotations

import colorsys
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from engine.canvas_geometry import OIL_PIGMENTS, _clamp01, _km_pigment_mix

class ReferenceMixin:
    def set_palette(
        self,
        key_color: list[int],
        scheme: str = "warm_cool",
        harmony_lock: bool = False,
    ) -> dict[str, Any]:
        """Generate a harmonious painterly palette from a key RGB color and optionally enable harmony_lock."""
        r, g, b = key_color[0] / 255.0, key_color[1] / 255.0, key_color[2] / 255.0
        h, s, v = colorsys.rgb_to_hsv(r, g, b)

        def _hsv(hh: float, ss: float, vv: float) -> list[int]:
            cr, cg, cb = colorsys.hsv_to_rgb(hh % 1.0, _clamp01(ss), _clamp01(vv))
            return [int(round(cr * 255)), int(round(cg * 255)), int(round(cb * 255))]

        if scheme == "complementary":
            acc_h, sh_h = (h + 0.5) % 1.0, (h + 0.52) % 1.0
        elif scheme == "split_comp":
            acc_h, sh_h = (h + 0.42) % 1.0, (h + 0.58) % 1.0
        elif scheme == "analogous":
            acc_h, sh_h = (h + 0.08) % 1.0, (h - 0.08) % 1.0
        else:  # warm_cool (classic oil painting)
            acc_h, sh_h = (h + 0.10) % 1.0, 0.62 if (h < 0.35 or h > 0.85) else 0.08

        light_h = (h - 0.04) if (0.05 < h < 0.25) else h
        palette = {
            "scheme": scheme,
            "harmony_lock": bool(harmony_lock),
            "key_hue": round(h, 4),
            "light_hue": round(light_h % 1.0, 4),
            "shadow_hue": round(sh_h % 1.0, 4),
            "colors": {
                "key": _hsv(h, s, v),
                "highlight_warm": _hsv(light_h, max(0.12, s * 0.55), min(0.95, v + 0.28)),
                "midtone": _hsv(h, s * 0.9, v),
                "shadow_cool": _hsv(sh_h, min(0.75, s * 0.85 + 0.12), max(0.14, v * 0.48)),
                "deep_accent": _hsv(sh_h, min(0.80, s + 0.1), max(0.08, v * 0.26)),
                "accent": _hsv(acc_h, min(0.82, s * 1.05), min(0.88, v * 0.95)),
            },
        }
        self.palette_info = palette
        self.harmony_lock = bool(harmony_lock)
        return palette


    def load_reference(
        self,
        image_path: str,
        mode: str = "sketch",
        opacity: float | None = None,
        note: str = "",
        line_color: list[int] | None = None,
        workflow_mode: str | None = None,
        instruction: str | None = None,
        auto_preprocess: bool = True,
    ) -> dict[str, Any]:
        """Load a reference image and optionally apply workflow_mode preprocessing & constraints."""
        if workflow_mode is not None or instruction is not None:
            self.set_workflow_mode(workflow_mode or self.workflow_mode.get("mode", "free"), instruction=instruction)

        wf = self.workflow_mode
        if wf.get("ref_display") == "lineart" and mode == "sketch":
            mode = "lineart"
        elif wf.get("ref_display") == "base_image" and mode == "sketch":
            mode = "base_image"
        p = Path(image_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Reference image not found: {p}")
        lineart_norm: dict[str, Any] | None = None
        if mode == "lineart":
            # Diffusion-model lineart is unpredictable (transparent / gray paper / inverted): normalize first.
            from engine.lineart_diagnostics import normalize_lineart

            _gray, lineart_norm = normalize_lineart(np.array(Image.open(p).convert("RGBA")))
            src_img = Image.fromarray(_gray).convert("RGB")
        else:
            src_img = Image.open(p).convert("RGB")
        sw, sh = src_img.size
        scale = min(self.width / max(1, sw), self.height / max(1, sh))
        nw = max(1, int(round(sw * scale)))
        nh = max(1, int(round(sh * scale)))
        resized = src_img.resize((nw, nh), Image.Resampling.LANCZOS)
        # Preserve aspect ratio (contain) using corner-sampled pad color so proportions never stretch
        pad_color = tuple(int(v) for v in src_img.getpixel((0, 0)))
        img = Image.new("RGB", (self.width, self.height), pad_color)
        img.paste(resized, ((self.width - nw) // 2, (self.height - nh) // 2))
        rgb = np.array(img, dtype=np.uint8)
        self._ref_rgb = rgb.copy()
        self._ref_path = str(p)
        self._ref_analysis = None
        self._region_masks = {}
        self._zone_masks = {}
        self._photo_lighting = None
        self._ref_sealed_mask = None
        self._lineart_orig_rgba = None
        self._highlight_mask = None

        if mode == "lineart":
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            # Preserve smooth anti-aliased ink edges while turning white background 100% transparent
            alpha = np.clip((242.0 - gray) / 145.0, 0.0, 1.0)
            tint = line_color if (line_color and len(line_color) >= 3) else [36, 28, 44]
            rgba = np.zeros((self.height, self.width, 4), dtype=np.uint8)
            rgba[:, :, 0] = int(np.clip(tint[0], 0, 255))
            rgba[:, :, 1] = int(np.clip(tint[1], 0, 255))
            rgba[:, :, 2] = int(np.clip(tint[2], 0, 255))
            rgba[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
            target_layer = "lineart"
            eff_opacity = _clamp01(0.95 if opacity is None else opacity)
        elif mode == "sketch":
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            inv = 255 - gray
            blur = cv2.GaussianBlur(inv, (21, 21), 0)
            dodge = cv2.divide(gray, 255 - blur, scale=256.0)
            # Keep only faint pencil lines as alpha on warm-charcoal ink
            line_strength = np.clip((245.0 - dodge.astype(np.float32)) / 140.0, 0.0, 1.0)
            rgba = np.zeros((self.height, self.width, 4), dtype=np.uint8)
            rgba[:, :, 0] = 65
            rgba[:, :, 1] = 60
            rgba[:, :, 2] = 70
            rgba[:, :, 3] = np.clip(line_strength * 255.0, 0, 255).astype(np.uint8)
            target_layer = "reference"
            eff_opacity = _clamp01(0.28 if opacity is None else opacity)
        else:
            rgba = np.dstack([rgb, np.full((self.height, self.width), 255, dtype=np.uint8)])
            target_layer = "reference"
            eff_opacity = _clamp01(0.28 if opacity is None else opacity)

        idx = self._find_idx(target_layer)
        if idx < 0:
            self.create_layer(target_layer, mix_mode="normal", opacity=eff_opacity)
            idx = self._find_idx(target_layer)
        else:
            self.layers[idx].opacity = eff_opacity
            self.layers[idx].visible = True

        self._np_to_layer(self.layers[idx].ptr, rgba)
        self._mark_dirty(idx)
        if mode == "lineart":
            self._lineart_orig_rgba = rgba.copy()
        elif mode == "base_image":
            # Place directly onto first paintable base layer for relight mode
            paint_target = next(
                (l.name for l in self.layers if l.name not in ("background", "construction", "reference", "lineart")),
                "reference",
            )
            p_idx = self._find_idx(paint_target)
            if p_idx >= 0:
                base_rgba = np.zeros((self.height, self.width, 4), dtype=np.uint8)
                base_rgba[:, :, :3] = rgb
                base_rgba[:, :, 3] = 255
                self._np_to_layer(self.layers[p_idx].ptr, base_rgba)
                self._mark_dirty(p_idx)
                self.layers[idx].visible = False

        out: dict[str, Any] = {
            **({"lineart_normalize": lineart_norm} if lineart_norm else {}),
            "layer": target_layer,
            "mode": mode,
            "opacity": self.layers[idx].opacity,
            "workflow_mode": wf.get("mode", "free"),
            "guidance": wf.get("guidance", ""),
        }
        if auto_preprocess and wf.get("auto_analyze", False):
            analysis = self.analyze_reference()
            out["regions_count"] = len(analysis.get("regions", []))
            out["palette"] = analysis.get("palette", [])
            if wf.get("lock_palette", False):
                self.harmony_lock = True
                out["harmony_lock"] = True
            if wf.get("mode") == "photo":
                pl = self.analyze_photo_lighting()
                out["photo_lighting"] = {
                    "backend": pl["backend"],
                    "zones": pl["zones"],
                    "thresholds": pl["thresholds"],
                }
        return out

    def diagnose_lineart(self, out_dir: str | Path | None = None, max_gap_px: float | None = None) -> dict[str, Any]:
        """Report broken strokes / leak risk of the loaded lineart reference. Never modifies the canvas."""
        from engine.lineart_diagnostics import diagnose

        if self._ref_rgb is None:
            raise ValueError("No reference image loaded. Call `reference --mode lineart` first.")
        d = Path(out_dir) if out_dir else None
        return diagnose(
            self._ref_rgb,
            max_gap_px=max_gap_px,
            overlay_path=(d / "lineart_gaps.png") if d else None,
            closed_path=(d / "lineart_closed.png") if d else None,
        )

    def analyze_photo_lighting(self, out_dir: str | Path | None = None) -> dict[str, Any]:
        """Decompose loaded photo reference into Albedo, Shading, and 4 paintable Notan zones."""
        if self._ref_rgb is None:
            raise ValueError("No reference image loaded. Call `reference` first.")
        from .photo_lighting import decompose_photo_lighting

        res = decompose_photo_lighting(self._ref_rgb)
        self._zone_masks = res["zones"]
        self._photo_lighting = res
        saved: dict[str, str] = {}
        if out_dir is not None:
            od = Path(out_dir)
            od.mkdir(parents=True, exist_ok=True)
            for key, fname in (("albedo_rgb", "ref_albedo.png"), ("shading_rgb", "ref_shading.png"), ("notan_rgb", "ref_notan.png")):
                p = od / fname
                Image.fromarray(res[key]).save(p)
                saved[key] = str(p)
        return {
            "backend": res["backend"],
            "zones": list(res["zones"].keys()),
            "thresholds": res["thresholds"],
            "files": saved,
        }

    def _fit_oil_pigment_recipe(self, target_rgb: list[int]) -> tuple[dict[str, float], list[int]]:
        """Project an RGB color onto a sparse non-negative OIL_PIGMENTS recipe via projected least-squares."""
        names = list(OIL_PIGMENTS.keys())
        P = np.array([OIL_PIGMENTS[n] for n in names], dtype=np.float32).T / 255.0  # (3, K)
        t = np.array(target_rgb[:3], dtype=np.float32) / 255.0
        # Add sum-to-1 row for convex-combination bias
        A = np.vstack([P, np.ones((1, len(names)), dtype=np.float32) * 0.8])
        b = np.concatenate([t, [0.8]])
        w, *_ = np.linalg.lstsq(A, b, rcond=None)
        for _ in range(4):
            w = np.maximum(w, 0.0)
            keep = w > 0.04
            if not np.any(keep):
                dists = np.linalg.norm(P - t[:, None], axis=0)
                w = np.zeros_like(w)
                w[int(np.argmin(dists))] = 1.0
                break
            w_sub, *_ = np.linalg.lstsq(A[:, keep], b, rcond=None)
            w = np.zeros_like(w)
            w[keep] = np.maximum(w_sub, 0.0)
        tot = float(np.sum(w))
        if tot <= 1e-6:
            return {"raw_umber": 1.0}, OIL_PIGMENTS["raw_umber"]
        w = w / tot
        # Keep top 4 pigments for clean painter-like recipes
        top_idx = np.argsort(-w)[:4]
        recipe = {names[int(i)]: round(float(w[int(i)]), 2) for i in top_idx if w[int(i)] >= 0.05}
        if not recipe:
            best = int(np.argmax(w))
            recipe = {names[best]: 1.0}
        mixed = self.mix_pigments(recipe)
        return recipe, mixed

    def analyze_reference(
        self,
        n_colors: int = 8,
        n_contours: int = 24,
        preview_path: str | None = None,
        method: str = "auto",
        max_regions: int = 240,
    ) -> dict[str, Any]:
        """Extract OIL_PIGMENTS palette, contours, and selectable regions using a chosen method."""
        if self._ref_rgb is None:
            raise ValueError("No reference image loaded. Call `reference` first.")

        rgb = self._ref_rgb
        hh, ww = rgb.shape[:2]

        # 1. K-means dominant color extraction -> OIL_PIGMENTS recipes
        small = cv2.resize(rgb, (160, max(64, int(160 * hh / max(1, ww)))), interpolation=cv2.INTER_AREA)
        samples = small.reshape(-1, 3).astype(np.float32)
        k = max(3, min(12, int(n_colors)))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
        _, labels, centers = cv2.kmeans(samples, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        counts = np.bincount(labels.flatten(), minlength=k)
        palette: list[dict[str, Any]] = []
        for idx in range(k):
            c_rgb = [int(round(v)) for v in centers[idx]]
            lum = round((0.299 * c_rgb[0] + 0.587 * c_rgb[1] + 0.114 * c_rgb[2]) / 255.0, 3)
            recipe, oil_rgb = self._fit_oil_pigment_recipe(c_rgb)
            palette.append({
                "index": idx,
                "ref_rgb": c_rgb,
                "oil_rgb": oil_rgb,
                "luminance": lum,
                "share": round(float(counts[idx]) / max(1, len(samples)), 3),
                "recipe": recipe,
            })
        palette.sort(key=lambda x: x["luminance"])
        for i, p in enumerate(palette):
            p["index"] = i

        # 2. Structural contour extraction via Focus + Color-Delta (or direct skeleton for line art)
        from engine.line_vector import LineVectorPainterEngine, _bridge_chain_gaps, _trace_skeleton_chains

        is_sketch = LineVectorPainterEngine._is_line_art(rgb)
        if is_sketch:
            focus_map = np.ones((hh, ww), dtype=np.float32)
            edge_mask = LineVectorPainterEngine._extract_lines_direct(rgb)
        else:
            focus_map = LineVectorPainterEngine._compute_focus_map(rgb)
            focus_edges = LineVectorPainterEngine._extract_focus_canny(rgb, focus_map, detail_level=4)
            color_edges = LineVectorPainterEngine._extract_color_delta_mask(rgb, focus_map, detail_level=4)
            edge_mask = np.maximum(focus_edges, color_edges)

        chains = _trace_skeleton_chains(edge_mask, min_len=max(10, int(0.025 * min(ww, hh))))
        chains = _bridge_chain_gaps(chains, max_gap_px=14.0, min_cos=0.45)
        scored: list[tuple[float, float, list[list[float]], list[float]]] = []
        for chain in chains:
            pts_px = chain.astype(np.float32)  # already (x, y)
            arc = float(cv2.arcLength(pts_px.reshape(-1, 1, 2), False))
            if arc < 0.05 * min(ww, hh):
                continue
            eps = max(2.0, 0.008 * arc)
            approx = cv2.approxPolyDP(pts_px.reshape(-1, 1, 2), eps, False).reshape(-1, 2)
            if len(approx) < 2:
                continue
            if len(approx) > 18:
                step = max(1, len(approx) // 16)
                approx = approx[::step]
            pts = [[round(float(px) / ww, 4), round(float(py) / hh, 4)] for px, py in approx]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            bbox = [round(min(xs), 3), round(min(ys), 3), round(max(xs), 3), round(max(ys), 3)]
            # Score by arc length weighted by focal saliency
            cx_i = max(0, min(ww - 1, int(round(float(np.mean(xs)) * ww))))
            cy_i = max(0, min(hh - 1, int(round(float(np.mean(ys)) * hh))))
            f_weight = 0.65 + 0.7 * float(focus_map[cy_i, cx_i])
            scored.append((arc * f_weight, arc, pts, bbox))
        scored.sort(key=lambda item: -item[0])
        contours = [
            {"id": i, "length_px": round(arc, 1), "bbox": bbox, "points": pts}
            for i, (_, arc, pts, bbox) in enumerate(scored[:max(1, int(n_contours))])
        ]

        # 3. Pixel-exact regions via agent-selected or auto-dispatched method
        from engine.region_segmenter import color_regions, extract_semantic_masks, trapped_ball_regions

        eff_method = ("trapped_ball" if is_sketch else "color_regions") if method == "auto" else method
        valid_methods = {"trapped_ball", "color_regions", "sam2", "legacy_cv"}
        if eff_method not in valid_methods:
            raise ValueError(f"Unknown analyze_reference method '{method}'. Expected auto|{ '|'.join(sorted(valid_methods)) }")

        total_px = float(ww * hh)
        min_area = max(32, int(total_px * 0.00003))
        raw_regions: list[tuple[float, np.ndarray, dict[str, Any]]] = []

        def _collect_region(comp_mask: np.ndarray, area: int, bx: int, by: int, bw: int, bh: int) -> None:
            area_ratio = area / max(1.0, total_px)
            cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                return
            main_cnt = max(cnts, key=cv2.contourArea)
            peri = float(cv2.arcLength(main_cnt, True))
            approx = cv2.approxPolyDP(main_cnt, max(1.2, 0.004 * peri), True).reshape(-1, 2)
            if len(approx) < 3:
                return
            if len(approx) > 48:
                approx = approx[:: max(1, len(approx) // 40)]
            poly = [[round(float(px) / ww, 4), round(float(py) / hh, 4)] for px, py in approx]
            dist = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 3)
            _, _, _, max_loc = cv2.minMaxLoc(dist)
            lx_n = round(float(max_loc[0]) / ww, 4)
            ly_n = round(float(max_loc[1]) / hh, 4)
            raw_regions.append((
                area_ratio,
                comp_mask,
                {
                    "id": 0,
                    "area_ratio": round(area_ratio, 5),
                    "center": [lx_n, ly_n],
                    "bbox": [round(bx / ww, 3), round(by / hh, 3), round((bx + bw) / ww, 3), round((by + bh) / hh, 3)],
                    "polygon": poly,
                },
            ))

        def _collect_bool(mask_b: np.ndarray) -> None:
            ys, xs = np.where(mask_b)
            if len(ys) == 0:
                return
            bx, by = int(xs.min()), int(ys.min())
            bw, bh = int(xs.max() - bx + 1), int(ys.max() - by + 1)
            _collect_region(mask_b.astype(np.uint8), int(len(ys)), bx, by, bw, bh)

        sealed = np.zeros((hh, ww), dtype=np.uint8)
        if eff_method == "trapped_ball":
            tb_sealed, tb_masks = trapped_ball_regions(rgb, min_area=max(20, int(total_px * 0.00002)))
            sealed = tb_sealed.astype(np.uint8)
            self._ref_sealed_mask = tb_sealed
            for cm in tb_masks:
                _collect_bool(cm)
        elif eff_method == "color_regions":
            for cm in color_regions(rgb, min_area=max(48, int(total_px * 0.00005))):
                _collect_bool(cm)
        elif eff_method == "sam2":
            for cm in extract_semantic_masks(rgb):
                _collect_bool(cm)
        else:
            # legacy_cv: Pass 1 contrast CC + Pass 2 endpoint bridge + Pass 3 SAM2 residual
            gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            if is_sketch:
                sealed = (gray_u8 < 205).astype(np.uint8)
                sealed = cv2.morphologyEx(sealed, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            else:
                sealed_edges = cv2.dilate((edge_mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
                sealed = np.maximum(sealed_edges, (gray_u8 < 115).astype(np.uint8))
                sealed = cv2.morphologyEx(sealed, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            sealed[0:2, :] = 1
            sealed[max(0, hh - 5) :, :] = 1
            sealed[:, 0:2] = 1
            sealed[:, max(0, ww - 2) :] = 1
            self._ref_sealed_mask = sealed > 0
            interior = (sealed == 0).astype(np.uint8)
            num_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(interior, connectivity=4)
            outer_bg_ids: set[int] = set()
            for cc_id in range(1, num_cc):
                area = int(stats_cc[cc_id, cv2.CC_STAT_AREA])
                area_ratio = area / max(1.0, total_px)
                bx = int(stats_cc[cc_id, cv2.CC_STAT_LEFT])
                by = int(stats_cc[cc_id, cv2.CC_STAT_TOP])
                bw = int(stats_cc[cc_id, cv2.CC_STAT_WIDTH])
                if area_ratio > 0.35 or (by <= 3 and (bx <= 3 or bx + bw >= ww - 3) and area_ratio > 0.14):
                    outer_bg_ids.add(cc_id)
            for cc_id in range(1, num_cc):
                if cc_id in outer_bg_ids:
                    continue
                area = int(stats_cc[cc_id, cv2.CC_STAT_AREA])
                if area < min_area or area / max(1.0, total_px) > 0.38:
                    continue
                _collect_region(
                    (labels_cc == cc_id).astype(np.uint8),
                    area,
                    int(stats_cc[cc_id, cv2.CC_STAT_LEFT]),
                    int(stats_cc[cc_id, cv2.CC_STAT_TOP]),
                    int(stats_cc[cc_id, cv2.CC_STAT_WIDTH]),
                    int(stats_cc[cc_id, cv2.CC_STAT_HEIGHT]),
                )
            if outer_bg_ids:
                from skimage.morphology import skeletonize

                outer_bg_mask = np.isin(labels_cc, list(outer_bg_ids))
                sealed_coarse = sealed.copy()
                skel = skeletonize(sealed > 0).astype(np.uint8)
                k8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.int16)
                nbrs = cv2.filter2D(skel.astype(np.int16), cv2.CV_16S, k8, borderType=cv2.BORDER_CONSTANT)
                ep_ys, ep_xs = np.where((skel == 1) & (nbrs == 1))
                if len(ep_xs) >= 2:
                    outer_dil = cv2.dilate(outer_bg_mask.astype(np.uint8), np.ones((5, 5), np.uint8))
                    valid_ep = outer_dil[ep_ys, ep_xs] > 0
                    ep_pts = np.stack([ep_xs[valid_ep], ep_ys[valid_ep]], axis=1)
                    if 2 <= len(ep_pts) <= 1200:
                        max_gap = max(28.0, 0.062 * float(min(ww, hh)))
                        dists = np.linalg.norm(ep_pts[:, None, :] - ep_pts[None, :, :], axis=2)
                        iu, ju = np.where((dists >= 3.0) & (dists <= max_gap) & np.triu(np.ones((len(ep_pts), len(ep_pts)), dtype=bool), k=1))
                        used_ep: set[int] = set()
                        for idx_p in np.argsort(dists[iu, ju]):
                            i_ep, j_ep = int(iu[idx_p]), int(ju[idx_p])
                            if i_ep in used_ep or j_ep in used_ep:
                                continue
                            mx = (int(ep_pts[i_ep, 0]) + int(ep_pts[j_ep, 0])) // 2
                            my = (int(ep_pts[i_ep, 1]) + int(ep_pts[j_ep, 1])) // 2
                            if outer_bg_mask[my, mx]:
                                cv2.line(sealed_coarse, (int(ep_pts[i_ep, 0]), int(ep_pts[i_ep, 1])), (int(ep_pts[j_ep, 0]), int(ep_pts[j_ep, 1])), 1, thickness=2)
                                used_ep.update((i_ep, j_ep))
                sealed_coarse = cv2.morphologyEx(sealed_coarse, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
                sealed_coarse[0:2, :] = 1
                sealed_coarse[max(0, hh - 5) :, :] = 1
                sealed_coarse[:, 0:2] = 1
                sealed_coarse[:, max(0, ww - 2) :] = 1
                interior2 = ((sealed_coarse == 0) & outer_bg_mask).astype(np.uint8)
                num_cc2, labels_cc2, stats_cc2, _ = cv2.connectedComponentsWithStats(interior2, connectivity=4)
                min_area_p2 = max(min_area * 3, 120)
                for cc_id in range(1, num_cc2):
                    area = int(stats_cc2[cc_id, cv2.CC_STAT_AREA])
                    if area < min_area_p2 or area / max(1.0, total_px) > 0.25:
                        continue
                    _collect_region(
                        (labels_cc2 == cc_id).astype(np.uint8),
                        area,
                        int(stats_cc2[cc_id, cv2.CC_STAT_LEFT]),
                        int(stats_cc2[cc_id, cv2.CC_STAT_TOP]),
                        int(stats_cc2[cc_id, cv2.CC_STAT_WIDTH]),
                        int(stats_cc2[cc_id, cv2.CC_STAT_HEIGHT]),
                    )

        # AI residual recovery for legacy_cv, or when trapped_ball found very few enclosed regions
        if eff_method == "legacy_cv" or (eff_method == "trapped_ball" and len(raw_regions) < 6):
            claimed = sealed > 0
            for _, cm, _ in raw_regions:
                claimed |= cm > 0
            min_area_p3 = max(min_area * 4, 200)
            rgb_for_ai = rgb.copy() if is_sketch else rgb
            if is_sketch:
                rgb_for_ai[0:2, :] = 24
                rgb_for_ai[max(0, hh - 2) :, :] = 24
                rgb_for_ai[:, 0:2] = 24
                rgb_for_ai[:, max(0, ww - 2) :] = 24
            for ai_mask in extract_semantic_masks(rgb_for_ai):
                residual = (ai_mask & (~claimed)).astype(np.uint8)
                if int(np.sum(residual)) < min_area_p3:
                    continue
                num_cc3, labels_cc3, stats_cc3, _ = cv2.connectedComponentsWithStats(residual, connectivity=4)
                for cc_id in range(1, num_cc3):
                    area = int(stats_cc3[cc_id, cv2.CC_STAT_AREA])
                    area_ratio = area / max(1.0, total_px)
                    if area < min_area_p3 or area_ratio > 0.24:
                        continue
                    bx, by = int(stats_cc3[cc_id, cv2.CC_STAT_LEFT]), int(stats_cc3[cc_id, cv2.CC_STAT_TOP])
                    bw, bh = int(stats_cc3[cc_id, cv2.CC_STAT_WIDTH]), int(stats_cc3[cc_id, cv2.CC_STAT_HEIGHT])
                    touches_edges = int(by <= 1) + int(bx <= 1) + int(bx + bw >= ww - 1)
                    if touches_edges >= 2 and area_ratio > 0.10:
                        continue
                    comp_mask3 = (labels_cc3 == cc_id).astype(np.uint8)
                    _collect_region(comp_mask3, area, bx, by, bw, bh)
                    claimed |= comp_mask3 > 0

        raw_regions.sort(key=lambda item: -item[0])
        regions = []
        self._region_masks = {}
        self._ref_sealed_mask = None
        dilate_k = np.ones((3, 3), np.uint8)
        for r_idx, (_, comp_mask, reg) in enumerate(raw_regions[: max(16, int(max_regions))]):
            reg["id"] = r_idx
            regions.append(reg)
            self._region_masks[r_idx] = cv2.dilate(comp_mask, dilate_k, iterations=1).astype(np.float32)[..., None]

        result = {
            "width": ww,
            "height": hh,
            "method_used": eff_method,
            "palette": palette,
            "contours": contours,
            "regions": regions,
        }
        self._ref_analysis = result

        if preview_path:
            vis = (rgb.astype(np.float32) * 0.45 + 255.0 * 0.55).astype(np.uint8)
            region_colors = [
                (235, 130, 60), (80, 175, 235), (120, 200, 110), (215, 110, 185),
                (235, 185, 70), (110, 130, 230), (90, 205, 195), (225, 95, 105),
            ]
            # Tint pixel-exact region masks cleanly onto vis
            vis_f = vis.astype(np.float32)
            for reg in regions:
                rm = self._region_masks.get(reg["id"])
                if rm is None:
                    continue
                col = np.array(region_colors[reg["id"] % len(region_colors)], dtype=np.float32)
                m2d = rm[:, :, 0] > 0.5
                vis_f[m2d] = vis_f[m2d] * 0.68 + col * 0.32
            vis = np.clip(vis_f, 0, 255).astype(np.uint8)
            pil_vis = Image.fromarray(vis, mode="RGB")
            draw = ImageDraw.Draw(pil_vis, "RGBA")
            for reg in regions:
                cx_r, cy_r = reg["center"][0] * ww, reg["center"][1] * hh
                lbl = f"R{reg['id']}"
                bw_l = 12 if reg["id"] < 10 else (16 if reg["id"] < 100 else 22)
                draw.rectangle([(cx_r - bw_l // 2 - 2, cy_r - 6), (cx_r + bw_l // 2 + 4, cy_r + 6)], fill=(30, 30, 38, 200))
                draw.text((cx_r - bw_l // 2, cy_r - 6), lbl, fill=(255, 250, 240, 255))
            for c in contours:
                px_pts = [(p[0] * ww, p[1] * hh) for p in c["points"]]
                if len(px_pts) >= 2:
                    draw.line(px_pts, fill=(20, 90, 200, 180), width=1)
            pil_vis_grid = self._overlay_coord_grid(pil_vis)
            # Append palette strip at bottom
            sw_h = 54
            strip = Image.new("RGB", (ww, hh + sw_h), (28, 28, 32))
            strip.paste(pil_vis_grid, (0, 0))
            sdraw = ImageDraw.Draw(strip)
            sw_w = max(1, ww // max(1, len(palette)))
            for idx, p in enumerate(palette):
                x0 = idx * sw_w
                sdraw.rectangle([(x0 + 2, hh + 4), (x0 + sw_w - 2, hh + sw_h - 18)], fill=tuple(p["oil_rgb"]))
                sdraw.text((x0 + 6, hh + sw_h - 15), f"#{idx} L={p['luminance']:.2f}", fill=(230, 230, 230))
            Path(preview_path).parent.mkdir(parents=True, exist_ok=True)
            strip.save(preview_path)
            result["preview_path"] = str(preview_path)

            # Generate zoomed detail map (ref_structure_zoom.png) for small/focal regions
            small_regs = [r for r in regions if 0.0001 <= r["area_ratio"] <= 0.025]
            if small_regs:
                zx0 = max(0.0, min(r["bbox"][0] for r in small_regs) - 0.06)
                zy0 = max(0.0, min(r["bbox"][1] for r in small_regs) - 0.06)
                zx1 = min(1.0, max(r["bbox"][2] for r in small_regs) + 0.06)
                zy1 = min(1.0, max(r["bbox"][3] for r in small_regs) + 0.06)
                px0, py0 = int(zx0 * ww), int(zy0 * hh)
                px1, py1 = max(px0 + 64, int(zx1 * ww)), max(py0 + 64, int(zy1 * hh))
                crop = pil_vis.crop((px0, py0, px1, py1))
                cw, ch = crop.size
                zoom_img = crop.resize((cw * 2, ch * 2), Image.Resampling.LANCZOS)
                zoom_path = str(Path(preview_path).with_name("ref_structure_zoom.png"))
                zoom_img.save(zoom_path)
                result["zoom_preview_path"] = zoom_path

        return result

    def mix_pigments(self, recipe: dict[str, float]) -> list[int]:
        """Mix named oil pigments (OIL_PIGMENTS) using Kubelka-Munk subtractive optics."""
        total = sum(max(0.0, float(w)) for w in recipe.values())
        if total <= 1e-6:
            return [128, 128, 128]
        acc_rgb: np.ndarray | None = None
        acc_w = 0.0
        for name, w in recipe.items():
            wt = max(0.0, float(w))
            if wt <= 0.0:
                continue
            col = OIL_PIGMENTS.get(name)
            if col is None:
                raise ValueError(f"Unknown pigment '{name}'. Available: {list(OIL_PIGMENTS.keys())}")
            rgb = np.array(col, dtype=np.float32)[None, None, :] / 255.0
            if acc_rgb is None:
                acc_rgb = rgb
                acc_w = wt
            else:
                frac = np.array([[[wt / (acc_w + wt)]]], dtype=np.float32)
                acc_rgb = _km_pigment_mix(acc_rgb, rgb, frac)
                acc_w += wt
        assert acc_rgb is not None
        out = np.clip(acc_rgb[0, 0] * 255.0, 0, 255).astype(int).tolist()
        return self._harmonize_color(out)

