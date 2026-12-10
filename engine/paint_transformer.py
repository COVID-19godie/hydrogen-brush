from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from engine.base import PainterEngine, StrokeEvent

_PT_INFERENCE_DIR = Path(__file__).resolve().parent.parent / "third_party" / "PaintTransformer" / "inference"
if str(_PT_INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(_PT_INFERENCE_DIR))

import network as pt_network  # type: ignore  # noqa: E402
import morphology as pt_morphology  # type: ignore  # noqa: E402


def _select_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_img_tensor(
    img_path: str,
    img_type: str = "RGB",
    max_size: int | None = None,
    target_size: int | None = None,
) -> tuple[torch.Tensor, int, int]:
    img = Image.open(img_path).convert(img_type)
    if target_size is not None and max(img.size) != target_size:
        scale = target_size / max(img.size)
        new_w = max(1, round(img.size[0] * scale))
        new_h = max(1, round(img.size[1] * scale))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    elif max_size is not None and max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    w, h = img.size
    arr = np.array(img)
    if arr.ndim == 2:
        arr = np.expand_dims(arr, axis=-1)
    arr = arr.transpose((2, 0, 1))
    tensor = torch.from_numpy(arr).unsqueeze(0).float() / 255.0
    return tensor, h, w


def _pad_square(img: torch.Tensor, target_size: int) -> tuple[torch.Tensor, int, int]:
    b, c, h, w = img.shape
    pad_h = (target_size - h) // 2
    pad_w = (target_size - w) // 2
    rem_h = (target_size - h) % 2
    rem_w = (target_size - w) % 2
    img = torch.cat(
        [
            torch.zeros((b, c, pad_h, w), device=img.device),
            img,
            torch.zeros((b, c, pad_h + rem_h, w), device=img.device),
        ],
        dim=-2,
    )
    img = torch.cat(
        [
            torch.zeros((b, c, target_size, pad_w), device=img.device),
            img,
            torch.zeros((b, c, target_size, pad_w + rem_w), device=img.device),
        ],
        dim=-1,
    )
    return img, pad_h, pad_w


def _param2stroke(param: torch.Tensor, H: int, W: int, meta_brushes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    meta_brushes_resize = F.interpolate(meta_brushes, (H, W))
    b = param.shape[0]
    param_list = torch.split(param, 1, dim=1)
    x0, y0, w, h, theta = [item.squeeze(-1) for item in param_list[:5]]
    R, G, B = param_list[5:]
    pi = math.pi
    sin_theta = torch.sin(pi * theta)
    cos_theta = torch.cos(pi * theta)

    index = torch.zeros((b,), device=param.device, dtype=torch.long)
    index[h <= w] = 1
    brush = meta_brushes_resize[index]

    warp_00 = cos_theta / w
    warp_01 = sin_theta * H / (W * w)
    warp_02 = (1 - 2 * x0) * cos_theta / w + (1 - 2 * y0) * sin_theta * H / (W * w)
    warp_10 = -sin_theta * W / (H * h)
    warp_11 = cos_theta / h
    warp_12 = (1 - 2 * y0) * cos_theta / h - (1 - 2 * x0) * sin_theta * W / (H * h)
    warp = torch.stack(
        [
            torch.stack([warp_00, warp_01, warp_02], dim=1),
            torch.stack([warp_10, warp_11, warp_12], dim=1),
        ],
        dim=1,
    )
    grid = F.affine_grid(warp, [b, 3, H, W], align_corners=False)
    brush = F.grid_sample(brush, grid, align_corners=False)
    alphas = (brush > 0).float().repeat(1, 3, 1, 1)
    brush = brush.repeat(1, 3, 1, 1)
    color_map = torch.cat([R, G, B], dim=1).unsqueeze(-1).unsqueeze(-1).repeat(1, 1, H, W)
    foreground = pt_morphology.dilation(brush * color_map)
    alphas = pt_morphology.erosion(alphas)
    return foreground, alphas


def _render_layer_parallel(
    param: torch.Tensor,
    decision: torch.Tensor,
    meta_brushes: torch.Tensor,
    cur_canvas: torch.Tensor,
) -> torch.Tensor:
    b, h, w, s, _ = param.shape
    param_flat = param.view(-1, 8).contiguous()
    decision_flat = decision.view(-1).contiguous().bool()
    H, W = cur_canvas.shape[-2:]
    is_odd_y = h % 2 == 1
    is_odd_x = w % 2 == 1
    patch_size_y = 2 * H // h
    patch_size_x = 2 * W // w

    even_idx_y = torch.arange(0, h, 2, device=cur_canvas.device)
    even_idx_x = torch.arange(0, w, 2, device=cur_canvas.device)
    odd_idx_y = torch.arange(1, h, 2, device=cur_canvas.device)
    odd_idx_x = torch.arange(1, w, 2, device=cur_canvas.device)

    ey_ex_y, ey_ex_x = torch.meshgrid([even_idx_y, even_idx_x], indexing="ij")
    oy_ox_y, oy_ox_x = torch.meshgrid([odd_idx_y, odd_idx_x], indexing="ij")
    oy_ex_y, oy_ex_x = torch.meshgrid([odd_idx_y, even_idx_x], indexing="ij")
    ey_ox_y, ey_ox_x = torch.meshgrid([even_idx_y, odd_idx_x], indexing="ij")

    cur_canvas = F.pad(
        cur_canvas,
        [patch_size_x // 4, patch_size_x // 4, patch_size_y // 4, patch_size_y // 4, 0, 0, 0, 0],
    )
    foregrounds = torch.zeros(param_flat.shape[0], 3, patch_size_y, patch_size_x, device=cur_canvas.device)
    alphas = torch.zeros(param_flat.shape[0], 3, patch_size_y, patch_size_x, device=cur_canvas.device)
    if decision_flat.any():
        active_indices = torch.nonzero(decision_flat, as_tuple=False).squeeze(-1)
        chunk_size = 64
        for start in range(0, active_indices.shape[0], chunk_size):
            idx = active_indices[start : start + chunk_size]
            vf, va = _param2stroke(param_flat[idx], patch_size_y, patch_size_x, meta_brushes)
            foregrounds[idx] = vf
            alphas[idx] = va

    foregrounds = foregrounds.view(-1, h, w, s, 3, patch_size_y, patch_size_x).contiguous()
    alphas = alphas.view(-1, h, w, s, 3, patch_size_y, patch_size_x).contiguous()
    decision_v = decision_flat.view(-1, h, w, s, 1, 1, 1).contiguous()

    def partial_render(this_canvas: torch.Tensor, coord_y: torch.Tensor, coord_x: torch.Tensor) -> torch.Tensor:
        canvas_patch = F.unfold(
            this_canvas,
            (patch_size_y, patch_size_x),
            stride=(patch_size_y // 2, patch_size_x // 2),
        )
        canvas_patch = canvas_patch.view(b, 3, patch_size_y, patch_size_x, h, w).permute(0, 4, 5, 1, 2, 3).contiguous()
        selected = canvas_patch[:, coord_y, coord_x]
        sf = foregrounds[:, coord_y, coord_x]
        sa = alphas[:, coord_y, coord_x]
        sd = decision_v[:, coord_y, coord_x]
        for i in range(s):
            selected = sf[:, :, :, i] * sa[:, :, :, i] * sd[:, :, :, i] + selected * (1 - sa[:, :, :, i] * sd[:, :, :, i])
        out = selected.permute(0, 3, 1, 4, 2, 5).contiguous()
        return out.view(b, 3, out.shape[2] * patch_size_y, out.shape[4] * patch_size_x).contiguous()

    if even_idx_y.shape[0] > 0 and even_idx_x.shape[0] > 0:
        canvas = partial_render(cur_canvas, ey_ex_y, ey_ex_x)
        if not is_odd_y:
            canvas = torch.cat([canvas, cur_canvas[:, :, -patch_size_y // 2 :, : canvas.shape[3]]], dim=2)
        if not is_odd_x:
            canvas = torch.cat([canvas, cur_canvas[:, :, : canvas.shape[2], -patch_size_x // 2 :]], dim=3)
        cur_canvas = canvas

    if odd_idx_y.shape[0] > 0 and odd_idx_x.shape[0] > 0:
        canvas = partial_render(cur_canvas, oy_ox_y, oy_ox_x)
        canvas = torch.cat([cur_canvas[:, :, : patch_size_y // 2, -canvas.shape[3] :], canvas], dim=2)
        canvas = torch.cat([cur_canvas[:, :, -canvas.shape[2] :, : patch_size_x // 2], canvas], dim=3)
        if is_odd_y:
            canvas = torch.cat([canvas, cur_canvas[:, :, -patch_size_y // 2 :, : canvas.shape[3]]], dim=2)
        if is_odd_x:
            canvas = torch.cat([canvas, cur_canvas[:, :, : canvas.shape[2], -patch_size_x // 2 :]], dim=3)
        cur_canvas = canvas

    if odd_idx_y.shape[0] > 0 and even_idx_x.shape[0] > 0:
        canvas = partial_render(cur_canvas, oy_ex_y, oy_ex_x)
        canvas = torch.cat([cur_canvas[:, :, : patch_size_y // 2, : canvas.shape[3]], canvas], dim=2)
        if is_odd_y:
            canvas = torch.cat([canvas, cur_canvas[:, :, -patch_size_y // 2 :, : canvas.shape[3]]], dim=2)
        if not is_odd_x:
            canvas = torch.cat([canvas, cur_canvas[:, :, : canvas.shape[2], -patch_size_x // 2 :]], dim=3)
        cur_canvas = canvas

    if even_idx_y.shape[0] > 0 and odd_idx_x.shape[0] > 0:
        canvas = partial_render(cur_canvas, ey_ox_y, ey_ox_x)
        canvas = torch.cat([cur_canvas[:, :, : canvas.shape[2], : patch_size_x // 2], canvas], dim=3)
        if not is_odd_y:
            canvas = torch.cat([canvas, cur_canvas[:, :, -patch_size_y // 2 :, -canvas.shape[3] :]], dim=2)
        if is_odd_x:
            canvas = torch.cat([canvas, cur_canvas[:, :, : canvas.shape[2], -patch_size_x // 2 :]], dim=3)
        cur_canvas = canvas

    return cur_canvas[:, :, patch_size_y // 4 : -patch_size_y // 4, patch_size_x // 4 : -patch_size_x // 4]


class PaintTransformerEngine(PainterEngine):
    """Wraps PaintTransformer pretrained weights to emit normalized StrokeEvents."""

    def __init__(self, weights_path: str, brush_dir: str, device: str = "auto") -> None:
        self.device = _select_device(device)
        self.patch_size = 32
        self.stroke_num = 8

        self.net_g = pt_network.Painter(5, self.stroke_num, 256, 8, 3, 3).to(self.device)
        state = torch.load(weights_path, map_location=self.device)
        self.net_g.load_state_dict(state)
        self.net_g.eval()
        for p in self.net_g.parameters():
            p.requires_grad = False

        self.ort_session = None
        onnx_path = Path(weights_path).with_name("paint_transformer_netg.onnx")
        if self.device.type == "cpu" and onnx_path.exists():
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.ort_session = ort.InferenceSession(
                    str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
            except Exception:
                self.ort_session = None

        brush_path = Path(brush_dir)
        bv, _, _ = _load_img_tensor(str(brush_path / "brush_large_vertical.png"), "L")
        bh, _, _ = _load_img_tensor(str(brush_path / "brush_large_horizontal.png"), "L")
        self.meta_brushes = torch.cat([bv.to(self.device), bh.to(self.device)], dim=0)

    def _extract_layer_strokes(
        self,
        param: torch.Tensor,
        decision: torch.Tensor,
        layer: int,
        patch_num: int,
        S: int,
        pad_h: int,
        pad_w: int,
        orig_h: int,
        orig_w: int,
        shift_offset: float = 0.0,
    ) -> list[dict]:
        """Convert patch-local stroke params into global normalized [0, 1] stroke dicts."""
        _, h_patches, w_patches, s, _ = param.shape
        p_np = param[0].detach().cpu().numpy()
        d_np = decision[0].detach().cpu().numpy()
        raw_strokes: list[dict] = []

        # Paint strokes in the same 4-phase checkerboard order as param2img_serial
        phases = [
            (range(0, h_patches, 2), range(0, w_patches, 2)),
            (range(1, h_patches, 2), range(1, w_patches, 2)),
            (range(1, h_patches, 2), range(0, w_patches, 2)),
            (range(0, h_patches, 2), range(1, w_patches, 2)),
        ]
        for y_range, x_range in phases:
            for si in range(s):
                for py in y_range:
                    for px in x_range:
                        if not d_np[py, px, si]:
                            continue
                        x0_p, y0_p, w_p, h_p, theta, r, g, b = p_np[py, px, si]
                        gx = (px - 0.5 + 2.0 * float(x0_p) - shift_offset) / patch_num
                        gy = (py - 0.5 + 2.0 * float(y0_p) - shift_offset) / patch_num
                        gw = max(2.0 * float(w_p) / patch_num, 1e-4)
                        gh = max(2.0 * float(h_p) / patch_num, 1e-4)

                        ox = (gx * S - pad_w) / orig_w
                        oy = (gy * S - pad_h) / orig_h
                        ow = (gw * S) / orig_w
                        oh = (gh * S) / orig_h

                        # Skip strokes completely outside the unpadded image
                        if ox + ow < -0.1 or ox - ow > 1.1 or oy + oh < -0.1 or oy - oh > 1.1:
                            continue

                        raw_strokes.append(
                            {
                                "layer": layer,
                                "x": float(ox),
                                "y": float(oy),
                                "w": float(ow),
                                "h": float(oh),
                                "theta": float(-theta * math.pi),
                                "color": (
                                    int(np.clip(r * 255.0, 0, 255)),
                                    int(np.clip(g * 255.0, 0, 255)),
                                    int(np.clip(b * 255.0, 0, 255)),
                                ),
                                "brush_type": "vertical" if h_p > w_p else "horizontal",
                            }
                        )
        return raw_strokes

    def generate_strokes(
        self,
        image_path: str,
        max_size: int = 512,
        max_layers: int | None = None,
    ) -> list[StrokeEvent]:
        effective_max = max_size
        target_size: int | None = None
        if max_layers is not None:
            effective_max = min(max_size, self.patch_size * (2 ** max(0, max_layers - 1)))
            target_size = effective_max
        original_img, orig_h, orig_w = _load_img_tensor(
            image_path, "RGB", max_size=effective_max, target_size=target_size
        )
        original_img = original_img.to(self.device)

        K = max(math.ceil(math.log2(max(orig_h, orig_w) / self.patch_size)), 0)
        S = self.patch_size * (2 ** K)
        original_img_pad, pad_h, pad_w = _pad_square(original_img, S)
        final_result = torch.zeros((1, 3, self.patch_size, self.patch_size), device=self.device)

        collected: list[dict] = []

        with torch.no_grad():
            patch_num = 1
            for layer in range(0, K + 1):
                layer_size = self.patch_size * (2 ** layer)
                img = F.interpolate(original_img_pad, (layer_size, layer_size))
                result = F.interpolate(final_result, (layer_size, layer_size))
                img_patch = F.unfold(img, (self.patch_size, self.patch_size), stride=(self.patch_size, self.patch_size))
                result_patch = F.unfold(result, (self.patch_size, self.patch_size), stride=(self.patch_size, self.patch_size))
                patch_num = (layer_size - self.patch_size) // self.patch_size + 1

                img_patch = img_patch.permute(0, 2, 1).contiguous().view(-1, 3, self.patch_size, self.patch_size)
                result_patch = result_patch.permute(0, 2, 1).contiguous().view(-1, 3, self.patch_size, self.patch_size)

                net_batch = 256
                shape_chunks: list[torch.Tensor] = []
                decision_chunks: list[torch.Tensor] = []
                color_chunks: list[torch.Tensor] = []
                for start in range(0, img_patch.shape[0], net_batch):
                    ip_b = img_patch[start : start + net_batch]
                    rp_b = result_patch[start : start + net_batch]
                    if self.ort_session is not None:
                        sp_np, sd_np = self.ort_session.run(
                            None,
                            {
                                "img_patch": ip_b.numpy(),
                                "result_patch": rp_b.numpy(),
                            },
                        )
                        sp_b = torch.from_numpy(sp_np)
                        sd_b = torch.from_numpy(sd_np)
                    else:
                        sp_b, sd_b = self.net_g(ip_b, rp_b)
                    sd_b = pt_network.SignWithSigmoidGrad.apply(sd_b)
                    grid_b = sp_b[:, :, :2].view(ip_b.shape[0] * self.stroke_num, 1, 1, 2).contiguous()
                    img_temp_b = ip_b.unsqueeze(1).repeat(1, self.stroke_num, 1, 1, 1).view(
                        ip_b.shape[0] * self.stroke_num, 3, self.patch_size, self.patch_size
                    )
                    color_b = F.grid_sample(img_temp_b, 2 * grid_b - 1, align_corners=False).view(
                        ip_b.shape[0], self.stroke_num, 3
                    )
                    shape_chunks.append(sp_b)
                    decision_chunks.append(sd_b)
                    color_chunks.append(color_b)

                shape_param = torch.cat(shape_chunks, dim=0)
                stroke_decision = torch.cat(decision_chunks, dim=0)
                color = torch.cat(color_chunks, dim=0)
                stroke_param = torch.cat([shape_param, color], dim=-1)
                param = stroke_param.view(1, patch_num, patch_num, self.stroke_num, 8).contiguous()
                decision = stroke_decision.view(1, patch_num, patch_num, self.stroke_num).contiguous().bool()
                param[..., :2] = param[..., :2] / 2 + 0.25
                param[..., 2:4] = param[..., 2:4] / 2

                collected.extend(
                    self._extract_layer_strokes(param, decision, layer, patch_num, S, pad_h, pad_w, orig_h, orig_w)
                )
                if layer < K:
                    next_size = self.patch_size * (2 ** (layer + 1))
                    if final_result.shape[-1] != next_size:
                        final_result = F.interpolate(final_result, (next_size, next_size))
                    final_result = _render_layer_parallel(param, decision, self.meta_brushes, final_result)

        total = len(collected)
        return [
            StrokeEvent(
                step=i + 1,
                total_steps=total,
                layer=s["layer"],
                x=s["x"],
                y=s["y"],
                w=s["w"],
                h=s["h"],
                theta=s["theta"],
                color=s["color"],
                alpha=1.0,
                brush_type=s["brush_type"],
            )
            for i, s in enumerate(collected)
        ]
