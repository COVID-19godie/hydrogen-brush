from __future__ import annotations

import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine.canvas_board import TimelineFrame

STAGE_LABELS = {
    "setup": "画布设定",
    "construction": "辅助线构图",
    "sketch": "起线稿",
    "base_color": "铺底色",
    "midground": "中景刻画",
    "foreground": "前景刻画",
    "lineart": "精稿勾线",
    "shading": "光影氛围",
    "refine": "局部调整",
    "final": "隐藏辅助线 · 成稿",
}

FONT_CANDIDATES = [
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _annotate_frame(frame_rgb: np.ndarray, stage: str, layer: str, note: str, font_title, font_body) -> np.ndarray:
    img = Image.fromarray(frame_rgb, mode="RGB").convert("RGBA")
    w, h = img.size
    bar_h = max(68, int(h * 0.095))
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Semi-transparent dark caption bar at the bottom
    draw.rectangle((0, h - bar_h, w, h), fill=(12, 14, 20, 195))
    stage_zh = STAGE_LABELS.get(stage, stage)
    badge = f"【{stage_zh} · {layer}】"
    draw.text((18, h - bar_h + 10), badge, font=font_title, fill=(110, 215, 255, 255))

    clean_note = (note or "").replace("\n", " ").strip()
    if clean_note:
        wrapped = textwrap.wrap(clean_note, width=48)[:2]
        y_text = h - bar_h + 34
        for line in wrapped:
            draw.text((18, y_text), line, font=font_body, fill=(238, 242, 248, 255))
            y_text += 20

    out = Image.alpha_composite(img, overlay).convert("RGB")
    return np.array(out, dtype=np.uint8)


def export_timelapse_mp4(
    timeline: list[TimelineFrame],
    final_rgb: np.ndarray,
    output_path: str | Path,
    fps: int = 8,
    hold_final_sec: float = 2.5,
) -> Path:
    """Export captured painting timeline with Gemini's thought captions to MP4 via ffmpeg."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not timeline:
        raise ValueError("Timeline is empty; nothing to export.")

    h, w, _ = final_rgb.shape
    font_title = _load_font(18)
    font_body = _load_font(15)

    frames_out: list[np.ndarray] = []
    for tf in timeline:
        rgb = tf.image_rgb
        if rgb.shape[0] != h or rgb.shape[1] != w:
            rgb = np.array(Image.fromarray(rgb).resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)
        frames_out.append(_annotate_frame(rgb, tf.stage, tf.layer, tf.note, font_title, font_body))

    # Smooth crossfade from last drafting frame (with guides) to final clean artwork (without guides)
    last_raw = timeline[-1].image_rgb
    if last_raw.shape[0] != h or last_raw.shape[1] != w:
        last_raw = np.array(Image.fromarray(last_raw).resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)
    last_rgb = last_raw.astype(np.float32)
    fin_f = final_rgb.astype(np.float32)
    fade_steps = max(4, fps // 2)
    for i in range(1, fade_steps + 1):
        alpha = i / fade_steps
        blended = np.clip((1.0 - alpha) * last_rgb + alpha * fin_f, 0, 255).astype(np.uint8)
        frames_out.append(
            _annotate_frame(blended, "final", "all", "隐藏辅助线，呈现最终成稿", font_title, font_body)
        )

    final_annotated = _annotate_frame(
        final_rgb, "final", "all", "作画完成", font_title, font_body
    )
    for _ in range(max(1, int(round(fps * hold_final_sec)))):
        frames_out.append(final_annotated)

    ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        # libx264 要求宽高为偶数：奇数尺寸（如 1150x925）直接编码会报错，这里补 1px 黑边
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw_bytes = b"".join(frame.tobytes() for frame in frames_out)
    _, stderr = proc.communicate(input=raw_bytes)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {stderr.decode('utf-8', errors='replace')}")
    return out_path
