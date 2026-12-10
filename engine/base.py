from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterator


@dataclass
class StrokeEvent:
    """Unified normalized stroke event sent to the web canvas."""

    step: int
    total_steps: int
    layer: int
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0
    theta: float = 0.0  # radians
    color: tuple[int, int, int] = (255, 255, 255)  # 0-255 RGB
    alpha: float = 1.0
    brush_type: str = "horizontal"  # "vertical" | "horizontal" | "bezier"
    primitive: str = "brush"  # "brush" | "bezier" | "polygon" | "fill"
    bezier: tuple[float, float, float, float, float, float] | None = None  # (x0, y0, cx, cy, x1, y1)
    # Reserved fields for multi-stage human-like painting (Stage 1~3)
    stage: str = "detail"  # "sketch" | "refine" | "base_color" | "shading" | "detail"
    points: list[tuple[float, float]] | None = None  # polygon / multi-point path vertices
    meta: dict[str, Any] | None = None  # optional pressure / region / semantic tags

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "stroke",
            **asdict(self),
        }


@dataclass
class PaintRequest:
    """Unified request supporting image imitation, line art, layered painting, and prompt creation."""

    image_path: str | None = None
    prompt: str | None = None
    mode: str = "imitate"  # "imitate" | "line_art" | "layered_paint" | "vlm_create"
    max_size: int = 512
    max_layers: int | None = None
    stages: list[str] | None = None  # e.g. ["sketch", "refine", "base_color", "shading"]
    extra: dict[str, Any] | None = None


@dataclass
class VLMDirective:
    """Structured planning or critique directive produced by a VLM Director (e.g., Qwen3.5-9B)."""

    stage: str
    summary: str
    regions: list[dict[str, Any]]
    done: bool = False


class VLMDirector:
    """Abstract interface for future VLM-driven closed-loop painting without diffusion."""

    def plan(
        self,
        prompt: str,
        canvas_size: tuple[int, int] = (1024, 1024),
    ) -> VLMDirective:
        raise NotImplementedError("VLMDirector.plan is reserved for future VLM integration.")

    def critique(
        self,
        prompt: str,
        canvas_image_path: str,
        history: list[VLMDirective] | None = None,
    ) -> VLMDirective:
        raise NotImplementedError("VLMDirector.critique is reserved for future VLM integration.")


class PainterEngine:
    """Abstract base interface for stroke-based painting engines."""

    supports_prompt: bool = False
    supported_stages: tuple[str, ...] = ("detail",)

    def paint(self, request: PaintRequest) -> list[StrokeEvent]:
        """Unified entry point for future multi-modal and multi-stage engines."""
        if request.image_path is None:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not support prompt-only creation yet."
            )
        return self.generate_strokes(
            image_path=request.image_path,
            max_size=request.max_size,
            max_layers=request.max_layers,
        )

    def generate_strokes(
        self,
        image_path: str,
        max_size: int = 512,
        max_layers: int | None = None,
    ) -> list[StrokeEvent]:
        raise NotImplementedError

    def iter_strokes(
        self,
        image_path: str,
        max_size: int = 512,
        max_layers: int | None = None,
    ) -> Iterator[StrokeEvent]:
        yield from self.generate_strokes(
            image_path=image_path,
            max_size=max_size,
            max_layers=max_layers,
        )
