# Modified for the anonymous study and offline replay. See NOTICE and SOURCES.json.
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

from typing import Any
from types import SimpleNamespace as DuplexConfig
from ..arms import ArmResult, ArmToolkit
from .perception import encode_image_fast


def _feedback_fast(tk: ArmToolkit, extra: dict[str, Any], config: DuplexConfig) -> ArmResult:
    """Attach requested camera/display images using fast encoding (zlib-1 PNG or JPEG)."""
    result: dict[str, Any] = dict(extra)
    if tk._episode_over():
        from ..episode_end import EPISODE_OVER_KEY, EPISODE_OVER_NOTICE

        result[EPISODE_OVER_KEY] = EPISODE_OVER_NOTICE

    images: list[bytes] = []
    requested = tk.robo._take_show_requests()
    wanted = tk.robo._show_artifacts(requested)
    attached: list[str] = []
    want_jpeg = str(config.image_transport_format or "png").strip().lower() in ("jpg", "jpeg")
    for name in wanted:
        try:
            raw = tk.robo.artifact(name)
            if want_jpeg and not raw.startswith(b"\xff\xd8\xff"):
                import io as _io

                from PIL import Image

                with Image.open(_io.BytesIO(raw)) as pil_img:
                    raw, _ = encode_image_fast(
                        pil_img,
                        fmt="jpeg",
                        jpeg_quality=config.jpeg_quality,
                        jpeg_subsampling=config.jpeg_subsampling,
                    )
            images.append(raw)
            attached.append(name)
        except Exception:  # noqa: BLE001
            continue
    displayed, tk._displayed = tk._displayed, []
    for idx, item in enumerate(displayed):
        try:
            data, _ = encode_image_fast(
                item,
                fmt=config.image_transport_format,
                png_compress_level=config.png_compress_level,
                jpeg_quality=config.jpeg_quality,
                jpeg_subsampling=config.jpeg_subsampling,
            )
            images.append(data)
            attached.append(f"display_{idx}")
        except Exception as exc:  # noqa: BLE001
            result.setdefault("display_errors", []).append(f"{type(exc).__name__}: {exc}")
    from ..referent_choice import is_candidates, take_pictures

    from .. import decision
    decision.feedback(tk.robo, result)
    pictures, lines = take_pictures(tk.robo)  # empty but under P2_CHOICE_MODE=show
    for name, picture in pictures:
        data, _ = encode_image_fast(
            picture,
            fmt=config.image_transport_format,
            png_compress_level=config.png_compress_level,
            jpeg_quality=config.jpeg_quality,
            jpeg_subsampling=config.jpeg_subsampling,
        )
        images.append(data)
        attached.append(name)
    if attached:
        result["images"] = attached
    if lines:
        result["candidate_pictures" if is_candidates(lines) else "camera_pictures"] = lines
    return ArmResult(result, images)
