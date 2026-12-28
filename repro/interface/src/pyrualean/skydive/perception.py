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

import io
from typing import Any

import numpy as np


def encode_image_fast(
    image: Any,
    *,
    fmt: str = "png",
    png_compress_level: int = 1,
    jpeg_quality: int = 92,
    jpeg_subsampling: int | None = None,
) -> tuple[bytes, str]:
    """Encode an RGB array / PIL image / bytes fast, returning ``(bytes, mime_type)``."""
    if isinstance(image, (bytes, bytearray)):
        raw = bytes(image)
        if raw.startswith(b"\xff\xd8\xff"):
            return raw, "image/jpeg"
        return raw, "image/png"
    from PIL import Image

    if hasattr(image, "save") and hasattr(image, "mode"):
        pil_img = image.convert("RGB") if image.mode != "RGB" else image
    else:
        arr = np.ascontiguousarray(np.asarray(image)[..., :3])
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr)
    buf = io.BytesIO()
    if fmt.lower() in ("jpg", "jpeg"):
        save_kw: dict[str, Any] = {"format": "JPEG", "quality": int(jpeg_quality), "optimize": False}
        if jpeg_subsampling is not None:
            save_kw["subsampling"] = int(jpeg_subsampling)
        pil_img.save(buf, **save_kw)
        return buf.getvalue(), "image/jpeg"
    pil_img.save(buf, format="PNG", compress_level=int(png_compress_level))
    return buf.getvalue(), "image/png"
