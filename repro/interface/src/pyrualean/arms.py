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

import base64
import io
import json
from dataclasses import dataclass, field
from typing import Any

#: A tool result's text is cut at this many characters.
MAX_TEXT_CHARS = 20_000


@dataclass
class ArmResult:
    """What a tool call hands back: ``result`` (a dict) and the images attached to it."""

    result: dict[str, Any]
    images: list[bytes] = field(default_factory=list)

    @property
    def content_blocks(self) -> list[dict[str, Any]]:
        text = json.dumps(self.result, indent=2, ensure_ascii=False, default=str)
        if len(text) > MAX_TEXT_CHARS:
            text = text[:MAX_TEXT_CHARS] + "\n[truncated]"
        blocks: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for data in self.images:
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.b64encode(data).decode("ascii"),
                    },
                }
            )
        return blocks


def _to_png(item: Any) -> bytes:
    """Encode a numpy array, PIL image or PNG bytes as PNG bytes."""
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    from PIL import Image

    if hasattr(item, "save") and hasattr(item, "mode"):
        image = item
    else:
        import numpy as np

        array = np.asarray(item)
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        image = Image.fromarray(array)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


class ArmToolkit:
    """Feedback and finish methods only. Supply a robot in the replay harness."""
    def _finish(self, args: dict[str, Any]) -> ArmResult:
        checker = getattr(self.robo, "_finish_check", None)
        if checker is not None and args.get("status") == "success":
            last_reply = self.turn_budget_exhausted or self._episode_over()
            from . import decision
            skipped = decision.unfinished(self.robo)
            refusal = checker() or skipped
            if refusal and last_reply:
                # No reply is left in which to repeat the finish: keep the claim as given and
                # attach the warning to it, so a claim is never dropped here.
                self.finish = {"status": "success", "summary": str(args.get("summary", ""))}
                return ArmResult({"ok": True, **self.finish, "warning": refusal})
            if refusal:
                # One warning with the evidence. The checker accepts the repeated finish, so a
                # claim is never rewritten here; the scene evaluator alone decides the score.
                return ArmResult(refusal)
        self.finish = {
            "status": str(args.get("status", "")),
            "summary": str(args.get("summary", "")),
        }
        return ArmResult({"ok": True, **self.finish})

    def _episode_over(self) -> bool:
        """Under ``finish``, whether no native action is taken any more and ``finish`` is still to
        be called: the robot's budget is spent (the state's ``truncated``), or whoever owns the
        environment has ended the episode (``episode_over``: a check that failed it, or the
        evaluation client's own end).  Never under ``evaluator``."""

        if self.episode_end != "finish" or self.finish is not None:
            return False
        try:
            if getattr(self.robo, "_truncated", False):
                return True
            over = getattr(self.robo._backend, "episode_over", None)
            return bool(callable(over) and over())
        except Exception:  # noqa: BLE001 - a failed read is not an end
            return False

    def _feedback(self, extra: dict[str, Any]) -> ArmResult:
        result: dict[str, Any] = dict(extra)
        if self._episode_over():
            # the finish protocol: the model has one reply left, and it is told so (as by the call
            # budget's refusal); not whether the task is done
            from .episode_end import EPISODE_OVER_KEY, EPISODE_OVER_NOTICE

            result[EPISODE_OVER_KEY] = EPISODE_OVER_NOTICE
        return self._attach_images(result)

    def _attach_images(self, result: dict[str, Any]) -> ArmResult:
        images: list[bytes] = []
        requested = self.robo._take_show_requests()
        wanted = self.robo._show_artifacts(requested)
        attached: list[str] = []
        for name in wanted:
            try:
                images.append(self.robo.artifact(name))
                attached.append(name)
            except Exception:  # noqa: BLE001 - image is optional
                continue
        displayed, self._displayed = self._displayed, []
        for index, item in enumerate(displayed):
            try:
                images.append(_to_png(item))
                attached.append(f"display_{index}")
            except Exception as exc:  # noqa: BLE001 - reported, not fatal
                result.setdefault("display_errors", []).append(f"{type(exc).__name__}: {exc}")
        from .referent_choice import is_candidates, take_pictures

        from . import decision
        decision.feedback(self.robo, result)
        pictures, lines = take_pictures(self.robo)  # empty but under P2_CHOICE_MODE=show
        for name, picture in pictures:
            images.append(_to_png(picture))
            attached.append(name)
        if attached:
            result["images"] = attached
        if lines:
            result["candidate_pictures" if is_candidates(lines) else "camera_pictures"] = lines
        return ArmResult(result, images)
