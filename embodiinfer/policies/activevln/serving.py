"""Transactional ActiveVLN adapter for the standard HTTP/WirelessComm service."""

from __future__ import annotations

import base64
import io
import json
import threading
import time
from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from embodiinfer.engine.core import EngineCore
from embodiinfer.engine.serve.contracts import ModelAction, ModelResult, RawPolicyRequest
from embodiinfer.types import Observation, SessionKey

ACTION_SPACE = "activevln.r2r.discrete.v1"
IMAGE_FIELD = "observation.images.rgb"
_ACTIONS = {0: "stop", 1: "move forward", 2: "turn left", 3: "turn right"}


def _image(data: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.format not in {"JPEG", "PNG"} or source.width * source.height > 4_000_000:
                raise ValueError("ActiveVLN expects JPEG/PNG with at most 4 million pixels")
            return ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise ValueError("invalid ActiveVLN observation image") from error


def _preview(image: Image.Image, actions: list[dict[str, Any]]) -> dict[str, str]:
    frame = image.copy()
    frame.thumbnail((960, 720))
    labels = [f"{a['name']} {a['value']} {a['unit'] or ''}" for a in actions] or ["No valid action"]
    header = 24 * (len(labels) + 1)
    canvas = Image.new("RGB", (max(640, frame.width), frame.height + header), (18, 24, 33))
    canvas.paste(frame, ((canvas.width - frame.width) // 2, header))
    draw = ImageDraw.Draw(canvas)
    for index, label in enumerate(labels):
        draw.text((12, 12 + 24 * index), label, fill="white")
    output = io.BytesIO()
    canvas.save(output, format="JPEG", quality=90)
    return {"mime_type": "image/jpeg", "data_base64": base64.b64encode(output.getvalue()).decode("ascii")}


class ActiveVLNServingAdapter:
    """Expose R2R actions; commit recurrent state only after response serialization.

    The engine owns session leases. This policy adapter owns image conversion,
    decoder output validation and optional observation annotation. A failed decode
    or annotation rolls its lease back, so the same HTTP step can be retried.
    """

    action_space = ACTION_SPACE

    def __init__(
        self, *, core: EngineCore, checkpoint: str | None = None, config: Mapping[str, Any] | None = None
    ) -> None:
        del checkpoint
        self._core = core
        self._policy = core.policy
        if not self._policy.is_recurrent or self._policy.action_space != "r2r":
            raise ValueError("ActiveVLN HTTP serving requires the recurrent R2R policy")
        options = dict(config or {})
        if set(options) - {"image_fields", "return_image"}:
            raise ValueError("unknown ActiveVLN serving configuration")
        fields = options.get("image_fields", [IMAGE_FIELD])
        if not isinstance(fields, (tuple, list)) or len(fields) != 1:
            raise ValueError("ActiveVLN requires exactly one image field")
        self._image_field = fields[0]
        if not isinstance(self._image_field, str) or not self._image_field.strip():
            raise ValueError("image field must be a non-empty string")
        self._return_image = options.get("return_image", False)
        if type(self._return_image) is not bool:
            raise ValueError("return_image must be a boolean")
        self._lock = threading.RLock()
        self._instructions: dict[str, str] = {}

    def capabilities(self) -> dict[str, Any]:
        """Advertise the same typed discrete chunk used by deployment bindings."""
        return {
            "model": "activevln",
            "action_space": self.action_space,
            "image_fields": [self._image_field],
            "image_formats": ["image/jpeg", "image/png"],
            "recurrent": True,
            "execution_mode": "serialized_b1",
            "max_batch_size": 1,
            "returns": ["discrete_chunk", "annotated_observation"],
            "action_units": {"move forward": "cm", "turn left": "deg", "turn right": "deg"},
        }

    @torch.inference_mode()
    def infer(self, request: RawPolicyRequest) -> ModelResult:
        """Infer one image/instruction step with isolated, cancellable history."""
        if len(request.images) != 1 or request.images[0].name != self._image_field:
            raise ValueError(f"expected exactly one {self._image_field} image")
        if request.images[0].mime_type not in {"image/jpeg", "image/png"}:
            raise ValueError("ActiveVLN supports image/jpeg and image/png")
        if not request.instruction.strip():
            raise ValueError("instruction must not be empty")
        return_image = request.metadata.get("return_image", self._return_image)
        if type(return_image) is not bool:
            raise ValueError("return_image must be a boolean")
        image = _image(request.images[0].data)
        rgb = np.array(image)
        observation = Observation(
            images=torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255),
            state=torch.empty(0),
            instruction_tokens=torch.empty(0, dtype=torch.long),
            instruction=request.instruction,
            metadata={"rgb_uint8": rgb},
        )
        device = self._core.device
        context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
        with self._lock, context:
            previous = self._instructions.get(request.session_id)
            if previous is not None and previous != request.instruction:
                raise ValueError("instruction changed; reset this session before starting a new task")
            batch = self._policy.collate([observation], [request.request_id]).to(device, self._core.dtype)
            lease = self._core.checkout_sessions([SessionKey(request.session_id, "http")])[0]
            try:
                started = time.perf_counter()
                prefix = self._policy.encode_prefix(batch, lease.memory)
                decoder = self._policy.decoder
                result = decoder.decode(
                    decoder.init_state(1, None),
                    prefix,
                    self._core.config.num_steps or self._policy.config.default_num_steps,
                    1,
                    None,
                    cancelled=lease.cancelled,
                )
                if (
                    result.next_memory is None
                    or result.actions.shape != (1, 3, 2)
                    or len(result.traces or ()) != 1
                ):
                    raise RuntimeError("ActiveVLN returned an invalid recurrent action result")
                rows = result.actions[0].detach().float().cpu().tolist()
                trace = result.traces[0]
                if trace.parsed_actions is None:
                    raise RuntimeError("ActiveVLN returned no parsed action trace")
                actions = [
                    {
                        "id": int(row[0]),
                        "name": _ACTIONS[int(row[0])],
                        "value": row[1],
                        "unit": "cm" if row[0] == 1 else "deg" if row[0] in (2, 3) else None,
                    }
                    for row in rows
                    if row[0] in _ACTIONS
                ]
                values = {
                    "rows": rows,
                    "parsed_valid": trace.parsed_actions.valid,
                    "valid": trace.parsed_actions.valid,
                    "navigation_actions": actions,
                    "raw_text": trace.text,
                    "invalid_fragments": list(trace.parsed_actions.invalid_fragments),
                    "stop_reason": trace.stop_reason,
                    "cache_length": result.next_memory.seq_len,
                }
                if return_image:
                    values["visualization"] = _preview(image, actions)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                response = ModelResult(
                    self.action_space,
                    (ModelAction("discrete_chunk", values),),
                    {"e2e_ms": (time.perf_counter() - started) * 1000},
                    str(self._core.policy_version),
                )
                json.dumps(values, allow_nan=False)
                self._core.commit_sessions([lease], [result.next_memory])
                self._instructions[request.session_id] = request.instruction
                return response
            except BaseException:
                lease.rollback()
                raise

    def reset(self, session_id: str) -> None:
        """Invalidate in-flight work and release the episode's engine-owned memory."""
        self._core.reset_sessions([SessionKey(session_id, "http")])
        with self._lock:
            self._instructions.pop(session_id, None)
