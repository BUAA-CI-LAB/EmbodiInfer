"""CPU tests for ActiveVLN's public serving and recurrent transaction contract."""

from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from embodiinfer.engine.serve.contracts import RawImage, RawPolicyRequest
from embodiinfer.engine.session import SessionStore
from embodiinfer.policies.activevln import serving
from embodiinfer.types import SessionKey


class Policy:
    is_recurrent = True
    action_space = "r2r"
    config = SimpleNamespace(default_num_steps=1)

    def __init__(self):
        self.decoder = self
        self.calls = 0
        self.fail = False
        self.inputs = []

    def collate(self, observations, request_ids):
        self.inputs.extend(observations)
        return SimpleNamespace(to=lambda *args: observations[0])

    def encode_prefix(self, batch, memory):
        return 0 if memory is None else memory.seq_len

    def init_state(self, *args):
        return None

    def decode(self, state, prefix, *args, cancelled):
        self.calls += 1
        if self.fail:
            raise RuntimeError("decode failed")
        assert not cancelled()
        return SimpleNamespace(
            next_memory=SimpleNamespace(seq_len=prefix + 10),
            actions=torch.tensor([[[1, 25], [2, 15], [-1, 0]]]),
            traces=[
                SimpleNamespace(
                    text="move forward 25cm, turn left 15 degrees",
                    stop_reason="eos",
                    parsed_actions=SimpleNamespace(valid=True, invalid_fragments=()),
                )
            ],
        )


class Core:
    def __init__(self):
        self.policy = Policy()
        self.device, self.dtype = torch.device("cpu"), torch.float32
        self.config, self.policy_version = SimpleNamespace(num_steps=None), 0
        self.store = SessionStore()
        self.checkout_sessions = self.store.checkout_many
        self.commit_sessions = self.store.commit_many
        self.reset_sessions = self.store.reset


def request(**updates):
    out = BytesIO()
    Image.new("RGB", (4, 3), (23, 42, 70)).save(out, format="PNG")
    value = RawPolicyRequest(
        "session",
        "request",
        0,
        "walk to the door",
        {},
        (RawImage(serving.IMAGE_FIELD, "image/png", out.getvalue()),),
        {},
    )
    return replace(value, **updates)


def test_image_actions_and_isolated_history():
    core = Core()
    adapter = serving.ActiveVLNServingAdapter(core=core)
    a = adapter.infer(request(metadata={"return_image": True})).actions[0].values
    assert a["parsed_valid"] and a["rows"] == [[1, 25], [2, 15], [-1, 0]]
    assert [v["unit"] for v in a["navigation_actions"]] == ["cm", "deg"]
    import base64

    with Image.open(BytesIO(base64.b64decode(a["visualization"]["data_base64"]))) as image:
        assert image.format == "JPEG"
    assert core.policy.inputs[0].metadata["rgb_uint8"][0, 0].tolist() == [23, 42, 70]
    assert adapter.infer(request()).actions[0].values["cache_length"] == 20
    assert adapter.infer(request(session_id="another")).actions[0].values["cache_length"] == 10
    with pytest.raises(ValueError, match="instruction changed"):
        adapter.infer(request(instruction="new task"))
    adapter.reset("session")
    assert adapter.infer(request(instruction="new task")).actions[0].values["cache_length"] == 10


def test_failed_decode_or_preview_rolls_back(monkeypatch):
    core = Core()
    adapter = serving.ActiveVLNServingAdapter(core=core)
    adapter.infer(request())
    core.policy.fail = True
    with pytest.raises(RuntimeError, match="decode failed"):
        adapter.infer(request())
    core.policy.fail = False
    with monkeypatch.context() as patch:
        patch.setattr(serving, "_preview", lambda *_: {"bad": float("nan")})
        with pytest.raises(ValueError):
            adapter.infer(request(metadata={"return_image": True}))
    assert adapter.infer(request()).actions[0].values["cache_length"] == 20


def test_reset_during_decode_cannot_commit(monkeypatch):
    core = Core()
    adapter = serving.ActiveVLNServingAdapter(core=core)
    decode = core.policy.decode

    def reset_then_decode(*args, **kwargs):
        value = decode(*args, **kwargs)
        core.reset_sessions([SessionKey("session", "http")])
        return value

    monkeypatch.setattr(core.policy, "decode", reset_then_decode)
    with pytest.raises(Exception, match="stale|reset|invalidated"):
        adapter.infer(request())
    monkeypatch.setattr(core.policy, "decode", decode)
    assert adapter.infer(request()).actions[0].values["cache_length"] == 10
