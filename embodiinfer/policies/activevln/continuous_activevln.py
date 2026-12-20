"""Step decoding of independent full-history ActiveVLN turns in fixed KV slots."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import torch

from .grammar_tree_activevln import GrammarRow, advance_grammar_block, start_grammar_rows
from .modeling_activevln import ActiveVLNPolicy, PreparedActiveVLNTurn
from .speculation_activevln import _stop_reason


@dataclass(frozen=True)
class ActiveVLNDecodeRequest:
    """Full multimodal turn and its positive completion budget."""

    turn: PreparedActiveVLNTurn
    max_new_tokens: int


@dataclass(frozen=True)
class ActiveVLNCompletion:
    """One completed turn with aligned [1, output length] IDs and behavior logprobs."""

    token_ids: torch.Tensor
    token_logprobs: torch.Tensor
    stop_reason: str


@dataclass
class _DecodeState:
    logits: torch.Tensor
    seen: torch.Tensor
    generator: torch.Generator
    length: int
    position: int
    budget: int
    tokens: list[int] = field(default_factory=list)
    scores: list[torch.Tensor] = field(default_factory=list)


class ActiveVLNStepDecoder:
    """Decode fresh, full-history turns under one policy and sampling configuration.

    Use from a single inference thread. The fixed slot owns its KV until the
    completion is returned. Only tokens/logprobs are published to the caller.
    Each admitted sampled request gets an independent RNG stream.
    """

    def __init__(
        self,
        policy: ActiveVLNPolicy,
        *,
        batch_size: int,
        workspace_tokens: int,
        sampling_seed: int = 0,
        query_bucket_size: int = 32,
        cuda_graph: bool = False,
        fused_ops: bool = False,
        split_attention: bool = False,
        grammar_tree_budget: int = 0,
        gpu_preprocess: bool = False,
        attention_kernel: str = "split",
        vision_kernel: str = "hf",
        skip_padded_queries: bool = False,
        packed_prefill: bool = False,
        packed_prefill_bucket: int = 64,
        decode_linear: bool = False,
    ) -> None:
        self._runtime = policy.create_batched_runtime(
            batch_size=batch_size,
            workspace_tokens=workspace_tokens,
            query_bucket_size=query_bucket_size,
            sampling_seed=sampling_seed,
            cuda_graph=cuda_graph,
            fused_ops=fused_ops,
            split_attention=split_attention,
            grammar_tree_budget=grammar_tree_budget,
            gpu_preprocess=gpu_preprocess,
            attention_kernel=attention_kernel,
            vision_kernel=vision_kernel,
            skip_padded_queries=skip_padded_queries,
            packed_prefill=packed_prefill,
            packed_prefill_bucket=packed_prefill_bucket,
            decode_linear=decode_linear,
        )
        self.batch_size = batch_size
        if self._runtime.pooled_kv:
            # Reserve a stable full-context region for each physical slot once.
            # A fresh prefill must never relocate an in-flight request.
            self._runtime._plan_rows([0] * batch_size, policy.max_context, batch_size)

    def stats(self) -> dict[str, object]:
        """Report the underlying graph replays and accepted grammar tokens."""
        return self._runtime.stats()

    @property
    def sampling_generator(self) -> torch.Generator:
        """Seed stream to save/restore between drained rollout rounds."""
        return self._runtime.sampling_generator

    def prefill_slot(self, slot: int, request: ActiveVLNDecodeRequest) -> _DecodeState | GrammarRow:
        """Initialize one free slot without touching the KV of any other request."""
        state = self.prefill_slots({slot: request})[slot]
        if isinstance(state, Exception):
            raise state
        return state

    def prefill_slots(
        self, requests: Mapping[int, ActiveVLNDecodeRequest]
    ) -> dict[int, _DecodeState | GrammarRow | Exception]:
        """Batch co-arriving prompts in physical slot order, isolating invalid budgets."""
        rt = self._runtime
        rt._validate()
        states: dict[int, _DecodeState | GrammarRow | Exception] = {}
        valid = {}
        for slot, request in requests.items():
            size = request.turn.turn.input_ids.size(1)
            if not 0 <= slot < self.batch_size or request.turn.memory is not None:
                states[slot] = ValueError("step decoding requires a valid slot and a fresh full-history turn")
            elif (
                size < 1
                or request.max_new_tokens < 1
                or size + request.max_new_tokens > rt.policy.max_context
            ):
                states[slot] = ValueError("prompt and positive completion budget must fit the model context")
            else:
                valid[slot] = request
        if not valid:
            return states
        slots = sorted(valid)
        rows = [valid[slot].turn for slot in slots]
        budgets = [valid[slot].max_new_tokens for slot in slots]
        if len(slots) > 1 and (not rt.packed_prefill or rt.policy.do_sample):
            # Preserve singleton prompt shapes for the eager reference and sampled
            # requests. Coalescing changes BF16 reduction order before the first draw.
            logits = torch.cat(
                [
                    self._prefill([slot], [row], [budget])
                    for slot, row, budget in zip(slots, rows, budgets, strict=True)
                ]
            )
        else:
            logits = self._prefill(slots, rows, budgets)
        generators = {slot: torch.Generator(device=rt.device) for slot in valid}
        if rt.policy.do_sample:
            # Consume one seed per accepted request in submission order.
            for generator in generators.values():
                seed = torch.empty((), dtype=torch.int64, device=rt.device).random_(
                    generator=self.sampling_generator
                )
                generator.manual_seed(int(seed))
        if rt.grammar_tree_budget:
            started = start_grammar_rows(
                rt,
                logits,
                [row.turn.input_ids[0] for row in rows],
                [row.next_position for row in rows],
                budgets,
                [generators[slot] for slot in slots],
            )
            states.update(zip(slots, started, strict=True))
        else:
            for i, slot in enumerate(slots):
                row = rows[i]
                seen = torch.zeros_like(logits[i : i + 1], dtype=torch.bool)
                seen.scatter_(1, row.turn.input_ids, True)
                states[slot] = _DecodeState(
                    logits[i : i + 1],
                    seen,
                    generators[slot],
                    row.turn.input_ids.shape[1],
                    row.next_position,
                    budgets[i],
                )
        return states

    def _prefill(
        self, slots: list[int], rows: list[PreparedActiveVLNTurn], budgets: list[int]
    ) -> torch.Tensor:
        """Capture missing shapes, then write only the new rows and packed padding."""
        rt = self._runtime
        sizes, past = [0] * self.batch_size, [0] * self.batch_size
        for slot, row in zip(slots, rows, strict=True):
            sizes[slot] = row.turn.input_ids.shape[1]
        query = rt._query_bucket(max(sizes))
        tree_sizes = rt._tree_query_sizes()
        extent = max(sizes[slot] + budget for slot, budget in zip(slots, budgets, strict=True))
        required = min(
            rt.policy.max_context, max(rt._MIN_KEY_BUCKET, query, extent + max(tree_sizes, default=0))
        )
        rt._ensure_capacity(required, preserve=True)
        if rt.use_cuda_graph:
            # A different live row can set the attention bound of the shared step.
            keys = sorted({rt._key_bucket(1 << bit) for bit in range((required - 1).bit_length() + 1)})
            rt._capture_contexts(1, keys)
            for width in tree_sizes:
                rt._capture_contexts(width, keys, tree=True)
            if rt._packs(query):
                rt._capture_packed_contexts(
                    query, [rt._key_bucket(query)], tokens=sum(sizes), free_sizes=sizes
                )
            else:
                rt._capture_contexts(query, [rt._key_bucket(query)])
        packed = rt._packed_graph(sizes, query, past)
        if packed is not None:
            ids = torch.cat([row.turn.input_ids[0] for row in rows])
            positions = torch.cat([row.positions[:, 0] for row in rows], dim=1)
        else:
            ids = rows[0].turn.input_ids.new_zeros((self.batch_size, query))
            positions = rows[0].positions.new_zeros((3, self.batch_size, query))
            for slot, row in zip(slots, rows, strict=True):
                ids[slot, : sizes[slot]] = row.turn.input_ids[0]
                positions[:, slot, : sizes[slot]] = row.positions[:, 0]
        rt.capture_enabled = rt.use_cuda_graph
        try:
            hidden = rt._embed_turns(ids, rows)
        finally:
            rt.capture_enabled = False
        rt.counters["prefill_actual_tokens"] += sum(sizes)
        if packed is not None:
            selected = rt._packed_forward(packed, hidden, positions, past, sizes, query)
        else:
            hidden = rt._forward(hidden, positions, past, write_lengths=sizes)
            rt.counters["prefill_padding_tokens"] += self.batch_size * query - sum(sizes)
            selected = hidden[slots, [sizes[slot] - 1 for slot in slots]]
        return rt.policy._lm_head(selected)

    def decode_step(self, active: Mapping[int, _DecodeState | GrammarRow]) -> dict[int, ActiveVLNCompletion]:
        """Advance one token or one verified grammar block and publish finished rows."""
        rt = self._runtime
        rt._validate()
        if rt.grammar_tree_budget:
            advance_grammar_block(rt, [active.get(slot) for slot in range(self.batch_size)])
            finished = {}
            for slot, state in active.items():
                if state.reason is not None:
                    rt.grammar_drafter.observe(state.tokens)
                    finished[slot] = ActiveVLNCompletion(
                        torch.tensor([state.tokens], device=rt.device, dtype=torch.long),
                        torch.tensor([state.scores], device=rt.device, dtype=torch.float32),
                        state.reason,
                    )
            return finished
        ids = torch.zeros((self.batch_size, 1), device=rt.device, dtype=torch.long)
        positions = ids.new_zeros((3, self.batch_size, 1))
        past, writes = [0] * self.batch_size, [0] * self.batch_size
        finished = {}
        for slot, state in active.items():
            token, score = rt._sample_next(state.logits, state.seen, state.generator)
            state.tokens.append(int(token))
            state.scores.append(score.reshape(()))
            reason = _stop_reason(rt.policy, state.tokens)
            if reason or len(state.tokens) == state.budget:
                finished[slot] = ActiveVLNCompletion(
                    ids.new_tensor(state.tokens)[None],
                    torch.stack(state.scores)[None],
                    reason or "max_tokens",
                )
            else:
                ids[slot] = token.reshape(1)
                positions[:, slot, 0] = state.position
                past[slot], writes[slot] = state.length, 1
        if any(writes):
            hidden = rt._forward(rt.policy._text.embed_tokens(ids), positions, past, write_lengths=writes)
            slots = [slot for slot in active if writes[slot]]
            logits = rt.policy._lm_head(hidden[:, -1])
            for slot in slots:
                state = active[slot]
                state.logits = logits[slot : slot + 1]
                state.position += 1
                state.length += 1
        return finished
