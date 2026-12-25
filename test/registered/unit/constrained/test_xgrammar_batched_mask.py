import sys

import pytest
import torch
import xgrammar as xgr

from sglang.srt.constrained.base_grammar_backend import GrammarRow
from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject
from sglang.srt.constrained.xgrammar_backend import (
    XGRAMMAR_BATCH_MIN_SIZE,
    XGrammarGrammarBackend,
    XGrammarThinkingGrammar,
)
from sglang.srt.sampling.grammar_mask import build_grammar_mask
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _RawTokenizer:
    def init_xgrammar(self):
        info = xgr.TokenizerInfo(
            [bytes([i]) for i in range(256)] + [b"<eos>"],
            vocab_type=xgr.VocabType.RAW,
            stop_token_ids=[256],
        )
        return info, [256]


@pytest.mark.parametrize("prefix", ["", "a", "a12"])
@pytest.mark.parametrize("extra_rows", [0, 16])
def test_batched_mask_preserves_sparse_rows_and_reasoner_states(prefix, extra_rows):
    backend = XGrammarGrammarBackend(_RawTokenizer(), vocab_size=257)
    grammar = backend.dispatch_regex(r"[ab][0-9]+")
    copied = grammar.copy()
    for token in prefix.encode():
        copied.accept_token(token)
    copied.accept_token(ord("a") if not prefix else ord("3"))
    copied.rollback(1)

    thinking = ReasonerGrammarObject(
        grammar.copy(),
        think_end_ids=[255],
        think_excluded_token_ids=[3, 4],
        enable_token_filter=True,
        token_filter_fn=backend.set_token_filter,
    )
    thinking.maybe_init_reasoning(True)
    generation = thinking.copy()
    generation.accept_token(255)
    generation.accept_token(ord("b"))
    entries = [
        GrammarRow(5, copied),
        GrammarRow(1, thinking),
        GrammarRow(3, generation),
        GrammarRow(0, backend.dispatch_regex(r"true|false")),
    ]
    entries.extend(GrammarRow(7 + i, grammar.copy()) for i in range(extra_rows))
    serial = torch.full(
        xgr.get_bitmask_shape(7 + extra_rows, 257), 123, dtype=torch.int32
    )
    batched = serial.clone()
    for entry in entries:
        entry.grammar.fill_vocab_mask(serial, entry.row)
    copied.fill_vocab_mask_batched(entries, batched)
    assert torch.equal(serial, batched)
    assert torch.all(batched[[2, 4, 6]] == 123)
    copied.fill_vocab_mask_batched([], batched)
    assert torch.equal(serial, batched)


def _allows_eos(grammar, text: str) -> bool:
    for token in text.encode():
        grammar.accept_token(token)
    mask = grammar.allocate_vocab_mask(257, 1, "cpu")
    grammar.fill_vocab_mask(mask, 0)
    return bool(mask[0, 256 // 32] & 1)


@pytest.mark.parametrize("key_type, prefix", [("regex", ""), ("ebnf", "root ::= ")])
def test_text_that_can_match_eos_ends_only_when_complete(key_type, prefix):
    """EOS must not pass as the literal text ``<eos>``: the output would stop
    before it satisfies the client's pattern."""
    backend = XGrammarGrammarBackend(_RawTokenizer(), vocab_size=257)
    grammar = backend._init_value_dispatch((key_type, prefix + r"[^\n]{6,}"), False)
    assert not _allows_eos(grammar.copy(), "")
    assert not _allows_eos(grammar.copy(), "Paris")
    assert _allows_eos(grammar, "Paris.")
    grammar.accept_token(256)
    assert grammar.is_terminated()


@pytest.mark.parametrize(
    "key",
    [
        ("regex", r"[a-z]+<eos>"),
        ("regex", r"[a-z]+\<eos\>"),
        ("ebnf", 'root ::= [a-z]+ "<eos>"'),
        ("full_assistant_ebnf", r"root ::= [^\n]{6,}"),
    ],
)
def test_grammar_that_means_the_eos_token_can_emit_it(key):
    """A pattern that spells a stop token, and SGLang's own whole-turn grammars,
    keep the token; otherwise the model must type its text piece by piece."""
    backend = XGrammarGrammarBackend(_RawTokenizer(), vocab_size=257)
    assert _allows_eos(backend._init_value_dispatch(key, False), "a")


class _SpyBatchMatcher:
    def __init__(self, inner):
        self._inner = inner
        self.calls = []

    def batch_fill_next_token_bitmask(self, matchers, vocab_mask, indices):
        self.calls.append(list(indices))
        return self._inner.batch_fill_next_token_bitmask(matchers, vocab_mask, indices)


@pytest.mark.parametrize("reasoner_first", [True, False])
@pytest.mark.parametrize("strict_only_reasoner", [False, True])
def test_build_grammar_mask_dispatches_batched_with_leading_reasoner(
    reasoner_first, strict_only_reasoner
):
    backend = XGrammarGrammarBackend(_RawTokenizer(), vocab_size=257)
    spy = _SpyBatchMatcher(backend.batch_matcher)
    backend.batch_matcher = spy

    base = backend.dispatch_regex(r"[ab][0-9]+")
    if strict_only_reasoner:
        reasoner = ReasonerGrammarObject(
            None,
            think_end_ids=[255],
            think_excluded_token_ids=[3, 4],
            enable_token_filter=True,
            token_filter_fn=backend.set_token_filter,
            allocate_vocab_mask_fn=backend.allocate_vocab_mask,
            move_vocab_mask_fn=backend.move_vocab_mask,
            apply_vocab_mask_fn=backend.apply_vocab_mask,
        )
    else:
        reasoner = ReasonerGrammarObject(
            base.copy(),
            think_end_ids=[255],
            think_excluded_token_ids=[3, 4],
            enable_token_filter=True,
            token_filter_fn=backend.set_token_filter,
        )
    reasoner.maybe_init_reasoning(True)

    thinking_mask = base.allocate_vocab_mask(257, 1, "cpu")
    fallback_thinking = XGrammarThinkingGrammar(base.copy(), thinking_mask, bytes(257))
    fallback_thinking.accept_token(ord("a"))
    assert fallback_thinking.phase == "fallback"

    eligible = [fallback_thinking] + [
        base.copy() for _ in range(XGRAMMAR_BATCH_MIN_SIZE - 1)
    ]
    grammars = [reasoner, *eligible] if reasoner_first else [*eligible, reasoner]

    result = build_grammar_mask(grammars, vocab_size=257, device="cpu")
    assert result is not None

    expected = base.allocate_vocab_mask(257, len(grammars), "cpu")
    for row, g in enumerate(grammars):
        g.fill_vocab_mask(expected, row)
    assert torch.equal(result.vocab_mask, expected)

    expected_indices = (
        list(range(1, 1 + len(eligible)))
        if reasoner_first
        else list(range(len(eligible)))
    )
    assert spy.calls == [expected_indices]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
