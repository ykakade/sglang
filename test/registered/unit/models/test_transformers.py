"""CPU contracts of the Transformers backend, with tiny randomly initialized models."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import MistralConfig, MistralForSequenceClassification

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.radix_attention import RadixAttention  # noqa: E402
from sglang.srt.model_loader.loader import _load_validated_weights  # noqa: E402
from sglang.srt.models import transformers as transformers_backend  # noqa: E402
from sglang.srt.models.transformers import can_enable_torch_compile  # noqa: E402
from sglang.srt.runtime_context import get_context, get_parallel  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _config(rope_parameters):
    return SimpleNamespace(rope_scaling=None, rope_parameters=rope_parameters)


class TestCanEnableTorchCompile(CustomTestCase):
    def test_dynamic_rope_layer_after_rope_free_layer_disables_compile(self):
        """A dynamic RoPE layer disables torch.compile wherever it sits among the layer types."""
        config = _config(
            {"full_attention": None, "sliding_attention": {"rope_type": "dynamic"}}
        )
        self.assertFalse(can_enable_torch_compile(config))

    def test_rope_free_layer_types_keep_compile(self):
        """Layer types without RoPE (None) neither crash the check nor disable torch.compile."""
        config = _config(
            {"full_attention": None, "sliding_attention": {"rope_type": "default"}}
        )
        self.assertTrue(can_enable_torch_compile(config))

    def test_flat_dynamic_rope_disables_compile(self):
        config = _config({"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 2.0})
        self.assertFalse(can_enable_torch_compile(config))


def _causal_attention(self, query, key, value, forward_batch):
    """Stands in for the GPU attention backends on packed [num_tokens, hidden] input."""
    seq_lens = forward_batch.extend_seq_lens.tolist()
    outputs = []
    for q, k, v in zip(*(x.split(seq_lens) for x in (query, key, value))):
        q, k, v = (
            x.unflatten(-1, (-1, self.head_dim)).transpose(0, 1) for x in (q, k, v)
        )
        k, v = (x.repeat_interleave(len(q) // len(k), dim=0) for x in (k, v))
        output = F.scaled_dot_product_attention(
            q[None], k[None], v[None], is_causal=True, scale=self.scaling
        )
        outputs.append(output[0].transpose(0, 1).flatten(1))
    return torch.cat(outputs)


class TestSequenceClassification(CustomTestCase):
    PROMPTS = ([5, 6, 7, 8, 9], [11, 12, 13])

    def setUp(self):
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )
        self.enterContext(get_parallel().override(tp_size=1, tp_rank=0, tp_group=None))
        self.enterContext(
            patch.object(transformers_backend, "get_device", return_value="cpu")
        )
        self.enterContext(patch.object(RadixAttention, "forward", _causal_attention))
        torch.manual_seed(0)
        self.hf_model = MistralForSequenceClassification(self._config()).eval()

    def _config(self):
        return MistralConfig(
            architectures=["MistralForSequenceClassification"],
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            sliding_window=None,
            num_labels=3,
        )

    def _build(self, model_cls, *, pp_rank=0, pp_size=1):
        pp_group = SimpleNamespace(
            world_size=pp_size,
            rank_in_group=pp_rank,
            is_first_rank=pp_rank == 0,
            is_last_rank=pp_rank == pp_size - 1,
        )
        with get_parallel().override(pp_size=pp_size, pp_group=pp_group):
            return model_cls(self._config())

    def _pool(self, model):
        batch = SimpleNamespace(
            extend_seq_lens=torch.tensor([len(p) for p in self.PROMPTS]),
            dimensions=None,
            return_pooled_hidden_states=False,
            token_indices_to_pool=None,
            multi_item_delimiter_indices=None,
        )
        positions = torch.cat([torch.arange(len(p)) for p in self.PROMPTS])
        input_ids = torch.tensor(sum(self.PROMPTS, []))
        return model(input_ids, positions, batch, get_embedding=True).embeddings

    def test_logits_match_hf(self):
        """The trained head must be loaded and applied, not replaced by an embedding."""
        with torch.no_grad():
            expected = torch.cat(
                [self.hf_model(torch.tensor([p])).logits for p in self.PROMPTS]
            )
        model = self._build(transformers_backend.TransformersForSequenceClassification)
        _load_validated_weights(model, self.hf_model.state_dict().items())
        torch.testing.assert_close(self._pool(model), expected)

    def test_unusable_head_fails_the_load(self):
        """A head that is absent or not a bias-free linear layer must not be dropped."""
        weights = self.hf_model.state_dict()
        head = weights.pop("score.weight")
        bias = torch.zeros(len(head))
        cases = {
            "missing": ({}, "no score.weight"),
            "biased": ({"score.weight": head, "score.bias": bias}, "classifier.bias"),
            "mlp": ({"score.0.weight": head}, "classifier.0"),
        }
        for name, (head_weights, message) in cases.items():
            with self.subTest(name):
                model = self._build(
                    transformers_backend.TransformersForSequenceClassification
                )
                # A complete earlier load must not satisfy the next one.
                _load_validated_weights(model, self.hf_model.state_dict().items())
                with self.assertRaisesRegex(ValueError, message):
                    _load_validated_weights(model, (weights | head_weights).items())

    def test_only_last_pp_stage_loads_the_head(self):
        for pp_rank, has_head in ((0, False), (1, True)):
            with self.subTest(pp_rank=pp_rank):
                model = self._build(
                    transformers_backend.TransformersForSequenceClassification,
                    pp_rank=pp_rank,
                    pp_size=2,
                )
                _load_validated_weights(model, self.hf_model.state_dict().items())
                self.assertEqual("classifier.weight" in model.state_dict(), has_head)

    def test_embedding_model_ignores_a_checkpoint_head(self):
        with torch.no_grad():
            expected = torch.cat(
                [self.hf_model.model(torch.tensor([p]))[0][:, -1] for p in self.PROMPTS]
            )
        model = self._build(transformers_backend.TransformersEmbeddingModel)
        _load_validated_weights(model, self.hf_model.state_dict().items())
        torch.testing.assert_close(self._pool(model), F.normalize(expected))


if __name__ == "__main__":
    unittest.main()
