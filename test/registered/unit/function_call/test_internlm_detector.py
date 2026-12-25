import json
import unittest

import xgrammar as xgr

from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.internlm_detector import InternlmDetector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.function_call_fixtures import function_tool
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ACTION_START = "<|action_start|>"
PLUGIN = "<|plugin|>"
INTERPRETER = "<|interpreter|>"
ACTION_END = "<|action_end|>"


def _tools(strict: bool = False):
    return [
        function_tool(
            name="get_weather",
            strict=strict,
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        )
    ]


def _call(arguments: dict) -> str:
    return json.dumps({"name": "get_weather", "parameters": arguments})


def _stream(chunks):
    detector = InternlmDetector()
    results = [detector.parse_streaming_increment(c, _tools()) for c in chunks]
    content = "".join(r.normal_text for r in results)
    calls = [(c.name, json.loads(c.parameters)) for r in results for c in r.calls]
    return content, calls


class TestInternlmDetector(CustomTestCase):
    def test_streams_spaced_start_marker(self):
        """A detokenizer that honors spaces_between_special_tokens sends the
        space on its own or with either marker; no split may leak the marker."""
        body = ["\n", _call({"city": "Paris"}), ACTION_END]
        for marker in (
            [ACTION_START, " ", PLUGIN],
            [ACTION_START + " ", PLUGIN],
            [ACTION_START, " " + PLUGIN],
            list(ACTION_START + " " + PLUGIN),
        ):
            with self.subTest(marker=marker):
                content, calls = _stream(["Checking.", *marker, *body])
                self.assertEqual(content, "Checking.")
                self.assertEqual(calls, [("get_weather", {"city": "Paris"})])

    def test_streams_code_interpreter_action_as_content(self):
        """<|action_start|> also opens code-interpreter actions, which are not
        tool calls: their text must reach the client before the stream ends."""
        for separator in ("", " "):
            with self.subTest(separator=separator):
                chunks = [ACTION_START, separator + INTERPRETER, "\nprint(1)"]
                content, calls = _stream(chunks)
                self.assertEqual(content, "".join(chunks))
                self.assertEqual(calls, [])

    def test_strict_schema_applies_to_auto_tool_calls(self):
        """The grammar trigger must match the marker the model generates;
        otherwise a strict tool accepts arguments that break its schema."""
        parser = FunctionCallParser(_tools(strict=True), "interns1")
        kind, tag = parser.get_structure_constraint("auto")
        self.assertEqual(kind, "structural_tag")
        items = [
            xgr.StructuralTagItem(
                begin=s.begin, schema=json.dumps(s.schema_), end=s.end
            )
            for s in tag.structures
        ]
        compiler = xgr.GrammarCompiler(xgr.TokenizerInfo([chr(i) for i in range(128)]))
        grammar = compiler.compile_structural_tag(
            xgr.StructuralTag.from_legacy_structural_tag(items, tag.triggers)
        )

        def accepts(arguments):
            text = f"{ACTION_START}{PLUGIN}\n{_call(arguments)}{ACTION_END}"
            return xgr.GrammarMatcher(grammar).accept_string(text)

        self.assertTrue(accepts({"city": "Paris"}))
        self.assertFalse(accepts({"town": "Paris"}))


if __name__ == "__main__":
    unittest.main()
