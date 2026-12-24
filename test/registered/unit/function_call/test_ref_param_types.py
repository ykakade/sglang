"""A tool argument declared through a local ``$ref`` keeps its declared type.

Pydantic's ``model_json_schema()`` writes every nested model and enum as a
``$ref``, so the parsers must read the referenced schema: an object must not
reach the client as a JSON string, and a numeric-looking string must not become
a number.
"""

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import json
import unittest
from enum import Enum
from typing import Optional

from pydantic import BaseModel

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.utils import infer_type_from_json_schema
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class Point(BaseModel):
    x: float
    visible: bool


class Floor(str, Enum):
    ONE = "1"
    TWO = "2"


class PlaceArgs(BaseModel):
    where: Point
    floor: Floor
    maybe_where: Optional[Point] = None
    maybe_floor: Optional[Floor] = None


PLACE_VALUES = {
    "where": '{"x": 1.5, "visible": true}',
    "floor": "1",
    "maybe_where": '{"x": 2.5, "visible": false}',
    "maybe_floor": "2",
}
PLACE_ARGUMENTS = {
    "where": {"x": 1.5, "visible": True},
    "floor": "1",
    "maybe_where": {"x": 2.5, "visible": False},
    "maybe_floor": "2",
}


def _qwen_call(values):
    params = "".join(
        f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in values.items()
    )
    return f"<tool_call>\n<function=place>\n{params}</function>\n</tool_call>"


def _glm_call(values):
    params = "".join(
        f"<arg_key>{key}</arg_key>\n<arg_value>{value}</arg_value>\n"
        for key, value in values.items()
    )
    return f"<tool_call>place\n{params}</tool_call>"


def _minicpm_call(values):
    params = "".join(
        f'<param name="{key}">{value}</param>' for key, value in values.items()
    )
    return f'<function name="place">{params}</function>'


CALL_FORMATS = {
    "qwen3_coder": _qwen_call,
    "step3p5": _qwen_call,
    "step5": _qwen_call,
    "nanbeige": _qwen_call,
    "granite_toolcall_parser": _qwen_call,
    "glm": _glm_call,
    "ling3": _glm_call,
    "minicpm5": _minicpm_call,
}


def _place_tool(parameters):
    return Tool(type="function", function=Function(name="place", parameters=parameters))


class TestRefParamTypes(CustomTestCase):
    def _parse(self, *, parser, text, parameters, chunk_size=None):
        tools = [_place_tool(parameters)]
        detector = FunctionCallParser.ToolCallParserEnum[parser]()
        if chunk_size is None:
            calls = detector.detect_and_parse(text, tools).calls
        else:
            calls = []
            for start in range(0, len(text), chunk_size):
                chunk = text[start : start + chunk_size]
                calls.extend(detector.parse_streaming_increment(chunk, tools).calls)
        return json.loads("".join(call.parameters or "" for call in calls))

    def test_pydantic_tool_arguments_keep_declared_types(self):
        parameters = PlaceArgs.model_json_schema()
        for parser, build_call in CALL_FORMATS.items():
            for chunk_size in (None, 1, 7):
                with self.subTest(parser=parser, chunk_size=chunk_size):
                    arguments = self._parse(
                        parser=parser,
                        text=build_call(PLACE_VALUES),
                        parameters=parameters,
                        chunk_size=chunk_size,
                    )
                    self.assertEqual(arguments, PLACE_ARGUMENTS)

    def test_infer_type_follows_local_refs(self):
        root = {
            "type": "object",
            "$defs": {
                "Count": {"type": "integer"},
                "Alias": {"$ref": "#/$defs/Count"},
                "Loop": {"$ref": "#/$defs/Loop"},
                "Tree": {"anyOf": [{"$ref": "#/$defs/Tree"}, {"type": "array"}]},
                "a/b": {"type": "boolean"},
            },
            "definitions": {"Legacy": {"enum": [1, 2]}},
        }
        cases = [
            ({"$ref": "#/$defs/Alias"}, "integer"),
            ({"$ref": "#/definitions/Legacy"}, "integer"),
            ({"$ref": "#/$defs/a~1b"}, "boolean"),
            ({"$ref": "#"}, "object"),
            ({"allOf": [{"$ref": "#/$defs/Count"}], "default": 1}, "integer"),
            ({"anyOf": [{"$ref": "#/$defs/Count"}, {"type": "string"}]}, "string"),
            ({"$ref": "#/$defs/Count", "type": "string"}, "string"),
            ({"$ref": "#/$defs/Tree"}, "array"),
            ({"$ref": "#/$defs/Loop"}, None),
            ({"$ref": "#/$defs/Missing"}, None),
            ({"$ref": "https://example.com/count.json"}, None),
        ]
        for schema, expected in cases:
            with self.subTest(schema=schema):
                self.assertEqual(infer_type_from_json_schema(schema, root), expected)

    def test_densely_linked_refs_are_expanded_once(self):
        """Path-by-path expansion of this schema would never finish."""
        names = [str(index) for index in range(40)]
        root = {
            "$defs": {
                name: {"anyOf": [{"$ref": f"#/$defs/{other}"} for other in names]}
                for name in names
            }
        }
        root["$defs"]["39"] = {"type": "object"}
        self.assertEqual(
            infer_type_from_json_schema({"$ref": "#/$defs/0"}, root), "object"
        )


if __name__ == "__main__":
    unittest.main()
