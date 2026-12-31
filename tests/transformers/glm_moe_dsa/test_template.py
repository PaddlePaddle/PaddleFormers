# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json

from paddleformers.datasets.template.template import TEMPLATES


class _TextTokenizer:
    """Returns each text piece as its own "id" so the rendered string can be compared directly."""

    bos_token_id = None
    eos_token_id = None

    def encode(self, text, add_special_tokens=False):
        return [text]


TOOLS = json.dumps([{"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}])
TOOLS_PROMPT = (
    "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
    '{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}'
    "\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:"
    "\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"
    "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>"
)
MESSAGES = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]


def _render(system=None, tools=None):
    pairs = TEMPLATES["glm_moe_dsa"].encode_multiturn(_TextTokenizer(), MESSAGES, system, tools)
    return "".join(piece for prompt, response in pairs for piece in prompt + response)


# Expected strings follow zai-org/GLM-5 chat_template.jinja (apply_chat_template output).
def test_glm5_template_without_system():
    assert _render() == "[gMASK]<sop><|user|>Q<|assistant|></think>A"


def test_glm5_template_system_prompt_has_single_prefix():
    assert _render(system="SYS") == "[gMASK]<sop><|system|>SYS<|user|>Q<|assistant|></think>A"


def test_glm5_template_tools_only():
    assert _render(tools=TOOLS) == "[gMASK]<sop>" + TOOLS_PROMPT + "<|user|>Q<|assistant|></think>A"


def test_glm5_template_tools_before_system_prompt():
    assert (
        _render(system="SYS", tools=TOOLS)
        == "[gMASK]<sop>" + TOOLS_PROMPT + "<|system|>SYS<|user|>Q<|assistant|></think>A"
    )


def test_glm5_template_empty_tool_list_adds_no_tools_turn():
    # "tools": [] reaches the template as the string "[]"; the official template's
    # {% if tools %} skips the tools turn for an empty list.
    assert _render(system="SYS", tools="[]") == "[gMASK]<sop><|system|>SYS<|user|>Q<|assistant|></think>A"
    assert _render(tools="[]") == "[gMASK]<sop><|user|>Q<|assistant|></think>A"


def test_default_hook_keeps_system_and_tools_in_one_system_turn():
    # Templates that do not override _format_system_and_tools (here qwen3) render the
    # system prompt followed by the tool prompt inside a single system turn.
    pairs = TEMPLATES["qwen3"].encode_multiturn(_TextTokenizer(), MESSAGES, "SYS", TOOLS)
    rendered = "".join(piece for prompt, response in pairs for piece in prompt + response)
    tool_text = TEMPLATES["qwen3"].format_tools.apply(content=TOOLS)[0]
    assert rendered.startswith("<|im_start|>system\nSYS" + tool_text + "<|im_end|>\n<|im_start|>user\nQ")
    assert rendered.count("<|im_start|>system") == 1
