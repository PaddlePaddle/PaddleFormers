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

from paddleformers.datasets.template.template import TEMPLATES


class _TextTokenizer:
    """Returns each text piece as its own "id" so the rendered string can be compared directly."""

    bos_token_id = "<｜hy_begin▁of▁sentence｜>"
    eos_token_id = "<｜hy_place▁holder▁no▁2｜>"

    def encode(self, text, add_special_tokens=False):
        return [text]


MESSAGES = [
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello!"},
    {"role": "user", "content": "2+2?"},
    {"role": "assistant", "content": "4"},
]


def _render(system=None):
    pairs = TEMPLATES["hunyuan"].encode_multiturn(_TextTokenizer(), MESSAGES, system)
    return "".join(piece for prompt, response in pairs for piece in prompt + response)


# Expected strings follow tencent/Hunyuan-0.5B-Instruct's chat_template (apply_chat_template output).
def test_hunyuan_template_without_system():
    assert _render() == (
        "<｜hy_begin▁of▁sentence｜><｜hy_User｜>Hi<｜hy_Assistant｜>Hello!<｜hy_place▁holder▁no▁2｜>"
        "<｜hy_User｜>2+2?<｜hy_Assistant｜>4<｜hy_place▁holder▁no▁2｜>"
    )


def test_hunyuan_template_closes_system_prompt():
    assert _render(system="Be brief.") == (
        "<｜hy_begin▁of▁sentence｜>Be brief.<｜hy_place▁holder▁no▁3｜>"
        "<｜hy_User｜>Hi<｜hy_Assistant｜>Hello!<｜hy_place▁holder▁no▁2｜>"
        "<｜hy_User｜>2+2?<｜hy_Assistant｜>4<｜hy_place▁holder▁no▁2｜>"
    )
