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

"""Paddle Janus processor."""

from typing import Optional, Union

from ..feature_extraction_utils import BatchFeature
from ..image_utils import ImageInput
from ..processing_utils import MultiModalData, ProcessingKwargs, ProcessorMixin, Unpack
from ..tokenizer_utils_base import PreTokenizedInput, TextInput

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful language and vision assistant. "
    "You are able to understand the visual content that the user provides, "
    "and assist the user with a variety of tasks using natural language.\n\n"
)


class JanusProcessorKwargs(ProcessingKwargs, total=False):
    _defaults = {
        "text_kwargs": {"padding": False, "generation_mode": "text"},
    }


class JanusProcessor(ProcessorMixin):
    attributes = ["image_processor", "tokenizer"]
    image_processor_class = "AutoImageProcessor"
    tokenizer_class = "AutoTokenizer"

    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        chat_template=None,
        use_default_system_prompt=False,
        num_image_tokens=576,
        **kwargs,
    ):
        del kwargs
        self.image_token = getattr(tokenizer, "image_token", None) or "<image_placeholder>"
        self.boi_token = getattr(tokenizer, "boi_token", None) or "<begin_of_image>"
        self.eoi_token = getattr(tokenizer, "eoi_token", None) or "<end_of_image>"
        self.num_image_tokens = int(num_image_tokens)
        self.use_default_system_prompt = use_default_system_prompt
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token) if tokenizer is not None else None
        super().__init__(image_processor, tokenizer, chat_template=chat_template)

    @property
    def image_seq_len(self):
        return self.num_image_tokens

    def get_image_prompt(self):
        return f"{self.boi_token}{self.image_token * self.num_image_tokens}{self.eoi_token}"

    def __call__(
        self,
        images: Optional[ImageInput] = None,
        text: Union[TextInput, PreTokenizedInput, list[TextInput], list[PreTokenizedInput]] = None,
        **kwargs: Unpack[JanusProcessorKwargs],
    ) -> BatchFeature:
        if text is None and images is None:
            raise ValueError("You must specify either text or images.")
        output_kwargs = self._merge_kwargs(
            JanusProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )
        generation_mode = output_kwargs["text_kwargs"].pop("generation_mode", "text")
        return_tensors = output_kwargs["text_kwargs"].pop("return_tensors", None)

        prompt_strings = []
        one_image_tokens = self.get_image_prompt()
        if text is not None:
            if isinstance(text, str):
                text = [text]
            elif not (isinstance(text, (list, tuple)) and all(isinstance(t, str) for t in text)):
                raise ValueError("Invalid input text. Please provide a string or a list of strings.")
            for prompt in text:
                prompt = prompt.replace(self.image_token, one_image_tokens)
                if self.use_default_system_prompt and generation_mode == "text":
                    prompt = DEFAULT_SYSTEM_PROMPT + prompt
                if generation_mode == "image":
                    prompt += self.boi_token
                prompt_strings.append(prompt)
            text_inputs = self.tokenizer(prompt_strings, **output_kwargs["text_kwargs"], return_tensors=None)
        else:
            text_inputs = {}

        image_inputs = {}
        if images is not None and generation_mode != "image":
            image_kwargs = output_kwargs["images_kwargs"].copy()
            image_kwargs.pop("return_tensors", None)
            image_outputs = self.image_processor(images=images, return_tensors=None, **image_kwargs)
            image_inputs["pixel_values"] = image_outputs["pixel_values"]

        return BatchFeature(data={**text_inputs, **image_inputs}, tensor_type=return_tensors)

    def _get_num_multimodal_tokens(self, image_sizes=None, **kwargs):
        vision_data = {}
        if image_sizes is not None:
            vision_data["num_image_tokens"] = [self.num_image_tokens for _ in image_sizes]
            vision_data["num_image_patches"] = [self.num_image_tokens for _ in image_sizes]
        return MultiModalData(**vision_data)

    def post_process_image_text_to_text(
        self, generated_outputs, skip_special_tokens=True, clean_up_tokenization_spaces=False, **kwargs
    ):
        return self.tokenizer.batch_decode(
            generated_outputs,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            **kwargs,
        )

    @property
    def model_input_names(self):
        tokenizer_input_names = self.tokenizer.model_input_names
        image_processor_input_names = self.image_processor.model_input_names
        return list(dict.fromkeys(tokenizer_input_names + image_processor_input_names))


__all__ = ["JanusProcessor"]
