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

"""Paddle Janus image processor."""

from __future__ import annotations

import numpy as np
from PIL import Image

from ..feature_extraction_utils import BatchFeature
from ..image_processing_utils import BaseImageProcessor
from ..image_utils import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, load_image


def _to_pil(image) -> Image.Image:
    if isinstance(image, (str, Image.Image)):
        image = load_image(image)
    elif hasattr(image, "numpy"):
        image = image.numpy()
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    array = np.asarray(image)
    if array.ndim == 3 and array.shape[0] == 3 and array.shape[-1] != 3:
        array = array.transpose(1, 2, 0)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("JanusImageProcessor expects RGB images with shape [H, W, 3].")
    if array.dtype != np.uint8:
        if array.max() <= 1.0:
            array = array * 255
        array = array.astype(np.uint8)
    return Image.fromarray(array).convert("RGB")


def _flatten_images(images):
    if images is None:
        return []
    if isinstance(images, (str, Image.Image)) or not isinstance(images, (list, tuple)):
        return [images]
    flat = []
    for image in images:
        if isinstance(image, (list, tuple)):
            flat.extend(_flatten_images(image))
        else:
            flat.append(image)
    return flat


def _size_value(size):
    if isinstance(size, dict):
        height = size.get("height", size.get("shortest_edge", size.get("longest_edge")))
        width = size.get("width", size.get("shortest_edge", size.get("longest_edge")))
        if height != width:
            raise ValueError(f"Janus expects a square resize target, got {size}.")
        return int(height)
    return int(size)


class JanusImageProcessor(BaseImageProcessor):
    model_input_names = ["pixel_values"]

    def __init__(
        self,
        do_resize=True,
        size=None,
        min_size=14,
        resample=None,
        do_rescale=True,
        rescale_factor=1 / 255,
        do_normalize=True,
        image_mean=None,
        image_std=None,
        do_convert_rgb=True,
        do_pad=True,
        background_color=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.do_resize = do_resize
        self.size = size or {"height": 384, "width": 384}
        self.min_size = min_size
        self.resample = resample or Image.Resampling.BICUBIC
        self.do_rescale = do_rescale
        self.rescale_factor = rescale_factor
        self.do_normalize = do_normalize
        self.image_mean = image_mean if image_mean is not None else OPENAI_CLIP_MEAN
        self.image_std = image_std if image_std is not None else OPENAI_CLIP_STD
        self.do_convert_rgb = do_convert_rgb
        self.do_pad = do_pad
        if background_color is None:
            self.background_color = (127, 127, 127)
        elif isinstance(background_color, int):
            self.background_color = (background_color, background_color, background_color)
        else:
            self.background_color = tuple(background_color)

    def fetch_images(self, images):
        if isinstance(images, (list, tuple)):
            return [self.fetch_images(image) for image in images]
        return _to_pil(images)

    def _resize(self, image: Image.Image, size, resample):
        target = _size_value(size)
        width, height = image.size
        delta = target / max(height, width)
        new_height = max(round(height * delta), self.min_size)
        new_width = max(round(width * delta), self.min_size)
        if (new_width, new_height) == (width, height):
            return image
        return image.resize((new_width, new_height), resample=resample)

    def _pad_to_square(self, image: Image.Image, background_color):
        width, height = image.size
        if width == height:
            return image
        max_dim = max(width, height)
        canvas = Image.new("RGB", (max_dim, max_dim), tuple(int(c) for c in background_color))
        offset_x = (max_dim - width) // 2
        offset_y = (max_dim - height) // 2
        canvas.paste(image, (offset_x, offset_y))
        return canvas

    def preprocess(self, images, return_tensors=None, **kwargs):
        if images is None:
            return BatchFeature(data={}, tensor_type=return_tensors)
        do_resize = kwargs.get("do_resize", self.do_resize)
        size = kwargs.get("size", self.size)
        resample = kwargs.get("resample", self.resample)
        do_rescale = kwargs.get("do_rescale", self.do_rescale)
        rescale_factor = kwargs.get("rescale_factor", self.rescale_factor)
        do_normalize = kwargs.get("do_normalize", self.do_normalize)
        image_mean = kwargs.get("image_mean", self.image_mean)
        image_std = kwargs.get("image_std", self.image_std)
        do_convert_rgb = kwargs.get("do_convert_rgb", self.do_convert_rgb)
        do_pad = kwargs.get("do_pad", self.do_pad)
        background_color = kwargs.get("background_color", self.background_color)

        flat_images = _flatten_images(self.fetch_images(images))
        processed = []
        mean = np.asarray(image_mean, dtype="float32")
        std = np.asarray(image_std, dtype="float32")
        for image in flat_images:
            image = _to_pil(image) if do_convert_rgb else image
            if do_resize:
                image = self._resize(image, size, resample)
            if do_pad:
                image = self._pad_to_square(image, background_color)
            array = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image).astype("float32")
            if do_rescale:
                array = array * rescale_factor
            if do_normalize:
                array = (array - mean) / std
            processed.append(array.transpose(2, 0, 1))

        if not processed:
            pixel_values = np.zeros([0, 3, 1, 1], dtype="float32")
        else:
            pixel_values = np.stack(processed, axis=0)
        return BatchFeature(data={"pixel_values": pixel_values}, tensor_type=return_tensors)

    def __call__(self, images, return_tensors=None, **kwargs):
        return self.preprocess(images, return_tensors=return_tensors, **kwargs)

    def to_dict(self):
        output = super().to_dict()
        output.pop("_valid_processor_keys", None)
        return output


__all__ = ["JanusImageProcessor"]
