# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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

import inspect
import math
import os
from typing import List

import numpy as np
import paddle
from scipy.linalg import block_diag

from paddleformers.peft.lora import LoRAModel

from .SFTDataset import Sequence


def _pad_and_stack_multimodal_tensors(tensors, padding_value=0):
    max_length = max(tensor.shape[0] for tensor in tensors)
    padded_tensors = []
    for tensor in tensors:
        padding_length = max_length - tensor.shape[0]
        if padding_length > 0:
            padding = paddle.full(
                [padding_length, *tensor.shape[1:]],
                padding_value,
                dtype=tensor.dtype,
            )
            tensor = paddle.concat([tensor, padding], axis=0)
        padded_tensors.append(tensor)
    return paddle.stack(padded_tensors, axis=0)


def _pack_molmo_multimodal_inputs(batch_sequence):
    """Merge Molmo inputs for samples packed into one token sequence."""
    images = []
    image_masks = []
    image_input_idx = []
    token_offset = 0

    for sequence in batch_sequence:
        mm_inputs = sequence.mm_inputs
        molmo_keys = ("images", "image_masks", "image_input_idx")
        present_keys = [key for key in molmo_keys if key in mm_inputs]
        if not any(key in mm_inputs for key in ("image_masks", "image_input_idx")):
            token_offset += len(sequence.token_ids)
            continue
        if present_keys and len(present_keys) != len(molmo_keys):
            missing_keys = sorted(set(molmo_keys) - set(present_keys))
            raise ValueError(f"Incomplete Molmo multimodal inputs; missing {missing_keys}.")

        if present_keys:
            images.append(paddle.to_tensor(mm_inputs["images"]))
            image_masks.append(paddle.to_tensor(mm_inputs["image_masks"]))
            indices = paddle.to_tensor(mm_inputs["image_input_idx"]).clone()
            if "input_ids" in mm_inputs:
                # Processor indices refer to its image-only prompt, not the
                # final template tokens (which may prepend a system prompt).
                source = np.asarray(mm_inputs["input_ids"]).reshape(-1).tolist()
                valid_indices = indices.numpy()[indices.numpy() >= 0]
                if valid_indices.size:
                    first, last = int(valid_indices.min()), int(valid_indices.max())
                    if last >= len(source):
                        raise ValueError(
                            "Molmo image indices exceed the processor token sequence. "
                            f"source_length={len(source)}, sequence_length={len(sequence.token_ids)}, "
                            f"first={first}, last={last}."
                        )
                    image_span = source[first : last + 1]
                    tokens = list(sequence.token_ids)
                    starts = [
                        start
                        for start in range(len(tokens) - len(image_span) + 1)
                        if tokens[start : start + len(image_span)] == image_span
                    ]
                    if len(starts) != 1:
                        raise ValueError(
                            "Cannot uniquely locate Molmo image tokens in the formatted sequence. "
                            f"sequence_length={len(tokens)}, source_length={len(source)}, "
                            f"first={first}, last={last}, matches={len(starts)}. "
                            "No match can indicate truncation or changed tokens; multiple matches are ambiguous."
                        )
                    indices = paddle.where(indices >= 0, indices + starts[0] - first, indices)
            indices = paddle.where(indices >= 0, indices + token_offset, indices)
            image_input_idx.append(indices)

        token_offset += len(sequence.token_ids)

    if not images:
        return None, None, None

    return (
        paddle.concat(images, axis=0),
        paddle.concat(image_masks, axis=0),
        paddle.concat(image_input_idx, axis=0),
    )


def _pad_and_stack_optional_multimodal_tensors(tensors, padding_value=0):
    """Stack packed rows, padding rows without images and rows with fewer crops."""
    reference = next((tensor for tensor in tensors if tensor is not None), None)
    if reference is None:
        return None

    empty = paddle.empty([0, *reference.shape[1:]], dtype=reference.dtype)
    return _pad_and_stack_multimodal_tensors(
        [tensor if tensor is not None else empty for tensor in tensors],
        padding_value=padding_value,
    )


def calc_padding_size(seq_len: int, training_args) -> int:
    """
    Calculate appropriate padding size based on training parameters

    Args:
        seq_len (int): Sequence length
        training_args: Training parameter object

    Returns:
        int: Aligned sequence length
    """
    cp_size = training_args.context_parallel_size
    sp_size = training_args.tensor_model_parallel_size if training_args.sequence_parallel else 1
    padding_to_size = 2 if cp_size * sp_size > 1 else 1
    if training_args.fp8:
        padding_to_size = (padding_to_size + 3) // 4 * 4
    padding_to_size = padding_to_size * cp_size * sp_size
    return math.ceil(seq_len / padding_to_size) * padding_to_size


def _pad_and_concat_multimodal_tensors(tensors, pad_value=0):
    """Pad non-batch dimensions to a common shape before concatenating."""
    tensors = [paddle.to_tensor(tensor) for tensor in tensors]
    if not tensors:
        return paddle.to_tensor([])

    rank = len(tensors[0].shape)
    if any(len(tensor.shape) != rank for tensor in tensors):
        raise ValueError("Multimodal tensors in the same batch must have the same rank.")

    max_shape = [max(tensor.shape[axis] for tensor in tensors) for axis in range(1, rank)]
    padded_tensors = []
    for tensor in tensors:
        target_shape = [tensor.shape[0], *max_shape]
        if list(tensor.shape) == target_shape:
            padded_tensors.append(tensor)
            continue

        padded_tensor = paddle.full(target_shape, pad_value, dtype=tensor.dtype)
        padded_tensor[tuple(slice(0, size) for size in tensor.shape)] = tensor
        padded_tensors.append(padded_tensor)

    return paddle.concat(padded_tensors, axis=0)


def dpo_collate_fn(
    batch,
    tokenizer,
    training_args,
    max_seq_len=None,
    padding_free=False,
    use_filtered_label_loss=True,
    use_response_score_delta=False,
):
    """Convert batch data into tensor for DPO.

    Args:
        batch (List[List[Sequence]]): Batch of input sequences containing multiple data samples.
            Each sample is a list of Sequence objects containing tokenized data components.
        tokenizer (Tokenizer): Text tokenizer for processing sequence components.
        max_seq_len (int, optional): Maximum sequence length for padding/truncation.
            If None, will raise ValueError. Defaults to None.
        padding_free (bool, optional): Whether to perform padding-free concatenation.
            If True, concatenates sequences without explicit padding. Defaults to False.
        use_filtered_label_loss (bool, optional): Whether to use sparse indexing for loss calculation.
            Enables memory-efficient indexing for large sequences. Defaults to True.
        use_response_score_delta (bool, optional): Whether to include response score deltas in the output.
            If True, returns score deltas along with other tensors. Defaults to False.

    Returns:
        Dict[str, np.ndarray]: Processed tensor dictionary containing:
            - input_ids (int32): Padded token ids [batch_size, max_seq_len]
            - position_ids (int32): Position ids [batch_size, max_seq_len]
            - response_labels (int32): Response labels [batch_size, max_seq_len]
            - response_indexs (int32): Response span indices [batch_size, 4]
            - attention_mask (float32, optional): Attention mask matrix [batch_size, 1, max_seq_len, max_seq_len]
            - attn_mask_startend_row_indices (int32, optional): Sparse attention row indices [batch_size, max_seq_len]
            - score_deltas (float32, optional): Response score deltas [batch_size, 1]. Only returned if use_response_score_delta is True.
    """
    # batch = [
    #     [Sequence1],             # sequences1, when packing = False, the sequences contains only 1 sample
    #     [Sequence2, Sequence3]   # sequences2, when packing = True, the sequences contains >= 1 samples
    # ]

    # 1.max_seq_len
    if padding_free:
        batch = [sum(batch, [])]
        max_seq_len = sum(len(sequence.token_ids) for sequences in batch for sequence in sequences)
        # batch = [[Sequence1, Sequence2, Sequence3]]
    if not max_seq_len:
        max_seq_len = max(sum(len(sequence.token_ids) for sequence in sequences) for sequences in batch)
    max_seq_len = calc_padding_size(max_seq_len, training_args)

    # 2.init input_dict
    input_dict = {
        "input_ids": [],
        "position_ids": [],
        "response_labels": [],
        "response_indexs": [],
    }
    if use_response_score_delta:
        input_dict["score_deltas"] = []

    sequence = batch[0][0]
    if sequence.attn_mask_startend_row_indices is not None:
        input_dict["attn_mask_startend_row_indices"] = []
        use_attn_mask_startend_row_indices = True
    elif sequence.attention_mask is not None:
        input_dict["attention_mask"] = []
        use_attn_mask_startend_row_indices = False
    else:
        raise ValueError("attention_mask and attn_mask_startend_row_indices are both None.")

    # 3.iterate batch
    sequence_sum_flatten = 0
    for i, sequences in enumerate(batch):
        # 3.1 padding
        difference = max_seq_len - sum([len(sequence.token_ids) for sequence in sequences])
        input_dict["input_ids"].append(sum([sequence.token_ids for sequence in sequences], []) + [0] * difference)
        input_dict["position_ids"].append(
            sum([sequence.position_ids for sequence in sequences], []) + [0] * difference
        )
        input_dict["response_labels"].append(
            sum([sequence.response_labels for sequence in sequences], []) + [-100] * difference
        )

        # 3.2 attention mask
        if use_attn_mask_startend_row_indices:
            start_row_indices = []
            sequence_sum = 0
            for sequence in sequences:
                start_row_indices += [indice + sequence_sum for indice in sequence.attn_mask_startend_row_indices]
                sequence_sum += len(sequence.token_ids)
            input_dict["attn_mask_startend_row_indices"].append(
                [start_row_indices + list(range(start_row_indices[-1], max_seq_len))]
            )
        else:
            input_dict["attention_mask"].append(
                # (s,s) -> (1,s,s)
                np.expand_dims(
                    # pad to max_loength
                    np.pad(
                        # block attention_mask
                        block_diag(*[sequence.attention_mask for sequence in sequences]),
                        pad_width=((0, difference), (0, difference)),
                        mode="constant",
                        constant_values=False,
                    ),
                    axis=0,
                )
            )

        # 3.3 response_index & score_delta
        sequence_sum = 0
        for sequence in sequences:
            # bs, chosen_response_start_index, rejeted_response_start_index, rejeted_response_end_index + 1
            if use_filtered_label_loss:
                # per_token_logps will be [batch_size * seq_len], the response_index is the absolute index of the batch
                response_index = [
                    i,
                    sequence.response_index[0] + sequence_sum_flatten,
                    sequence.response_index[1] + sequence_sum_flatten,
                    sequence.response_index[2] + sequence_sum_flatten,
                ]
                sequence_sum_flatten += sequence.response_index[2]
            else:
                # per_token_logps will be [batch_size, seq_len], the response_index is the relative index of the sequences
                response_index = [
                    i,
                    sequence.response_index[0] + sequence_sum,
                    sequence.response_index[1] + sequence_sum,
                    sequence.response_index[2] + sequence_sum,
                ]
                sequence_sum += len(sequence.token_ids)
            input_dict["response_indexs"].append(response_index)
            if use_response_score_delta:
                input_dict["score_deltas"].append(sequence.score_delta)

    # 4.convert to np.array
    for key in input_dict:
        if key == "attention_mask":
            input_dict[key] = np.array(input_dict[key], dtype=np.float32)
        elif key == "attn_mask_startend_row_indices":
            input_dict[key] = np.array(input_dict[key], dtype=np.int32)[..., None]
        else:
            input_dict[key] = np.array(input_dict[key])

    return input_dict


def mm_dpo_collate_fn(
    batch,
    tokenizer,
    training_args,
    max_seq_len=None,
    padding_free=False,
    use_filtered_label_loss=True,
    use_response_score_delta=False,
    model=None,
):
    """Convert batch data into tensor for DPO.

    Args:
        batch (List[List[Sequence]]): Batch of input sequences containing multiple data samples.
            Each sample is a list of Sequence objects containing tokenized data components.
        tokenizer (Tokenizer): Text tokenizer for processing sequence components.
        max_seq_len (int, optional): Maximum sequence length for padding/truncation.
            If None, will raise ValueError. Defaults to None.
        padding_free (bool, optional): Whether to perform padding-free concatenation.
            If True, concatenates sequences without explicit padding. Defaults to False.
        use_filtered_label_loss (bool, optional): Whether to use sparse indexing for loss calculation.
            Enables memory-efficient indexing for large sequences. Defaults to True.
        use_response_score_delta (bool, optional): Whether to include response score deltas in the output.
            If True, returns score deltas along with other tensors. Defaults to False.
        model (Optional[Union[LoRAModel, None]], optional): The model instance, used for certain attribute checks.
            If provided, checks for specific attributes like "get_rope_index" and "get_token_type_ids".
            Defaults to None.

    Returns:
        Dict[str, np.ndarray]: Processed tensor dictionary containing:
            - input_ids (int32): Padded token ids [batch_size, max_seq_len]
            - position_ids (int32): Position ids [batch_size, max_seq_len]
            - response_labels (int32): Response labels [batch_size, max_seq_len]
            - response_indexs (int32): Response span indices [batch_size, 4]
            - attention_mask (float32, optional): Attention mask matrix [batch_size, 1, max_seq_len, max_seq_len]
            - attn_mask_startend_row_indices (int32, optional): Sparse attention row indices [batch_size, max_seq_len]
            - score_deltas (float32, optional): Response score deltas [batch_size, 1]. Only returned if use_response_score_delta is True.
            - pixel_values (np.ndarray): Image pixel values [batch_size, num_channels, height, width]
            - image_grid_thw (List[List[int]]): Image grid dimensions [batch_size, 3] (time, height, width)
            - pixel_values_videos (np.ndarray): Video pixel values [batch_size, num_frames, num_channels, height, width]
            - video_grid_thw (List[List[int]]): Video grid dimensions [batch_size, 3] (time, height, width)
    """
    # batch = [
    #     [Sequence1],             # sequences1, when packing = False, the sequences contains only 1 sample
    #     [Sequence2, Sequence3]   # sequences2, when packing = True, the sequences contains >= 1 samples
    # ]

    # 1.max_seq_len & get_rope_func & get_token_type_func
    if padding_free:
        batch = [sum(batch, [])]
        max_seq_len = sum(len(sequence.token_ids) for sequences in batch for sequence in sequences)
        # batch = [[Sequence1, Sequence2, Sequence3]]
    if not max_seq_len:
        max_seq_len = max(sum(len(sequence.token_ids) for sequence in sequences) for sequences in batch)
    max_seq_len = calc_padding_size(max_seq_len, training_args)

    if isinstance(model, LoRAModel):
        model = model.model.base_model

    if model is not None and hasattr(model, "get_rope_index"):
        get_rope_func = model.get_rope_index  # transformers < 4.52.0 or lora
    elif model is not None and hasattr(model, "model") and hasattr(model.model, "get_rope_index"):
        get_rope_func = model.model.get_rope_index  # transformers >= 4.52.0
    else:
        get_rope_func = None
    bs_idx_in_rope = 1

    if model is not None and hasattr(model, "get_token_type_ids"):
        get_token_type_func = model.get_token_type_ids  # transformers < 4.52.0
    elif model is not None and hasattr(model, "model") and hasattr(model.model, "get_token_type_ids"):
        get_token_type_func = model.model.get_token_type_ids  # transformers >= 4.52.0
    else:
        get_token_type_func = None

    # 2.init input_dict
    input_dict = {
        "input_ids": [],
        "position_ids": [],
        "response_labels": [],
        "response_indexs": [],
    }
    if use_response_score_delta:
        input_dict["score_deltas"] = []

    sequence = batch[0][0]
    if sequence.attn_mask_startend_row_indices is not None:
        input_dict["attn_mask_startend_row_indices"] = []
        use_attn_mask_startend_row_indices = True
    elif sequence.attention_mask is not None:
        input_dict["attention_mask"] = []
        use_attn_mask_startend_row_indices = False
    else:
        raise ValueError("attention_mask and attn_mask_startend_row_indices are both None.")

    if get_token_type_func is not None:
        input_dict["token_type_ids"] = []
        input_dict["images"] = []
        input_dict["grid_thw"] = []
    else:
        input_dict["pixel_values"] = []
        input_dict["image_grid_thw"] = []
        input_dict["pixel_values_videos"] = []
        input_dict["video_grid_thw"] = []

    # 3.iterate batch
    sequence_sum_flatten = 0
    for i, sequences in enumerate(batch):
        # 3.1 input_ids & response_labels
        difference = max_seq_len - sum([len(sequence.token_ids) for sequence in sequences])
        padded_token_ids = sum([sequence.token_ids for sequence in sequences], []) + [0] * difference
        input_dict["input_ids"].append(padded_token_ids)
        input_dict["response_labels"].append(
            sum([sequence.response_labels for sequence in sequences], []) + [-100] * difference
        )

        # 3.2 attention mask
        if use_attn_mask_startend_row_indices:
            start_row_indices = []
            sequence_sum = 0
            for sequence in sequences:
                start_row_indices += [indice + sequence_sum for indice in sequence.attn_mask_startend_row_indices]
                sequence_sum += len(sequence.token_ids)
            input_dict["attn_mask_startend_row_indices"].append(
                [start_row_indices + list(range(start_row_indices[-1], max_seq_len))]
            )
        else:
            input_dict["attention_mask"].append(
                # (s,s) -> (1,s,s)
                np.expand_dims(
                    # pad to max_loength
                    np.pad(
                        # block attention_mask
                        block_diag(*[sequence.attention_mask for sequence in sequences]),
                        pad_width=((0, difference), (0, difference)),
                        mode="constant",
                        constant_values=False,
                    ),
                    axis=0,
                )
            )

        # 3.3 response_index & score_delta
        sequence_sum = 0
        for sequence in sequences:
            # bs, chosen_response_start_index, rejeted_response_start_index, rejeted_response_end_index + 1
            if use_filtered_label_loss:
                # per_token_logps will be [batch_size * seq_len], the response_index is the absolute index of the batch
                response_index = [
                    i,
                    sequence.response_index[0] + sequence_sum_flatten,
                    sequence.response_index[1] + sequence_sum_flatten,
                    sequence.response_index[2] + sequence_sum_flatten,
                ]
                sequence_sum_flatten += sequence.response_index[2]
            else:
                # per_token_logps will be [batch_size, seq_len], the response_index is the relative index of the sequences
                response_index = [
                    i,
                    sequence.response_index[0] + sequence_sum,
                    sequence.response_index[1] + sequence_sum,
                    sequence.response_index[2] + sequence_sum,
                ]
                sequence_sum += len(sequence.token_ids)
            input_dict["response_indexs"].append(response_index)
            if use_response_score_delta:
                input_dict["score_deltas"].append(sequence.score_delta)

        # 3.4 vl-parameters & vl-position_ids
        original_position_ids = []
        pixel_values = []
        image_grid_thw = []
        pixel_values_videos = []
        video_grid_thw = []
        for seq in sequences:
            mm_inputs = seq.mm_inputs
            if "pixel_values" in mm_inputs:
                pixel_values.append(mm_inputs["pixel_values"])
            if "image_grid_thw" in mm_inputs:
                image_grid_thw.extend(mm_inputs["image_grid_thw"])
            if "pixel_values_videos" in mm_inputs:
                pixel_values_videos.append(mm_inputs["pixel_values_videos"])
            if "video_grid_thw" in mm_inputs:
                video_grid_thw.extend(mm_inputs["video_grid_thw"])
            if get_rope_func is not None:
                chosen_len = seq.response_index[1] - seq.response_index[0]
                rejected_len = seq.response_index[2] - seq.response_index[1]
                chosen_input_ids = seq.token_ids[:-rejected_len]
                rejected_input_ids = chosen_input_ids[:-chosen_len] + seq.token_ids[-rejected_len:]
                func_params = inspect.signature(get_rope_func).parameters.keys()
                filtered_args = {k: paddle.to_tensor(mm_inputs[k]) for k in func_params if k in mm_inputs}

                res_position_ids = []
                for i, input_ids in enumerate([chosen_input_ids, rejected_input_ids]):
                    if seq.has_mm[i]:
                        input_ids_tensor = paddle.to_tensor([input_ids])
                        call_args = dict(filtered_args)
                        if "mm_token_type_ids" in func_params and "mm_token_type_ids" not in call_args:
                            rope_model = get_rope_func.__self__
                            mm_token_type_ids = paddle.zeros_like(input_ids_tensor)
                            if hasattr(rope_model, "image_token_id") and rope_model.image_token_id is not None:
                                mm_token_type_ids[input_ids_tensor == rope_model.image_token_id] = 1
                            if hasattr(rope_model, "video_token_id") and rope_model.video_token_id is not None:
                                mm_token_type_ids[input_ids_tensor == rope_model.video_token_id] = 2
                            call_args["mm_token_type_ids"] = mm_token_type_ids
                        pos_ids, _ = get_rope_func(input_ids=input_ids_tensor, **call_args)
                        res_position_ids.append(pos_ids)
                    else:
                        input_ids = paddle.to_tensor([input_ids])
                        res_position_ids.append(
                            paddle.arange(input_ids.shape[1]).view(1, 1, -1).expand(3, input_ids.shape[0], -1)
                        )
                original_position_ids.append(
                    paddle.concat([res_position_ids[0], res_position_ids[1][:, :, -rejected_len:]], axis=-1)
                )

        if len(original_position_ids) > 0:
            original_position_ids = paddle.concat(original_position_ids, axis=-1)
            padded_position_ids = paddle.nn.functional.pad(
                original_position_ids, pad=[0, max_seq_len - original_position_ids.shape[2]]
            )
        else:
            padded_position_ids = []
        if len(pixel_values) > 0:
            pixel_values = paddle.concat(pixel_values, axis=0)
        if len(pixel_values_videos) > 0:
            pixel_values_videos = paddle.concat(pixel_values_videos, axis=0)

        if get_token_type_func is not None:  # ernie45vl
            bs_idx_in_rope = 0
            padded_position_ids = padded_position_ids.transpose([1, 2, 0])
            padded_token_type_ids, images, grid_thw = get_token_type_func(
                paddle.to_tensor(padded_token_ids), pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw
            )
            input_dict["position_ids"].append(padded_position_ids)
            input_dict["token_type_ids"].append(padded_token_type_ids)
            input_dict["images"].append(images)
            input_dict["grid_thw"].append(grid_thw)
        else:
            input_dict["position_ids"].append(padded_position_ids)
            input_dict["pixel_values"].append(pixel_values)
            input_dict["image_grid_thw"].append(image_grid_thw)
            input_dict["pixel_values_videos"].append(pixel_values_videos)
            input_dict["video_grid_thw"].append(video_grid_thw)

    # 4.convert to np.array & concat position_ids
    for key in input_dict:
        if key == "attention_mask":
            input_dict[key] = np.array(input_dict[key], dtype=np.float32)
        elif key == "attn_mask_startend_row_indices":
            input_dict[key] = np.array(input_dict[key], dtype=np.int32)[..., None]
        elif key == "position_ids":
            input_dict[key] = paddle.concat(input_dict[key], axis=bs_idx_in_rope)
            input_dict[key] = np.array(input_dict[key])
        else:
            input_dict[key] = np.array(input_dict[key])

    return input_dict


def collate_fn(
    batch: List[List[Sequence]], tokenizer, training_args, model_args, max_seq_len: int, padding_free: bool
):
    """Convert batch of sequences into training tensors.

    Args:
        batch (List[List[Sequence]]): Batch of input sequences
        tokenizer: Tokenizer for text conversion
        model_args: Model configuration parameters
        max_seq_len (int): Maximum sequence length for padding
        padding_free (bool): Whether to flatten the data within a batch to avoid padding

    Returns:
        dict: Dictionary containing:
            - input_ids: Padded token IDs
            - labels: Shifted labels for prediction
    """
    input_keys = ["input_ids", "labels", "position_ids"]
    mtp_depth = training_args.num_nextn_predict_layers
    use_mtp_attention_flexible = getattr(model_args, "mtp_attention_flexible", False) and mtp_depth > 0

    if mtp_depth > 0:
        input_keys.append("nbatch_pack_offset")

    if use_mtp_attention_flexible:
        if model_args.use_attn_mask_startend_row_indices:
            input_keys.append("attn_mask_startend_row_indices")
        else:
            input_keys.append("attention_mask")
        if model_args.use_attn_mask_startend_row_indices:
            input_keys.append("mtp_startend_row_indices_all")
        else:
            input_keys.append("mtp_attn_mask")
        input_keys.append("mtp_hidden_inputs_mask_all")
    else:
        if model_args.use_attn_mask_startend_row_indices:
            input_keys.append("attn_mask_startend_row_indices")
        else:
            input_keys.append("attention_mask")

    return_list = []
    if padding_free:
        batch = [sum(batch, [])]
        max_seq_len = sum(len(item.token_ids) for sequence in batch for item in sequence)
    fixed_tokens_path = os.environ.get("LOAD_FIXED_DATA_PATH")
    fixed_tokens = None
    if fixed_tokens_path:
        rank = paddle.distributed.get_rank() if paddle.distributed.is_initialized() else 0
        seq_len = training_args.max_seq_len
        suffix = f"step0_rank{rank}_seq{seq_len}.npy"
        tokens_file = os.path.join(fixed_tokens_path, f"tokens_{suffix}")
        labels_file = os.path.join(fixed_tokens_path, f"labels_{suffix}")
        fixed_input_ids = np.load(tokens_file).flatten().tolist()
        fixed_labels = np.load(labels_file).flatten().tolist()
        fixed_position_ids = list(range(len(fixed_input_ids)))
        max_seq_len = calc_padding_size(len(fixed_input_ids), training_args)
        fixed_tokens = True
    if not max_seq_len:
        max_seq_len = max(sum(len(item.token_ids) for item in sequence) for sequence in batch)
    max_seq_len = calc_padding_size(max_seq_len, training_args)
    if mtp_depth > 0:
        max_seq_len += mtp_depth

    # mask_seq_len: when mtp_attention_flexible is enabled, masks use (max_seq_len - mtp_depth)
    mask_seq_len = max_seq_len - mtp_depth if use_mtp_attention_flexible else max_seq_len

    for batch_sequence in batch:
        if fixed_tokens is not None:
            original_position_ids = [fixed_position_ids]
            token_ids = [fixed_input_ids]
            labels = [fixed_labels]
            position_ids = [fixed_position_ids]
        elif len(batch_sequence) == 1 and isinstance(batch_sequence[0].position_ids[0], List):
            original_position_ids = batch_sequence[0].position_ids
        else:
            original_position_ids = [seq.position_ids for seq in batch_sequence]
        if fixed_tokens is None:
            token_ids = [sum([seq.token_ids for seq in batch_sequence], [])]
            labels = [sum([seq.labels for seq in batch_sequence], [])]
            position_ids = [sum(original_position_ids, [])]
        # padding
        padded_token_ids = pad_batch_data(token_ids, pad_idx=tokenizer.pad_token_id, max_seq_len=max_seq_len)
        padded_labels = pad_batch_data(labels, pad_idx=-100, max_seq_len=max_seq_len)
        padded_position_ids = pad_batch_data(position_ids, pad_idx=0, max_seq_len=max_seq_len)
        return_list.append(
            [
                padded_token_ids,
                padded_labels,
                padded_position_ids,
            ]
        )

        if mtp_depth > 0:
            # each sequence end index
            batch_sequence_len = [len(sequence) for sequence in original_position_ids]
            nbatch_pack_offset = [0] * sum(batch_sequence_len)
            prefix_sum = 0
            for sequence_len in batch_sequence_len[:-1]:
                prefix_sum += sequence_len
                nbatch_pack_offset[prefix_sum - 1] = 1
            padded_nbatch_pack_offset = pad_batch_data([nbatch_pack_offset], pad_idx=0, max_seq_len=max_seq_len)
            return_list[-1].append(padded_nbatch_pack_offset)

        if use_mtp_attention_flexible:
            # mtp_attention_flexible path: all masks use mask_seq_len
            if model_args.use_attn_mask_startend_row_indices:
                return_list[-1].append(
                    gen_attn_mask_startend_row_indices(
                        original_position_ids, mask_seq_len, model_args.use_global_causal_attn
                    )
                )
            else:
                return_list[-1].append(
                    gen_self_attn_mask(original_position_ids, mask_seq_len, model_args.use_global_causal_attn)
                )
            if model_args.use_attn_mask_startend_row_indices:
                return_list[-1].append(
                    gen_mtp_startend_row_indices_all(
                        original_position_ids,
                        mask_seq_len,
                        mtp_depth,
                        model_args.use_global_causal_attn,
                    )
                )
            else:
                return_list[-1].append(
                    gen_mtp_attn_mask(
                        original_position_ids,
                        mask_seq_len,
                        mtp_depth,
                        model_args.use_global_causal_attn,
                    )
                )
            return_list[-1].append(
                gen_mtp_hidden_inputs_mask_all(
                    original_position_ids,
                    mask_seq_len,
                    mtp_depth,
                )
            )
        else:
            # original data flow: only attn mask
            if model_args.use_attn_mask_startend_row_indices:
                return_list[-1].append(
                    gen_attn_mask_startend_row_indices(
                        original_position_ids, mask_seq_len, model_args.use_global_causal_attn
                    )
                )
            else:
                return_list[-1].append(
                    gen_self_attn_mask(original_position_ids, mask_seq_len, model_args.use_global_causal_attn)
                )

    return_list = [np.concatenate(tensor_list) for tensor_list in zip(*return_list)]
    input_dict = dict(zip(input_keys, return_list))
    if fixed_tokens is not None and (
        os.environ.get("LOG_DATA_MD5", "0") == "1" or os.environ.get("LOG_LAYER_MD5", "0") == "1"
    ):
        import hashlib

        try:
            rank = paddle.distributed.get_rank()
        except Exception:
            rank = 0
        main_input = np.asarray([fixed_input_ids], dtype=np.int64)
        main_labels = np.asarray([fixed_labels], dtype=np.int64)
        print(
            f"[LOAD_FIXED_DATA_PATH] loaded from {fixed_tokens_path}",
            flush=True,
        )
        print(
            f"[DATA_PATH_MD5] rank={rank} input_ids shape={list(main_input.shape)} "
            f"md5={hashlib.md5(main_input.tobytes()).hexdigest()}",
            flush=True,
        )
        print(
            f"[DATA_PATH_MD5] rank={rank} labels shape={list(main_labels.shape)} "
            f"md5={hashlib.md5(main_labels.tobytes()).hexdigest()}",
            flush=True,
        )
    return input_dict


def mm_collate_fn(
    batch: List[List[Sequence]],
    template,
    processor,
    tokenizer,
    training_args,
    model_args,
    max_seq_len: int,
    padding_free: bool,
    model,
):
    """Convert batch of sequences into training tensors.

    Args:
        batch (List[List[Sequence]]): Batch of input sequences
        tokenizer: Tokenizer for text conversion
        model_args: Model configuration parameters
        max_seq_len (int): Maximum sequence length for padding
        padding_free (bool): Whether to flatten the data within a batch to avoid padding

    Returns:
        dict: Dictionary containing:
            - input_ids: Padded token IDs
            - labels: Shifted labels for prediction
            - loss_mask: Mask for computing loss
    """

    if isinstance(model, LoRAModel):
        model = model.model.base_model

    if model is not None and hasattr(model, "get_rope_index"):
        get_rope_func = model.get_rope_index  # transformers < 4.52.0 or lora
    elif model is not None and hasattr(model, "model") and hasattr(model.model, "get_rope_index"):
        get_rope_func = model.model.get_rope_index  # transformers >= 4.52.0
    else:
        get_rope_func = None
    if get_rope_func:
        func_params = inspect.signature(get_rope_func).parameters.keys()

    bs_idx_in_rope = 1

    if model is not None and hasattr(model, "get_token_type_ids"):
        get_token_type_func = model.get_token_type_ids  # transformers < 4.52.0
    elif model is not None and hasattr(model, "model") and hasattr(model.model, "get_token_type_ids"):
        get_token_type_func = model.model.get_token_type_ids  # transformers >= 4.52.0
    else:
        get_token_type_func = None

    input_keys = ["input_ids", "labels", "position_ids"]
    if get_token_type_func is not None:
        input_keys.append("token_type_ids")
        input_keys.append("images")
        input_keys.append("grid_thw")
    else:
        input_keys.append("pixel_values")
        input_keys.append("pixel_values_local")
        input_keys.append("num_local_patches")
        input_keys.append("image_grid_thw")
        input_keys.append("pixel_values_videos")
        input_keys.append("video_grid_thw")
        input_keys.append("input_features")
        input_keys.append("feature_attention_mask")
        input_keys.append("images")
        input_keys.append("image_masks")
        input_keys.append("image_input_idx")
        input_keys.append("image_pixel_values")
        input_keys.append("image_sizes")
        input_keys.append("image_attention_mask")
        input_keys.append("audio_input_features")
        input_keys.append("audio_embed_sizes")
        input_keys.append("audio_attention_mask")
        input_keys.append("input_mode")

    mtp_depth = training_args.num_nextn_predict_layers
    use_mtp_attention_flexible = getattr(model_args, "mtp_attention_flexible", False) and mtp_depth > 0

    if mtp_depth > 0:
        input_keys.append("nbatch_pack_offset")

    if use_mtp_attention_flexible:
        if model_args.use_attn_mask_startend_row_indices:
            input_keys.append("attn_mask_startend_row_indices")
        else:
            input_keys.append("attention_mask")
        if model_args.use_attn_mask_startend_row_indices:
            input_keys.append("mtp_startend_row_indices_all")
        else:
            input_keys.append("mtp_attn_mask")
        input_keys.append("mtp_hidden_inputs_mask_all")
    else:
        if model_args.use_attn_mask_startend_row_indices:
            input_keys.append("attn_mask_startend_row_indices")
        else:
            input_keys.append("attention_mask")

    return_list = []
    batch_molmo_images = []
    batch_molmo_image_masks = []
    batch_molmo_image_input_idx = []
    if padding_free:
        batch = [sum(batch, [])]
        max_seq_len = sum(len(item.token_ids) for sequence in batch for item in sequence)
    uses_input_mode = any("input_mode" in seq.mm_inputs for sequence in batch for seq in sequence)
    if not max_seq_len:
        max_seq_len = max(sum(len(item.token_ids) for item in sequence) for sequence in batch)
    max_seq_len = calc_padding_size(max_seq_len, training_args)
    if mtp_depth > 0:
        max_seq_len += mtp_depth

    # mask_seq_len: when mtp_attention_flexible is enabled, masks use (max_seq_len - mtp_depth)
    mask_seq_len = max_seq_len - mtp_depth if use_mtp_attention_flexible else max_seq_len

    for batch_sequence in batch:
        original_token_ids = []
        original_position_ids = []
        pixel_values = []
        pixel_values_local = []
        num_local_patches = []
        image_grid_thw = []
        pixel_values_videos = []
        video_grid_thw = []
        input_features = []
        feature_attention_mask = []
        molmo_images, molmo_image_masks, molmo_image_input_idx = _pack_molmo_multimodal_inputs(batch_sequence)
        batch_molmo_images.append(molmo_images)
        batch_molmo_image_masks.append(molmo_image_masks)
        batch_molmo_image_input_idx.append(molmo_image_input_idx)
        image_pixel_values = []
        image_sizes = []
        image_attention_mask = []
        audio_input_features = []
        audio_embed_sizes = []
        audio_attention_mask = []
        input_mode = []
        for seq in batch_sequence:
            original_token_ids.append(seq.token_ids)
            mm_inputs = seq.mm_inputs
            if "pixel_values" in mm_inputs:
                pixel_values.append(mm_inputs["pixel_values"])
            if "pixel_values_local" in mm_inputs:
                pixel_values_local.append(mm_inputs["pixel_values_local"])
            if "num_local_patches" in mm_inputs:
                num_local_patches.append(mm_inputs["num_local_patches"])
            if "image_grid_thw" in mm_inputs:
                image_grid_thw.extend(mm_inputs["image_grid_thw"])
            if "pixel_values_videos" in mm_inputs:
                pixel_values_videos.append(mm_inputs["pixel_values_videos"])
            if "video_grid_thw" in mm_inputs:
                video_grid_thw.extend(mm_inputs["video_grid_thw"])
            if "input_features" in mm_inputs:
                input_features.append(mm_inputs["input_features"])
            if "feature_attention_mask" in mm_inputs:
                feature_attention_mask.append(mm_inputs["feature_attention_mask"])
            if "image_pixel_values" in mm_inputs:
                image_pixel_values.append(mm_inputs["image_pixel_values"])
            if "image_sizes" in mm_inputs:
                image_sizes.append(mm_inputs["image_sizes"])
            if "image_attention_mask" in mm_inputs:
                image_attention_mask.append(mm_inputs["image_attention_mask"])
            if "audio_input_features" in mm_inputs:
                current_audio_features = mm_inputs["audio_input_features"]
                audio_input_features.append(current_audio_features)
                if "audio_attention_mask" in mm_inputs:
                    audio_attention_mask.append(mm_inputs["audio_attention_mask"])
                else:
                    audio_attention_mask.append(paddle.ones(current_audio_features.shape[:2], dtype=paddle.bool))
            if "audio_embed_sizes" in mm_inputs:
                audio_embed_sizes.append(mm_inputs["audio_embed_sizes"])
            if "audio_attention_mask" in mm_inputs and "audio_input_features" not in mm_inputs:
                audio_attention_mask.append(mm_inputs["audio_attention_mask"])
            if uses_input_mode:
                input_mode.append(mm_inputs.get("input_mode", paddle.zeros([1], dtype=paddle.int64)))
            if get_rope_func is not None:
                filtered_args = {k: paddle.to_tensor(mm_inputs[k]) for k in func_params if k in mm_inputs}
                total_input_ids = paddle.to_tensor([seq.token_ids])
                filtered_args["attention_mask"] = paddle.ones_like(total_input_ids)
                if "video_second_per_grid" in mm_inputs:
                    filtered_args["second_per_grids"] = mm_inputs["video_second_per_grid"]

                if "mm_token_type_ids" in func_params and "mm_token_type_ids" not in filtered_args:
                    rope_model = get_rope_func.__self__
                    mm_token_type_ids = paddle.zeros_like(total_input_ids)
                    if hasattr(rope_model, "image_token_id") and rope_model.image_token_id is not None:
                        mm_token_type_ids[total_input_ids == rope_model.image_token_id] = 1
                    if hasattr(rope_model, "video_token_id") and rope_model.video_token_id is not None:
                        mm_token_type_ids[total_input_ids == rope_model.video_token_id] = 2
                    filtered_args["mm_token_type_ids"] = mm_token_type_ids
                position_ids, _ = get_rope_func(input_ids=total_input_ids, **filtered_args)
                original_position_ids.append(position_ids)

        if original_position_ids:
            original_position_ids = paddle.concat(original_position_ids, axis=-1)
            padded_position_ids = paddle.nn.functional.pad(
                original_position_ids, pad=[0, max_seq_len - original_position_ids.shape[2]]
            )
        else:
            padded_position_ids = []

        token_ids = [np.concatenate(original_token_ids)]
        labels = [np.concatenate([seq.labels for seq in batch_sequence])]
        # padding
        padded_token_ids = pad_batch_data(token_ids, pad_idx=tokenizer.pad_token_id, max_seq_len=max_seq_len)
        padded_labels = pad_batch_data(labels, pad_idx=-100, max_seq_len=max_seq_len)
        return_list.append(
            [
                padded_token_ids,
                padded_labels,
            ]
        )
        if len(pixel_values) > 0:
            pixel_values = paddle.concat(pixel_values, axis=0)
        if len(pixel_values_local) > 0:
            pixel_values_local = paddle.concat(pixel_values_local, axis=0)
        if len(num_local_patches) > 0:
            num_local_patches = paddle.concat(num_local_patches, axis=0)
        if len(pixel_values_videos) > 0:
            pixel_values_videos = paddle.concat(pixel_values_videos, axis=0)
        if len(input_features) > 0:
            input_features = paddle.concat(input_features, axis=0)
        if len(feature_attention_mask) > 0:
            feature_attention_mask = paddle.concat(feature_attention_mask, axis=0)
        if len(image_pixel_values) > 0:
            image_pixel_values = _pad_and_concat_multimodal_tensors(image_pixel_values)
        if len(image_sizes) > 0:
            image_sizes = paddle.concat(image_sizes, axis=0)
        if len(image_attention_mask) > 0:
            image_attention_mask = _pad_and_concat_multimodal_tensors(image_attention_mask, pad_value=True)
        if len(audio_input_features) > 0:
            audio_input_features = _pad_and_concat_multimodal_tensors(audio_input_features)
        if len(audio_embed_sizes) > 0:
            audio_embed_sizes = paddle.concat(audio_embed_sizes, axis=0)
        if len(audio_attention_mask) > 0:
            audio_attention_mask = _pad_and_concat_multimodal_tensors(audio_attention_mask)
        if len(input_mode) > 0:
            input_mode = paddle.concat(input_mode, axis=0)
        if get_token_type_func is not None:  # ernie45vl
            bs_idx_in_rope = 0
            padded_position_ids = padded_position_ids.transpose([1, 2, 0])
            padded_token_type_ids, images, grid_thw = get_token_type_func(
                paddle.to_tensor(padded_token_ids), pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw
            )
            return_list[-1].extend(
                [
                    padded_position_ids,
                    padded_token_type_ids,
                    images,
                    grid_thw,
                ]
            )
        else:
            return_list[-1].extend(
                [
                    padded_position_ids,
                    pixel_values,
                    pixel_values_local,
                    num_local_patches,
                    image_grid_thw,
                    pixel_values_videos,
                    video_grid_thw,
                    input_features,
                    feature_attention_mask,
                    [],
                    [],
                    [],
                    image_pixel_values,
                    image_sizes,
                    image_attention_mask,
                    audio_input_features,
                    audio_embed_sizes,
                    audio_attention_mask,
                    input_mode,
                ]
            )

        if mtp_depth > 0:
            # each sequence end index
            batch_sequence_len = [len(sequence) for sequence in original_token_ids]
            nbatch_pack_offset = [0] * sum(batch_sequence_len)
            prefix_sum = 0
            for sequence_len in batch_sequence_len[:-1]:
                prefix_sum += sequence_len
                nbatch_pack_offset[prefix_sum - 1] = 1
            padded_nbatch_pack_offset = pad_batch_data([nbatch_pack_offset], pad_idx=0, max_seq_len=max_seq_len)
            return_list[-1].append(padded_nbatch_pack_offset)

        if use_mtp_attention_flexible:
            # mtp_attention_flexible path: all masks use mask_seq_len
            if model_args.use_attn_mask_startend_row_indices:
                return_list[-1].append(
                    gen_attn_mask_startend_row_indices(
                        original_token_ids, mask_seq_len, model_args.use_global_causal_attn
                    )
                )
            else:
                return_list[-1].append(
                    gen_self_attn_mask(original_token_ids, mask_seq_len, model_args.use_global_causal_attn)
                )
            if model_args.use_attn_mask_startend_row_indices:
                return_list[-1].append(
                    gen_mtp_startend_row_indices_all(
                        original_token_ids,
                        mask_seq_len,
                        mtp_depth,
                        model_args.use_global_causal_attn,
                    )
                )
            else:
                return_list[-1].append(
                    gen_mtp_attn_mask(
                        original_token_ids,
                        mask_seq_len,
                        mtp_depth,
                        model_args.use_global_causal_attn,
                    )
                )
            return_list[-1].append(
                gen_mtp_hidden_inputs_mask_all(
                    original_token_ids,
                    mask_seq_len,
                    mtp_depth,
                )
            )
        else:
            # original data flow: only attn mask
            if model_args.use_attn_mask_startend_row_indices:
                return_list[-1].append(
                    gen_attn_mask_startend_row_indices(
                        original_token_ids, mask_seq_len, model_args.use_global_causal_attn
                    )
                )
            else:
                return_list[-1].append(
                    gen_self_attn_mask(original_token_ids, mask_seq_len, model_args.use_global_causal_attn)
                )

    transposed_list = list(zip(*return_list))
    input_dict = {}
    for key, tensors in zip(input_keys, transposed_list):
        filtered_tensors = [paddle.to_tensor(x) for x in tensors if x is not None and len(x) > 0]
        if filtered_tensors:
            if key == "position_ids":
                value = paddle.concat(filtered_tensors, axis=bs_idx_in_rope)
            elif key == "image_attention_mask":
                value = _pad_and_concat_multimodal_tensors(filtered_tensors, pad_value=True)
            elif key in {"image_pixel_values", "audio_input_features", "audio_attention_mask"}:
                value = _pad_and_concat_multimodal_tensors(filtered_tensors)
            else:
                value = paddle.concat(filtered_tensors, axis=0)
        else:
            value = paddle.to_tensor([])
        if len(value) > 0:
            input_dict[key] = value
    # Molmo detects padded/absent crops by checking whether every pixel is -1.
    molmo_images = _pad_and_stack_optional_multimodal_tensors(batch_molmo_images, padding_value=-1)
    if molmo_images is not None:
        input_dict["images"] = molmo_images
        input_dict["image_masks"] = _pad_and_stack_optional_multimodal_tensors(batch_molmo_image_masks)
        input_dict["image_input_idx"] = _pad_and_stack_optional_multimodal_tensors(
            batch_molmo_image_input_idx,
            padding_value=-1,
        )
    return input_dict


def mm_collate_fn_ds_ocr2(
    batch: List[List[Sequence]],
    template,
    processor,
    tokenizer,
    training_args,
    model_args,
    max_seq_len: int,
    padding_free: bool,
    model,
):
    """Convert batch of sequences into training tensors.

    Args:
        batch (List[List[Sequence]]): Batch of input sequences
        tokenizer: Tokenizer for text conversion
        model_args: Model configuration parameters
        max_seq_len (int): Maximum sequence length for padding
        padding_free (bool): Whether to flatten the data within a batch to avoid padding

    Returns:
        dict: Dictionary containing:
            - input_ids: Padded token IDs
            - labels: Shifted labels for prediction
            - loss_mask: Mask for computing loss
    """

    if isinstance(model, LoRAModel):
        model = model.model.base_model

    input_keys = ["input_ids", "labels", "position_ids", "images_seq_mask"]

    if training_args.num_nextn_predict_layers > 0:
        input_keys.append("nbatch_pack_offset")
    if model_args.use_attn_mask_startend_row_indices:
        input_keys.append("attn_mask_startend_row_indices")
    else:
        input_keys.append("attention_mask")

    return_list = []
    return_images_list = []
    return_images_spatial_crop_list = []
    if padding_free:
        batch = [sum(batch, [])]
        max_seq_len = sum(len(item.token_ids) for sequence in batch for item in sequence)
    if not max_seq_len:
        max_seq_len = max(sum(len(item.token_ids) for item in sequence) for sequence in batch)
    max_seq_len = calc_padding_size(max_seq_len, training_args)
    if training_args.num_nextn_predict_layers > 0:
        max_seq_len += training_args.num_nextn_predict_layers

    for batch_sequence in batch:
        original_token_ids = []
        original_position_ids = []
        images_list = []
        images_spatial_crop_list = []
        images_seq_mask_list = []
        for seq in batch_sequence:
            original_token_ids.append(seq.token_ids)
            original_position_ids.append(seq.position_ids)
            mm_inputs = seq.mm_inputs

            cur_image = mm_inputs.get("images")
            cur_images_crop = mm_inputs.get("images_crop")
            if cur_image is not None and cur_images_crop is not None:
                crop_offset = 0
                for image_idx, crop_shape in enumerate(mm_inputs.get("images_spatial_crop", [])):
                    width_crop_num, height_crop_num = (int(value) for value in crop_shape)
                    num_crops = max(1, width_crop_num * height_crop_num)
                    images_list.append(
                        (
                            cur_images_crop[crop_offset : crop_offset + num_crops],
                            cur_image[image_idx : image_idx + 1],
                        )
                    )
                    images_spatial_crop_list.append(crop_shape)
                    crop_offset += num_crops
            images_seq_mask = (
                paddle.to_tensor(seq.token_ids)
                == tokenizer.encode(template.mm_plugin.image_token, add_special_tokens=False)[0]
            )
            images_seq_mask_list.append(images_seq_mask)

        if original_position_ids:
            position_ids = [np.concatenate(original_position_ids)]
            padded_position_ids = pad_batch_data(position_ids, pad_idx=0, max_seq_len=max_seq_len)
        else:
            padded_position_ids = []

        token_ids = [np.concatenate(original_token_ids)]
        labels = [np.concatenate([seq.labels for seq in batch_sequence])]
        # padding
        padded_token_ids = pad_batch_data(token_ids, pad_idx=tokenizer.pad_token_id, max_seq_len=max_seq_len)
        padded_labels = pad_batch_data(labels, pad_idx=-100, max_seq_len=max_seq_len)
        return_list.append(
            [
                padded_token_ids,
                padded_labels,
            ]
        )

        images_seq_mask_list = [np.concatenate(images_seq_mask_list)]
        padded_images_seq_mask = pad_batch_data(images_seq_mask_list, pad_idx=False, max_seq_len=max_seq_len)
        return_list[-1].extend(
            [
                padded_position_ids,
                padded_images_seq_mask,
            ]
        )
        return_images_list.append(images_list)
        return_images_spatial_crop_list.append(images_spatial_crop_list)

        if training_args.num_nextn_predict_layers > 0:
            # each sequence end index
            batch_sequence_len = [len(sequence) for sequence in original_token_ids]
            nbatch_pack_offset = [0] * sum(batch_sequence_len)
            prefix_sum = 0
            for sequence_len in batch_sequence_len[:-1]:
                prefix_sum += sequence_len
                nbatch_pack_offset[prefix_sum - 1] = 1
            padded_nbatch_pack_offset = pad_batch_data([nbatch_pack_offset], pad_idx=0, max_seq_len=max_seq_len)
            return_list[-1].append(padded_nbatch_pack_offset)

        if model_args.use_attn_mask_startend_row_indices:
            return_list[-1].append(
                gen_attn_mask_startend_row_indices(original_token_ids, max_seq_len, model_args.use_global_causal_attn)
            )
        else:
            return_list[-1].append(
                gen_self_attn_mask(original_token_ids, max_seq_len, model_args.use_global_causal_attn)
            )

    transposed_list = list(zip(*return_list))
    input_dict = {}
    for key, tensors in zip(input_keys, transposed_list):
        filtered_tensors = [paddle.to_tensor(x) for x in tensors if x is not None and len(x) > 0]
        if filtered_tensors:
            value = paddle.concat(filtered_tensors, axis=0)
        else:
            value = paddle.to_tensor([])
        if len(value) > 0:
            input_dict[key] = value
    if any(return_images_list):
        input_dict["images"] = return_images_list
        input_dict["images_spatial_crop"] = return_images_spatial_crop_list
    return input_dict


def pad_batch_data(
    insts,
    pad_idx=0,
    return_pos=False,
    max_seq_len=None,
    return_input_mask=False,
    return_max_len=False,
    return_num_token=False,
    return_seq_lens=False,
):
    """
    Pad the instances to the max sequence length in batch, and generate the
    corresponding position data and attention bias.
    """
    return_list = []
    max_len = max_seq_len if max_seq_len is not None else max(len(inst) for inst in insts)
    # Any token included in dict can be used to pad, since the paddings' loss
    # will be masked out by weights and make no effect on parameter gradients.

    num = len(insts)
    inst_data = np.full((num, max_len), pad_idx, dtype="int64")
    for i, inst in enumerate(insts):
        inst_data[i, : len(inst)] = inst
    return_list.append(inst_data)

    # position data
    if return_pos:
        inst_pos = np.array([list(range(0, len(inst))) + [pad_idx] * (max_len - len(inst)) for inst in insts])

        return_list += [inst_pos.astype("int64").reshape([-1, max_len])]

    if return_input_mask:
        # This is used to avoid attention on paddings.
        input_mask_data = np.array([[1] * len(inst) + [0] * (max_len - len(inst)) for inst in insts])
        input_mask_data = np.expand_dims(input_mask_data, axis=-1)
        return_list += [input_mask_data.astype("float32")]

    if return_max_len:
        return_list += [max_len]

    if return_num_token:
        num_token = 0
        for inst in insts:
            num_token += len(inst)
        return_list += [num_token]

    if return_seq_lens:
        seq_lens = np.array([len(inst) for inst in insts])
        return_list += [seq_lens.astype("int64").reshape([-1, 1])]

    return return_list if len(return_list) > 1 else return_list[0]


def gen_self_attn_mask(batch_token_ids: List[List[int]], max_seq_len: int, use_global_causal_attn: bool):
    """Generate self-attention mask for multi-sequence batches.

    Args:
        batch_token_ids (List[List[int]]): List of token ID sequences.
        max_seq_len (int): Maximum sequence length.

    Returns:
        ndarray: 4D attention mask array.
    """
    input_mask_data = np.zeros((1, 1, max_seq_len, max_seq_len), dtype="float32")
    offset = 0
    if use_global_causal_attn:
        total_len = 0
        for index, token_ids in enumerate(batch_token_ids):
            total_len += len(token_ids)
        b = np.tril(np.ones([total_len, total_len]), 0)
        input_mask_data[0, 0, offset : offset + total_len, offset : offset + total_len] = b
    else:
        for index, token_ids in enumerate(batch_token_ids):
            cur_len = len(token_ids)
            b = np.tril(np.ones([cur_len, cur_len]), 0)
            input_mask_data[0, 0, offset : offset + cur_len, offset : offset + cur_len] = b
            offset += cur_len
    return input_mask_data


def gen_attn_mask_startend_row_indices(
    batch_token_ids: List[List[int]], max_seq_len: int, use_global_causal_attn: bool
):
    """Generate row indices for flash attention masks.

    Args:
        batch_token_ids (List[List[int]]): List of token ID sequences.
        max_seq_len (int): Maximum sequence length.

    Returns:
        ndarray: Row indices array with dtype int32.
    """
    offset = 0
    attn_mask_startend_row_indices = []
    if use_global_causal_attn:
        total_len = 0
        for token_ids in batch_token_ids:
            total_len += len(token_ids)
        attn_mask_startend_row_indices.extend([offset + total_len] * total_len)
        offset += total_len
        if offset < max_seq_len:
            attn_mask_startend_row_indices.extend(list(range(offset, max_seq_len)))
    else:
        for token_ids in batch_token_ids:
            cur_len = len(token_ids)
            attn_mask_startend_row_indices.extend([offset + cur_len] * cur_len)
            offset += cur_len
        if offset < max_seq_len:
            attn_mask_startend_row_indices.extend(list(range(offset, max_seq_len)))
    # NOTE(hehuang): The dtype of attn_mask_startend_row_indices must be np.int32
    return np.array(attn_mask_startend_row_indices, dtype=np.int32)[None, None, ..., None]  # add dimension modify


def gen_mtp_attn_mask(
    batch_token_ids: List[List[int]],
    max_seq_len: int,
    mtp_depth: int,
    use_global_causal_attn: bool,
) -> np.ndarray:
    """Generate MTP per-layer attention mask (2D matrix form).

    Args:
        batch_token_ids: List of token ID sequences (document grouping provides boundaries).
        max_seq_len: Padded sequence length, already extended by mtp_depth.
        mtp_depth: Number of MTP prediction layers D.
        use_global_causal_attn: If True, use global causal mask (single block);
            otherwise use block-causal mask with per-layer shifted boundaries.

    Returns:
        np.ndarray, shape [1, mtp_depth, max_seq_len, max_seq_len], dtype=float32.
        After collate (np.concatenate along dim0), final shape is [B, num_mtp, S, S].
    """
    total_len = sum(len(ids) for ids in batch_token_ids)
    if use_global_causal_attn:
        single = np.zeros((max_seq_len, max_seq_len), dtype=np.float32)
        single[:total_len, :total_len] = np.tril(np.ones([total_len, total_len]))
        result = np.stack([single] * mtp_depth, axis=0)
    else:
        internal_boundaries = []
        offset = 0
        for ids in batch_token_ids[:-1]:
            offset += len(ids)
            internal_boundaries.append(offset)
        result = []
        for mtp_idx in range(mtp_depth):
            mask = np.zeros((max_seq_len, max_seq_len), dtype=np.float32)
            shift = mtp_idx + 1
            all_boundaries = [b - shift for b in internal_boundaries if b - shift > 0] + [total_len]
            prev = 0
            for boundary in all_boundaries:
                if boundary > prev:
                    mask[prev:boundary, prev:boundary] = np.tril(np.ones([boundary - prev, boundary - prev]))
                prev = boundary
            result.append(mask)
        result = np.stack(result, axis=0)
    return result[None, :, :, :]


def gen_mtp_startend_row_indices_all(
    batch_token_ids: List[List[int]],
    max_seq_len: int,
    mtp_depth: int,
    use_global_causal_attn: bool,
) -> np.ndarray:
    """Generate MTP per-layer attention mask (compressed startend_row_indices form).

    Args:
        batch_token_ids: List of token ID sequences.
        max_seq_len: Padded sequence length, already extended by mtp_depth.
        mtp_depth: Number of MTP prediction layers D.
        use_global_causal_attn: If True, single global block; otherwise per-layer shifted blocks.

    Returns:
        np.ndarray, shape [1, mtp_depth, max_seq_len, 1], dtype=int32.
        After collate (np.concatenate along dim0), final shape is [B, num_mtp, S, 1].
    """
    total_len = sum(len(ids) for ids in batch_token_ids)
    pad_indices = list(range(total_len, max_seq_len))
    if use_global_causal_attn:
        row = [total_len] * total_len + pad_indices
        result = np.array([row] * mtp_depth, dtype=np.int32)
    else:
        internal_boundaries = []
        offset = 0
        for ids in batch_token_ids[:-1]:
            offset += len(ids)
            internal_boundaries.append(offset)
        result = []
        for mtp_idx in range(mtp_depth):
            shift = mtp_idx + 1
            all_boundaries = [b - shift for b in internal_boundaries if b - shift > 0] + [total_len]
            indices = []
            prev = 0
            for boundary in all_boundaries:
                indices.extend([boundary] * (boundary - prev))
                prev = boundary
            result.append(indices + pad_indices)
        result = np.array(result, dtype=np.int32)
    return result[None, :, :, None]


def gen_mtp_hidden_inputs_mask_all(
    batch_position_ids: List[List[int]],
    max_seq_len: int,
    mtp_depth: int,
) -> np.ndarray:
    """Generate MTP per-layer hidden inputs mask.

    Args:
        batch_position_ids: List of position ID sequences,
            e.g. [[0,1,2,...,N], [0,1,2,...,M]].
        max_seq_len: Padded sequence length, already extended by mtp_depth.
        mtp_depth: Number of MTP prediction layers.

    Returns:
        np.ndarray, shape [1, mtp_depth, max_seq_len], dtype=int32.
        After collate (np.concatenate along dim0), final shape is [B, num_mtp, S].
    """
    all_position_ids = np.concatenate([np.array(ids, dtype=np.int32) for ids in batch_position_ids])
    if len(all_position_ids) < max_seq_len:
        all_position_ids = np.pad(all_position_ids, (0, max_seq_len - len(all_position_ids)), constant_values=0)
    detect = np.append(all_position_ids, 0)
    boundaries = np.where(detect[:-1] > detect[1:])[0]
    mask = np.ones(max_seq_len, dtype=np.int32)
    mask[boundaries] = 0
    result = []
    for k in range(mtp_depth):
        if k == 0:
            result.append(mask.copy())
        else:
            new_mask = np.ones(max_seq_len, dtype=np.int32)
            new_mask[:-1] = mask[1:]
            mask = new_mask
            result.append(mask.copy())
    return np.stack(result, axis=0)[None, :, :]
