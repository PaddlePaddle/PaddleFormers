# Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.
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

import logging
import sys
from contextlib import suppress
from typing import TYPE_CHECKING

from ..utils.lazy_import import _LazyModule

# from .auto.modeling import AutoModelForCausalLM
import_structure = {
    "kto_criterion": [
        "sequence_parallel_sparse_mask_labels",
        "fused_head_and_loss_fn",
        "parallel_matmul",
        "KTOCriterion",
    ],
    "model_outputs": ["CausalLMOutputWithPast"],
    "sequence_parallel_utils": [
        "AllGatherVarlenOp",
        "sequence_parallel_sparse_mask_labels",
    ],
    "model_utils": ["PretrainedModel", "register_base_model"],
    "tokenizer_utils": [
        "PretrainedTokenizer",
        "PreTrainedTokenizer",
        "PreTrainedTokenizerBase",
        "PreTrainedTokenizerFast",
        "BPETokenizer",
        "tokenize_chinese_chars",
        "is_chinese_char",
        "normalize_chars",
        "tokenize_special_chars",
        "convert_to_unicode",
        "AddedToken",
    ],
    "attention_utils": ["create_bigbird_rand_mask_idx_list"],
    "tensor_parallel_utils": [],
    "configuration_utils": ["PretrainedConfig"],
    "processing_utils": ["ProcessorMixin"],
    "feature_extraction_utils": ["BatchFeature", "FeatureExtractionMixin"],
    "image_processing_utils": ["PaddleImageProcessingMixin", "ImageProcessingMixin", "BaseImageProcessor"],
    "image_processing_utils_fast": ["BaseImageProcessorFast"],
    "video_processing_utils": ["BaseVideoProcessor"],
    "audio_processing_utils": ["SequenceFeatureExtractor"],
    "moe_gate": ["PretrainedMoEGate", "MoEGateMixin"],
    "token_dispatcher": ["_DispatchManager"],
    "moe_layer": [
        "combining",
        "_AllToAll",
        "MoELayer",
        "dispatching",
        "MoEFlexTokenLayer",
    ],
    "auto.configuration": ["AutoConfig"],
    "auto.image_processing": ["AutoImageProcessor", "IMAGE_PROCESSOR_MAPPING"],
    "auto.modeling": [
        "AutoTokenizer",
        "AutoBackbone",
        "AutoModel",
        "AutoModelForPretraining",
        "AutoModelForSequenceClassification",
        "AutoModelForTokenClassification",
        "AutoModelForQuestionAnswering",
        "AutoModelForMultipleChoice",
        "AutoModelForMaskedLM",
        "AutoModelForCausalLMPipe",
        "AutoEncoder",
        "AutoDecoder",
        "AutoGenerator",
        "AutoDiscriminator",
        "AutoModelForConditionalGeneration",
        "AutoModelForConditionalGenerationPipe",
    ],
    "tokenizer_utils_base": [
        "PaddingStrategy",
        "PreTokenizedInput",
        "TextInput",
        "TensorType",
        "TruncationStrategy",
    ],
    "auto.processing": ["AutoProcessor"],
    "paligemma2.image_processor": ["PaliGemmaImageProcessor"],
    "paligemma2.processor": ["PaliGemmaProcessor"],
    "fast_vlm.configuration": ["FastVlmConfig", "FastVlmVisionConfig"],
    "llava.processor": ["LlavaProcessor"],
    "fast_vlm.modeling": [
        "FastVlmPreTrainedModel",
        "FastVlmModel",
        "FastVlmForConditionalGeneration",
    ],
    "lfm2.configuration": ["Lfm2Config"],
    "lfm2_vl.configuration": ["Lfm2VlConfig", "Siglip2VisionConfig"],
    "lfm2_vl.image_processor": ["Lfm2VlImageProcessor"],
    "lfm2_vl.processor": ["Lfm2VlProcessor"],
    "lfm2.modeling": ["Lfm2ForCausalLM", "Lfm2Model", "Lfm2PreTrainedModel", "Lfm2HybridConvCache"],
    "lfm2_vl.modeling": [
        "Lfm2VlForConditionalGeneration",
        "Lfm2VlModel",
        "Lfm2VlPreTrainedModel",
        "Siglip2VisionModel",
    ],
    "auto.tokenizer": ["AutoTokenizer", "TOKENIZER_MAPPING"],
    "auto.video_processing": ["AutoVideoProcessor", "VIDEO_PROCESSOR_MAPPING"],
    "auto.feature_extraction": ["AutoFeatureExtractor"],
    "deepseek_ocr2.processor": ["DeepseekOcr2ImageProcessor", "DeepseekOcr2Processor"],
    "deepseek_ocr2.configuration": [
        "DeepseekOcr2Config",
        "DeepseekOcr2TextConfig",
        "DeepseekOcr2VisionConfig",
        "DeepseekOcr2SamVisionConfig",
        "DeepseekOcr2VisionEncoderConfig",
    ],
    "deepseek_ocr2.modeling": [
        "DeepseekOcr2Model",
        "DeepseekOcr2ForCausalLM",
        "DeepseekOcr2ForConditionalGeneration",
    ],
    "diff_transformer.configuration": ["DiffTransformerConfig"],
    "diff_transformer.modeling": [
        "DiffTransformerModel",
        "DiffTransformerForCausalLM",
        "DiffTransformerPreTrainedModel",
    ],
    "diff_transformer.tokenizer": ["DiffTransformerTokenizer"],
    "diff_transformer": [],
    "aya_vision.configuration": ["AyaVisionConfig"],
    "aya_vision.modeling": ["AyaVisionPreTrainedModel", "AyaVisionModel", "AyaVisionForConditionalGeneration"],
    "aya_vision.processor": ["AyaVisionProcessor"],
    "cohere2.configuration": ["Cohere2Config"],
    "cohere2.modeling": ["Cohere2PreTrainedModel", "Cohere2Model", "Cohere2ForCausalLM"],
    "siglip_vision_model.configuration": ["SiglipVisionConfig"],
    "siglip_vision_model.modeling": ["SiglipVisionPretrainedModel", "SiglipVisionModel"],
    "deepseek_v3.configuration": ["DeepseekV3Config"],
    "deepseek_v32.configuration": ["DeepseekV32Config"],
    "deepseek_v32.modeling": [
        "DeepseekV32ForCausalLM",
        "DeepseekV32ForCausalLMPipe",
    ],
    "deepseek_v3.modeling": [
        "masked_fill",
        "DeepseekV3Attention",
        "MoEGate",
        "FakeGate",
        "DeepseekV3ForCausalLM",
        "_make_causal_mask",
        "is_casual_mask",
        "DeepseekV3MoE",
        "DeepseekV3MoEFlexToken",
        "scaled_dot_product_attention",
        "rotate_half",
        "DeepseekV3MTPLayer",
        "DeepseekV3RMSNorm",
        "DeepseekV3YarnRotaryEmbedding",
        "parallel_matmul",
        "DeepseekV3PretrainedModel",
        "AddAuxiliaryLoss",
        "apply_rotary_pos_emb",
        "assign_kv_heads",
        "DeepseekV3ForSequenceClassification",
        "_expand_2d_mask",
        "DeepseekV3Model",
        "repeat_kv",
        "DeepseekV3MLP",
        "yarn_get_mscale",
        "DeepseekV3DecoderLayer",
        "get_triangle_upper_mask",
        "DeepseekV3ForCausalLMPipe",
    ],
    "deepseek_v3.modeling_auto": [
        "DeepseekV3LMHeadAuto",
        "DeepseekV3ForCausalLMAuto",
        "DeepseekV3ModelAuto",
        "DeepseekV3PretrainedModelAuto",
    ],
    "deepseek_v3.mfu_utils": ["DeepSeekProjection"],
    "deepseek_v3.tokenizer_fast": ["DeepseekTokenizerFast"],
    "ernie4_5.configuration": ["Ernie4_5Config"],
    "ernie4_5.modeling": [
        "Ernie4_5Model",
        "Ernie4_5ForCausalLM",
        "Ernie4_5ForCausalLMPipe",
    ],
    "ernie4_5.tokenizer": ["Ernie4_5Tokenizer"],
    "ernie4_5_moe.configuration": ["Ernie4_5_MoeConfig"],
    "ernie4_5_moe.modeling": ["Ernie4_5_MoeModel", "Ernie4_5_MoeForCausalLM", "Ernie4_5_MoeForCausalLMPipe"],
    "ernie4_5_moe_vl.configuration": ["Ernie4_5_VLConfig"],
    "ernie4_5_moe_vl.modeling": [
        "Ernie4_5_VLMoeForConditionalGenerationModel",
        "Ernie4_5_VLMoeForConditionalGeneration",
        "Ernie4_5_VLMoeForConditionalGenerationPipe",
    ],
    "ernie4_5_moe_vl.tokenizer": ["Ernie4_5_VLTokenizer"],
    "ernie4_5_moe_vl.image_processor": ["Ernie4_5_VLImageProcessor"],
    "ernie4_5_moe_vl.processor": ["Ernie4_5_VLProcessor"],
    "paddleocr_vl.configuration": ["PaddleOCRVLConfig"],
    "paddleocr_vl.modeling": ["PaddleOCRVLForConditionalGeneration"],
    "paddleocr_vl.image_processor": ["PaddleOCRVLImageProcessor"],
    "paddleocr_vl.processor": ["PaddleOCRVLProcessor"],
    "internvl.configuration": ["InternVisionConfig", "InternVLChatConfig"],
    "internvl.modeling": ["InternVisionModel", "InternVLChatModel", "InternVLChatForConditionalGeneration"],
    "internvl.image_processor": ["InternVLImageProcessor"],
    "internvl.processor": ["InternVLProcessor"],
    "moondream2.configuration": [
        "Moondream2Config",
        "Moondream2RegionConfig",
        "Moondream2TextConfig",
        "Moondream2VisionConfig",
    ],
    "moondream2.modeling": [
        "Moondream2CausalLMOutputWithPast",
        "Moondream2ForConditionalGeneration",
        "Moondream2Model",
        "Moondream2ModelOutputWithPast",
        "Moondream2PreTrainedModel",
        "Moondream2VisionModel",
    ],
    "moondream2.image_processor": ["Moondream2ImageProcessor"],
    "moondream2.processor": ["Moondream2Processor"],
    "gpt_oss.configuration": ["GptOssConfig"],
    "gpt_oss.modeling": ["GptOssModel", "GptOssForCausalLM", "GptOssForCausalLMPipe"],
    "telechat.configuration": ["TelechatConfig"],
    "telechat.modeling": [
        "TelechatModel",
        "TelechatPretrainedModel",
        "TelechatForCausalLM",
        "TelechatForCausalLMPipe",
    ],
    "mistral.configuration": ["MistralConfig"],
    "mistral.modeling": [
        "MistralDecoderLayer",
        "MistralForCausalLM",
        "MistralForCausalLMPipe",
        "MistralModel",
        "MistralPretrainedModel",
    ],
    "smollm3.configuration": ["SmolLM3Config"],
    "smollm3.modeling": [
        "SmolLM3Attention",
        "SmolLM3DecoderLayer",
        "SmolLM3PretrainedModel",
        "SmolLM3Model",
        "SmolLM3ForCausalLM",
        "SmolLM3ForCausalLMPipe",
    ],
    "minicpm3.configuration": ["MiniCPM3Config"],
    "minicpm3.modeling": [
        "MiniCPMDecoderLayer",
        "MiniCPM3ForCausalLM",
        "MiniCPM3ForSequenceClassification",
        "MiniCPM3Model",
        "MiniCPM3PreTrainedModel",
    ],
    "granitemoehybrid.configuration": ["GraniteMoeHybridConfig"],
    "granitemoehybrid.modeling": [
        "GraniteMoeHybridDecoderLayer",
        "GraniteMoeHybridModel",
        "GraniteMoeHybridPretrainedModel",
        "GraniteMoeHybridForCausalLM",
        "GraniteMoeHybridForCausalLMPipe",
    ],
    "granite.configuration": ["GraniteConfig"],
    "granite.modeling": [
        "GraniteDecoderLayer",
        "GraniteModel",
        "GranitePretrainedModel",
        "GraniteForCausalLM",
        "GraniteForCausalLMPipe",
    ],
    "cohere.configuration": ["CohereConfig"],
    "cohere.modeling": [
        "CohereAttention",
        "CohereDecoderLayer",
        "CohereForCausalLM",
        "CohereForCausalLMPipe",
        "CohereLayerNorm",
        "CohereModel",
        "CoherePretrainedModel",
        "CohereRotaryEmbedding",
    ],
    "seed_oss.configuration": ["SeedOssConfig"],
    "seed_oss.modeling": [
        "SeedOssModel",
        "SeedOssPretrainedModel",
        "SeedOssForCausalLM",
        "SeedOssForCausalLMPipe",
        "SeedOssForSequenceClassification",
        "SeedOssForTokenClassification",
        "SeedOssForQuestionAnswering",
    ],
    "seed_oss": [],
    "kimi_k25.vision_processor": ["KimiK25VisionProcessor"],
    "kimi_k25.processor": ["KimiK25Processor"],
    "kimi_k25.tokenizer": ["TikTokenTokenizer"],
    "gemma3_text.configuration": ["Gemma3Config", "Gemma3TextConfig"],
    "gemma3_text.modeling": ["Gemma3TextModel", "Gemma3ForCausalLM", "Gemma3ForCausalLMPipe"],
    "gemma3.configuration": ["Gemma3Config"],
    "gemma3.image_processor": ["Gemma3ImageProcessor", "Gemma3ImageProcessorKwargs"],
    "gemma3.image_processor_fast": ["Gemma3ImageProcessorFast"],
    "gemma3.processor": ["Gemma3Processor", "Gemma3ProcessorKwargs"],
    "gemma3.modeling": [
        "Gemma3ModelOutputWithPast",
        "Gemma3CausalLMOutputWithPast",
        "Gemma3MultiModalProjector",
        "Gemma3PreTrainedModel",
        "Gemma3Model",
        "Gemma3ForConditionalGeneration",
    ],
    "ovis2.configuration": ["Ovis2Config", "Ovis2VisionConfig"],
    "ovis2.image_processor": ["Ovis2ImageProcessor"],
    "ovis2.processor": ["Ovis2Processor", "Ovis2ProcessorKwargs"],
    "ovis2.modeling": [
        "BaseModelOutputWithVisualIndicatorFeatures",
        "Ovis2ModelOutputWithPast",
        "Ovis2CausalLMOutputWithPast",
        "Ovis2PreTrainedModel",
        "Ovis2VisionModel",
        "Ovis2Model",
        "Ovis2ForConditionalGeneration",
    ],
    "shieldgemma2.configuration": ["ShieldGemma2Config", "ShieldGemma2VisionConfig"],
    "shieldgemma2.modeling": [
        "ShieldGemma2ForImageClassification",
        "ShieldGemma2ImageClassifierOutputWithNoAttention",
    ],
    "shieldgemma2.processor": [
        "DEFAULT_SHIELDGEMMA2_POLICIES",
        "ShieldGemma2Processor",
        "ShieldGemma2ProcessorKwargs",
    ],
    "kimi_k2.configuration": ["KimiK2Config"],
    "kimi_k2.modeling": ["KimiK2ForCausalLM", "KimiK2ForCausalLMPipe"],
    "kimi_k2.tokenizer": ["KimiK2TikTokenTokenizer"],
    "kimi_k3.configuration": [
        "KimiK3Config",
        "KimiK3TextConfig",
        "KimiK3VisionConfig",
    ],
    "kimi_k3.modeling": [
        "KimiK3Model",
        "KimiK3ForCausalLM",
        "KimiK3ForCausalLMPipe",
        "KimiK3ForConditionalGeneration",
        "KimiK3ModelProvider",
    ],
    "kimi_k3.tokenizer": ["KimiK3TikTokenTokenizer"],
    "kimi_k3.vision_processor": ["KimiK3VisionProcessor"],
    "kimi_k3.processor": ["KimiK3Processor"],
    "llama.configuration": [
        "LlamaConfig",
    ],
    "llama.modeling": ["LlamaForCausalLM", "LlamaModel", "LlamaForCausalLMPipe", "LlamaRotaryEmbedding"],
    "llama.tokenizer": ["LlamaTokenizer", "Llama3Tokenizer"],
    "llama.tokenizer_fast": ["LlamaTokenizerFast"],
    "llavaonevision1_5.configuration": ["Llavaonevision1_5Config", "LLaVAOneVision1_5TextConfig", "RiceConfig"],
    "llavaonevision1_5.modeling": [
        "LLaVAOneVision1_5ForConditionalGeneration",
        "LLaVAOneVision1_5_ForConditionalGeneration",
        "LLaVAOneVision1_5Model",
        "LLaVAOneVision1_5PretrainedModel",
        "LLaVAOneVision1_5TextModel",
        "RiceTransformerPretrainedModel",
    ],
    "llama4.configuration": ["Llama4Config", "Llama4TextConfig", "Llama4VisionConfig"],
    "llama4.image_processor": ["Llama4ImageProcessor", "Llama4ImageProcessorKwargs"],
    "llama4.image_processor_fast": ["Llama4ImageProcessorFast"],
    "llama4.modeling": [
        "Llama4ForCausalLM",
        "Llama4TextDecoderLayer",
        "Llama4TextModel",
        "Llama4TextPretrainedModel",
    ],
    "llama4.multimodal": ["Llama4ForConditionalGeneration", "Llama4VisionEncoderLayer", "Llama4VisionModel"],
    "llama4.processor": ["Llama4Processor", "Llama4ProcessorKwargs"],
    "mimo.configuration": ["MiMoConfig"],
    "mimo.modeling": [
        "MiMoModel",
        "MiMoPretrainedModel",
        "MiMoMTPLayer",
        "MiMoForCausalLM",
        "MiMoForCausalLMPipe",
    ],
    "optimization": [
        "LinearDecayWithWarmup",
        "ConstScheduleWithWarmup",
        "CosineDecayWithWarmup",
        "PolyDecayWithWarmup",
        "CosineAnnealingWithWarmupDecay",
        "LinearAnnealingWithWarmupDecay",
    ],
    "hunyuan.configuration": ["HunYuanDenseV1Config"],
    "hunyuan.modeling": [
        "HunYuanDenseV1Model",
        "HunYuanDenseV1PretrainedModel",
        "HunYuanDenseV1ForCausalLM",
        "HunYuanDenseV1ForCausalLMPipe",
        "HunYuanDenseV1ForCausalLMDeprecated",
        "HunYuanDenseV1ForCausalLMPipeDeprecated",
    ],
    "qwen2.configuration": ["Qwen2Config"],
    "qwen2.modeling": [
        "Qwen2Model",
        "Qwen2PretrainedModel",
        "Qwen2ForCausalLM",
        "Qwen2ForCausalLMPipe",
        "Qwen2PretrainingCriterion",
        "Qwen2ForSequenceClassification",
        "Qwen2ForTokenClassification",
        "Qwen2SentenceEmbedding",
        "Qwen2ForCausalLMDeprecated",
        "Qwen2ForCausalLMPipeDeprecated",
    ],
    "qwen2.tokenizer": ["Qwen2Tokenizer"],
    "qwen2.tokenizer_fast": ["Qwen2TokenizerFast"],
    "qwen2_5_vl.configuration": ["Qwen2_5_VLConfig", "Qwen2_5_VLTextConfig"],
    "qwen2_5_vl.modeling": [
        "Qwen2_5_VLForConditionalGeneration",
        "Qwen2_5_VLModel",
        "Qwen2_5_VLPretrainedModel",
        "Qwen2_5_VLTextModel",
    ],
    "qwen2_5_vl.processor": ["Qwen2_5_VLProcessor"],
    "qwen3_5.configuration": ["Qwen3_5VisionConfig"],
    "qwen3_5.modeling": ["Qwen3_5VisionModel"],
    "qwen3_vl.configuration": ["Qwen3VLConfig", "Qwen3VLTextConfig"],
    "qwen3_vl.modeling": [
        "Qwen3VLForConditionalGeneration",
        "Qwen3VLForConditionalGenerationDeprecated",
        "Qwen3VLModel",
        "Qwen3VLModelDeprecated",
        "Qwen3VLPretrainedModel",
        "Qwen3VLTextModel",
        "Qwen3VLModelFleet",
    ],
    "qwen3_vl.processor": ["Qwen3VLProcessor"],
    "qwen3_vl.video_processor": ["Qwen3VLVideoProcessor"],
    "qwen3_vl_moe.configuration": ["Qwen3VLMoeConfig", "Qwen3VLMoeTextConfig"],
    "qwen3_vl_moe.modeling": [
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3VLMoeForConditionalGenerationDeprecated",
        "Qwen3VLMoeModelDeprecated",
        "Qwen3VLMoeModel",
        "Qwen3VLMoePretrainedModel",
        "Qwen3VLMoeTextModel",
    ],
    "qwen3_omni_moe.configuration": ["Qwen3OmniMoeConfig", "Qwen3OmniMoeThinkerConfig", "Qwen3OmniMoeTextConfig"],
    "qwen3_omni_moe.modeling": [
        "Qwen3OmniMoeForConditionalGeneration",
        "Qwen3OmniMoeThinkerForConditionalGeneration",
        "Qwen3OmniMoePreTrainedModel",
        "Qwen3OmniMoeThinkerTextPreTrainedModel",
        "Qwen3OmniMoeThinkerTextModel",
        "Qwen3OmniMoeTalkerModel",
    ],
    "qwen3_omni_moe.processor": ["Qwen3OmniMoeProcessor"],
    "qwen3_omni_moe.feature_extractor": ["WhisperFeatureExtractor"],
    "qwen2_moe.configuration": ["Qwen2MoeConfig"],
    "qwen2_moe.modeling": [
        "Qwen2MoeModel",
        "Qwen2MoePretrainedModel",
        "Qwen2MoeForCausalLM",
        "Qwen2MoeForCausalLMPipe",
        "Qwen2MoePretrainingCriterion",
        "Qwen2MoeForCausalLMDeprecated",
        "Qwen2MoeForCausalLMPipeDeprecated",
    ],
    "qwen2_vl.image_processor": ["Qwen2VLImageProcessor"],
    "qwen2_vl.image_processor_fast": ["Qwen2VLImageProcessorFast"],
    "qwen2_vl.processor": ["Qwen2VLProcessor"],
    "qwen2_vl.video_processor": ["Qwen2VLVideoProcessor"],
    "qwen2_vl.vision_process": ["process_vision_info"],
    "qwen3.configuration": ["Qwen3Config"],
    "qwen3.modeling": [
        "Qwen3Model",
        "Qwen3PretrainedModel",
        "Qwen3ForCausalLM",
        "Qwen3ForCausalLMPipe",
        "Qwen3PretrainingCriterion",
        "Qwen3ForSequenceClassification",
        "Qwen3ForTokenClassification",
        "Qwen3SentenceEmbedding",
        "Qwen3ForCausalLMDeprecated",
        "Qwen3ForCausalLMPipeDeprecated",
    ],
    "qwen3_moe.configuration": ["Qwen3MoeConfig"],
    "qwen3_moe.modeling": [
        "Qwen3MoeModel",
        "Qwen3MoePretrainedModel",
        "Qwen3MoeForCausalLM",
        "Qwen3MoeForCausalLMPipe",
        "Qwen3MoePretrainingCriterion",
        "Qwen3MoeForCausalLMDeprecated",
    ],
    "qwen3_next.configuration": ["Qwen3NextConfig"],
    "falcon_h1.configuration": ["FalconH1Config"],
    "falcon_h1.modeling": ["FalconH1PretrainedModel", "FalconH1Model", "FalconH1ForCausalLM", "FalconH1Cache"],
    "qwen3_next.modeling": [
        "Qwen3NextModel",
        "Qwen3NextPretrainedModel",
        "Qwen3NextForCausalLM",
        "Qwen3NextForCausalLMPipe",
        "Qwen3NextPretrainingCriterion",
    ],
    "molmo.configuration": ["MolmoConfig"],
    "molmo.image_processing": ["MolmoImageProcessor"],
    "molmo.modeling": [
        "MolmoModel",
        "MolmoPretrainedModel",
        "MolmoForCausalLM",
    ],
    "molmo.processing": ["MolmoProcessor"],
    "llama": [],
    "mistral": [],
    "hunyuan": [],
    "llama4": [],
    "telechat": [],
    "qwen2": [],
    "ovis2": [],
    "glm_ocr": [],
    "qwen3": [],
    "deepseek_ocr2": [],
    "deepseek_v3": [],
    "ernie4_5": ["Ernie4_5DecoderLayer", "Ernie4_5Model", "Ernie4_5_ForCausalLM"],
    "ernie4_5_moe": ["Ernie4_5_MoeDecoderLayer", "Ernie4_5_MoeModel", "Ernie4_5_MoeForCausalLM"],
    "ernie4_5_moe_vl": [],
    "paddleocr_vl": [],
    "moondream2": [],
    "qwen2_5_vl": [],
    "qwen3_vl": [],
    "qwen3_5": [],
    "qwen3_vl_moe": [],
    "pixtral.configuration": ["PixtralVisionConfig"],
    "pixtral.image_processor": ["PixtralImageProcessor"],
    "pixtral.modeling": [
        "PixtralVisionModel",
        "PixtralPretrainedModel",
    ],
    "pixtral.processor": ["PixtralProcessor"],
    "pixtral": [],
    "mistral3.configuration": ["Mistral3Config"],
    "mistral3.modeling": [
        "Mistral3Model",
        "Mistral3ForConditionalGeneration",
        "Mistral3PretrainedModel",
    ],
    "mistral3": [],
    "molmo": [],
    "qwen2_moe": [],
    "qwen2_vl": [],
    "qwen3_moe": [],
    "qwen3_next": [],
    "llavaonevision1_5": [],
    "cohere": [],
    "minicpm3": [],
    "smollm3": [],
    "glm4_moe.configuration": ["Glm4MoeConfig"],
    "whisper.processor": ["WhisperFeatureExtractor"],
    "glm4_moe": ["Glm4MoeForCausalLMPipe", "Glm4MoeModel", "Glm4MoeForCausalLM", "Glm4MoeForCausalLMDeprecated"],
    "glm_moe_dsa.configuration": ["GlmMoeDsaConfig"],
    "glm_moe_dsa": ["GlmMoeDsaForCausalLMPipe", "GlmMoeDsaForCausalLM"],
    "granite": [],
    "granitemoehybrid": [],
    "minimax_m2.configuration": ["MiniMaxM2Config"],
    "minimax_m2": ["MiniMaxM2ForCausalLMPipe", "MiniMaxM2ForCausalLM"],
    "minicpm.configuration": ["MiniCPMConfig"],
    "minicpm.modeling": [
        "MiniCPMModel",
        "MiniCPMPretrainedModel",
        "MiniCPMForCausalLM",
        "MiniCPMForCausalLMPipe",
        "MiniCPMForSequenceClassification",
    ],
    "minicpm": [],
    "deepseek_v4.configuration": ["DeepseekV4Config"],
    "deepseek_v4": ["DeepseekV4ForCausalLMPipe", "DeepseekV4ForCausalLM"],
    "minimax.configuration": ["MiniMaxConfig"],
    "minimax": ["MiniMaxModel", "MiniMaxForCausalLM"],
    "glm4v_moe.image_processor": ["Glm4vImageProcessor"],
    "glm4v_moe.image_processor_fast": ["Glm4vImageProcessorFast"],
    "auto": ["AutoModelForCausalLM"],
    "legacy.tokenizer_utils_base": ["EncodingFast"],
    "legacy": [],
    "phi3.configuration": ["Phi3Config"],
    "phi3.tokenizer": ["Phi3Tokenizer"],
    "phi3.modeling": ["Phi3Model", "Phi3ForCausalLM", "Phi3ForCausalLMPipe"],
    "phi4_multimodal.configuration": [
        "Phi4MultimodalAudioConfig",
        "Phi4MultimodalConfig",
        "Phi4MultimodalVisionConfig",
    ],
    "phi4_multimodal.feature_extraction": ["Phi4MultimodalFeatureExtractor"],
    "phi4_multimodal.image_processor": ["Phi4MultimodalImageProcessor"],
    "phi4_multimodal.modeling": [
        "Phi4MMForCausalLM",
        "Phi4MMForConditionalGeneration",
        "Phi4MultimodalAudioModel",
        "Phi4MultimodalForCausalLM",
        "Phi4MultimodalForConditionalGeneration",
        "Phi4MultimodalModel",
        "Phi4MultimodalPreTrainedModel",
        "Phi4MultimodalVisionModel",
    ],
    "phi4_multimodal.processor": ["Phi4MultimodalProcessor"],
    "glm4v_moe.configuration": ["Glm4vMoeConfig", "Glm4vMoeTextConfig", "Glm4vMoeVisionConfig"],
    "glm4v_moe.modeling": [
        "Glm4vMoeForConditionalGeneration",
        "Glm4vMoeModel",
        "Glm4vMoePreTrainedModel",
        "Glm4vMoeTextModel",
        "Glm4vMoeVisionModel",
    ],
    "glm4v_moe.processor": ["Glm4vProcessor"],
    "glm4v_moe.video_processor": ["Glm4vVideoProcessor"],
    "glm4v_moe": [],
    "glm_ocr.configuration": ["GlmOcrConfig", "GlmOcrTextConfig", "GlmOcrVisionConfig"],
    "glm_ocr.modeling": [
        "GlmOcrForConditionalGeneration",
        "GlmOcrModel",
        "GlmOcrPreTrainedModel",
    ],
    "glm_ocr.processor": ["Glm46VProcessor"],
    "glm_ocr.image_processor": ["Glm46VImageProcessor"],
    "openelm.configuration": ["OpenELMConfig"],
    "openelm.modeling": [
        "OpenELMModel",
        "OpenELMForCausalLM",
        "OpenELMForCausalLMPipe",
    ],
    "openelm": [],
    "stablelm": [],
    "stablelm.configuration": ["StableLmConfig"],
    "stablelm.modeling": [
        "StableLmModel",
        "StableLmForCausalLM",
        "StableLmForCausalLMPipe",
        "StableLmPretrainedModel",
        "StableLmRotaryEmbedding",
        "StableLmDecoderLayer",
        "StableLmAttention",
    ],
    "olmo2.configuration": ["Olmo2Config"],
    "olmo2.modeling": ["Olmo2DecoderLayer", "Olmo2Model", "Olmo2ForCausalLM", "Olmo2ForCausalLMPipe"],
    "olmo2": [],
    "olmo3": [],
    "olmo3.configuration": ["Olmo3Config"],
    "olmo3.modeling": [
        "Olmo3ModelProvider",
        "Olmo3Model",
        "Olmo3PretrainedModel",
        "Olmo3ForCausalLM",
        "Olmo3ForCausalLMPipe",
        "Olmo3ForCausalLMDeprecated",
        "Olmo3ForCausalLMPipeDeprecated",
    ],
    "internlm.configuration": ["InternLMConfig"],
    "internlm.modeling": [
        "InternLMModel",
        "InternLMForCausalLM",
        "InternLMForCausalLMPipe",
    ],
    "internlm.tokenizer": ["InternLMTokenizer"],
    "intern_lm3.configuration": ["InternLM3Config"],
    "intern_lm3.modeling": [
        "InternLM3Model",
        "InternLM3ForCausalLM",
        "InternLM3ForCausalLMPipe",
    ],
    "intern_lm3.tokenizer": ["InternLM3Tokenizer"],
    "intern_lm2_5.configuration": ["InternLM25Config"],
    "intern_lm2_5.modeling": [
        "InternLM25DecoderLayer",
        "InternLM25Model",
        "InternLM25ForCausalLM",
        "InternLM25PretrainedModel",
        "InternLM25ForSequenceClassification",
        "InternLM25ForQuestionAnswering",
        "InternLM25ForTokenClassification",
    ],
    "intern_lm2_5.tokenizer": ["InternLM25Tokenizer"],
    "intern.configuration": ["InternLM2Config"],
    "intern.modeling": [
        "InternLM2PretrainedModel",
        "InternLM2Model",
        "InternLM2ForCausalLM",
        "InternLM2ForSequenceClassification",
        "InternLM2ForQuestionAnswering",
        "InternLM2ForTokenClassification",
    ],
    "intern_lm2.tokenizer": ["InternLM2Tokenizer"],
    "gemma4_moe.configuration": ["Gemma4MoeConfig"],
    "gemma4_moe.modeling": ["Gemma4MoeForCausalLM"],
    "gemma4_moe": [],
    "phi4.configuration": ["Phi4Config"],
    "phi4.modeling": ["Phi4Model", "Phi4ForCausalLM"],
    "phi4.tokenizer": ["Phi4Tokenizer"],
}

if TYPE_CHECKING:
    from .attention_utils import create_bigbird_rand_mask_idx_list
    from .audio_processing_utils import SequenceFeatureExtractor
    from .configuration_utils import PretrainedConfig
    from .feature_extraction_utils import BatchFeature, FeatureExtractionMixin
    from .image_processing_utils import (
        BaseImageProcessor,
        ImageProcessingMixin,
        PaddleImageProcessingMixin,
    )
    from .image_processing_utils_fast import BaseImageProcessorFast
    from .model_utils import PretrainedModel, register_base_model
    from .moe_gate import *
    from .moe_layer import *
    from .processing_utils import ProcessorMixin
    from .sequence_parallel_utils import (
        AllGatherVarlenOp,
        sequence_parallel_sparse_mask_labels,
    )
    from .tensor_parallel_utils import fused_head_and_loss_fn, parallel_matmul
    from .tokenizer_utils import (
        AddedToken,
        BPETokenizer,
        PretrainedTokenizer,
        PreTrainedTokenizer,
        PreTrainedTokenizerBase,
        PreTrainedTokenizerFast,
        convert_to_unicode,
        is_chinese_char,
        normalize_chars,
        tokenize_chinese_chars,
        tokenize_special_chars,
    )
    from .video_processing_utils import BaseVideoProcessor

    with suppress(Exception):
        from paddle.distributed.fleet.utils.sequence_parallel_utils import (
            AllGatherOp,
            ColumnSequenceParallelLinear,
            GatherOp,
            ReduceScatterOp,
            RowSequenceParallelLinear,
            ScatterOp,
            mark_as_sequence_parallel_parameter,
            register_sequence_parallel_allreduce_hooks,
        )

    # isort: split
    from .auto.configuration import *
    from .auto.image_processing import *
    from .auto.modeling import *
    from .auto.processing import *
    from .auto.tokenizer import *
    from .auto.video_processing import *
    from .deepseek_ocr2 import *
    from .cohere import *
    from .deepseek_v3 import *
    from .deepseek_v4 import *
    from .diff_transformer import *
    from .ernie4_5 import *
    from .ernie4_5_moe import *
    from .ernie4_5_moe_vl import *
    from .gemma3 import *
    from .gemma3_text import *
    from .gemma4_moe import *
    from .glm4_moe import *
    from .glm4v_moe import *
    from .glm_moe_dsa import *
    from .glm_ocr import *
    from .gpt_oss import *
    from .granite import *
    from .granitemoehybrid import *
    from .hunyuan import *
    from .intern import *
    from .intern_lm2 import InternLM2Tokenizer
    from .intern_lm2_5 import *
    from .intern_lm3 import *
    from .internlm import *
    from .kimi_k2 import *
    from .kimi_k3 import *
    from .kimi_k25 import *
    from .paddleocr_vl import *
    from .moondream2 import *
    from .llama import *
    from .llavaonevision1_5 import *
    from .mimo import *
    from .telechat import *
    from .minicpm import *
    from .minicpm3 import *
    from .minimax import *
    from .minimax_m2 import *
    from .mistral import *
    from .molmo import *
    from .olmo2 import *
    from .olmo3 import *
    from .openelm import *
    from .optimization import *
    from .ovis2 import *
    from .paddleocr_vl import *
    from .phi3 import *
    from .phi4 import *
    from .phi4_multimodal import *
    from .qwen2 import *
    from .qwen2_5_vl import *
    from .qwen2_moe import *
    from .qwen2_vl import *
    from .qwen3 import *
    from .qwen3_5 import *
    from .qwen3_moe import *
    from .qwen3_next import *
    from .qwen3_omni_moe import *
    from .qwen3_vl import *
    from .qwen3_vl_moe import *
    from .seed_oss import *
    from .shieldgemma2 import *
    from .pixtral import *
    from .mistral3 import *
    from .smollm3 import *
    from .stablelm import *
else:
    sys.modules[__name__] = _LazyModule(
        __name__,
        globals()["__file__"],
        import_structure,
        module_spec=__spec__,
    )

logging.getLogger("transformers").addFilter(
    lambda record: "None of PyTorch, TensorFlow >= 2.0, or Flax have been found." not in str(record.getMessage())
)
