# 训练能力支持
|模型|PT / CPT|SFT|SFT-LoRA|DPO|DPO-LoRA|
|-|-|-|-|-|-|
|Cohere|✓|✓|✓|✓|✓|
|StableLM|✓|✓|✓|✓|✓|
|SmolLM3|x|✓|✓|x|x|
|DeepSeekv3|✓|✓|✓|✓|✓|
|🏛️ERNIE-4.5|✓|✓|✓|✓|✓|
|Gemma3|✓|✓|✓|✓|✓|
|GLM-4.5|✓|✓|✓|✓|✓|
|GPT-OSS|✓|✓|✓|x|x|
|Seed-OSS|✓|✓|✓|x|x|
|Granite|✓|✓|✓|✓|✓|
|Granite 4|✓|✓|x|x|x|
|Hunyuan Dense V1|✓|✓|✓|x|x|
|InternLM|✓|✓|✓|x|x|
|LLaMA3|✓|✓|✓|✓|✓|
|Mistral|x|✓|✓|x|x|
|LLaMA4-Text|✓|✓|✓|x|x|
|Falcon-H1|✓|✓|✓|x|x|
|MiniCPM|x|✓|✓|x|x|
|MiMo|✓|✓|✓|✓|x|
|MiniMax-Text-01|✓|✓|✓|x|x|
|OpenELM|✓|✓|✓|✓|✓|
|OLMo2|✓|✓|✓|✓|✓|
|OLMo3|✓|✓|✓|x|✓|
|Phi4|✓|✓|✓|✓|✓|
|Qwen2|✓|✓|✓|✓|✓|
|Qwen3|✓|✓|✓|✓|✓|
|Qwen3-Next|✓|✓|✓|✓|✓|
|TeleChat|✓|✓|✓|x|x|
|DeepSeek-OCR-2|x|✓|✓|x|x|
|FastVLM|x|✓|x|x|x|
|LFM2-VL|x|✓|✓|x|x|
|LLaVA-OneVision-1.5|x|✓|✓|x|x|
|Llama Guard 4|x|✓|✓|x|x|
|🏛️ERNIE-4.5-VL|x|✓|✓|x|x|
|Phi-4-multimodal|x|✓|✓|x|x|
|AyaVision|x|✓|✓|x|x|
|🏛️PaddleOCR-VL|x|✓|✓|x|x|
|LLaVA-NeXT|x|✓|✓|x|x|
|Molmo|x|✓|✓|x|x|
|Ovis2|x|✓|✓|x|x|
|InternVL3|x|✓|✓|x|x|
|InternVL3.5|x|✓|✓|x|x|
|Qwen2.5-VL|x|✓|✓|x|x|
|Qwen3-VL|x|✓|✓|x|x|
|Mistral-Small-3.1|x|✓|✓|x|x|

# 分布式能力支持
|模型|TP + SP|PP|EP|CP|DP|FSDP|
|-|-|-|-|-|-|-|
|Cohere|✓|✓|-|x|✓|✓|
|StableLM|✓|✓|-|x|✓|✓|
|SmolLM3|✓|✓|-|x|✓|x|
|DeepSeekv3|✓|✓|✓|x|✓|✓|
|🏛️ERNIE-4.5|✓|✓|✓|x|✓|✓|
|Gemma3|x|✓|-|x|✓|✓|
|GLM-4.5|✓|✓|✓|✓|✓|✓|
|GPT-OSS|✓|✓|x|x|✓|✓|
|Seed-OSS|✓|✓|-|x|✓|✓|
|Granite|✓|✓|-|x|✓|✓|
|Granite 4|✓|✓|-|x|✓|✓|
|Hunyuan Dense V1|✓|✓|-|x|✓|✓|
|InternLM|✓|✓|-|x|x|x|
|LLaMA3|✓|✓|-|x|✓|✓|
|Mistral|✓|✓|-|x|✓|x|
|LLaMA4-Text|x|x|x|x|✓|✓|
|Falcon-H1|x|x|-|x|✓|x|
|MiniCPM|✓|✓|-|x|✓|x|
|MiMo|✓|✓|-|x|✓|✓|
|MiniMax-Text-01|x|x|x|x|✓|✓|
|OpenELM|x|✓|-|x|✓|✓|
|OLMo2|✓|✓|-|x|✓|✓|
|OLMo3|✓|✓|-|x|✓|x|
|Phi4|✓|✓|-|x|✓|✓|
|Qwen2|✓|✓|x|x|✓|✓|
|Qwen3|✓|✓|✓|✓|✓|✓|
|Qwen3-Next|✓|✓|✓|x|✓|✓|
|TeleChat|✓|✓|-|x|x|x|
|DeepSeek-OCR-2|x|x|-|x|x|x|
|FastVLM|✓|x|-|x|x|x|
|LFM2-VL|x|x|-|x|x|x|
|LLaVA-OneVision-1.5|✓|x|-|x|✓|x|
|Llama Guard 4|x|x|-|x|x|x|
|🏛️ERNIE-4.5-VL|✓|✓|✓|x|✓|✓|
|Phi-4-multimodal|x|x|-|x|✓|✓|
|AyaVision|x|x|-|x|✓|✓|
|🏛️PaddleOCR-VL|x|x|-|x|✓|✓|
|LLaVA-NeXT|x|x|-|x|✓|✓|
|Molmo|x|x|x|x|✓|✓|
|Ovis2|x|x|-|x|x|x|
|InternVL3|✓|x|-|x|✓|✓|
|InternVL3.5|✓|x|x|x|✓|✓|
|Qwen2.5-VL|✓|x|-|x|✓|✓|
|Qwen3-VL|x|x|✓|x|✓|✓|
|Mistral-Small-3.1|✓|x|-|x|✓|x|

# 多硬件训练支持
|模型|昆仑芯 P800|天数智芯天垓150|沐曦 C550|摩尔线程 S5000|
|-|-|-|-|-|
|🏛️PaddleOCR-VL|✓|✓|x|✓|
|🏛️ERNIE-4.5|✓|✓|✓|✓|
|DeepSeekv3|✓|x|x|x|
