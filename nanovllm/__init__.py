# 包的对外入口：用户只需要 `from nanovllm import LLM, SamplingParams` 即可使用
from nanovllm.llm import LLM  # LLM 是整个引擎的门面类（其实就是 LLMEngine 的别名）
from nanovllm.sampling_params import SamplingParams  # 每次生成请求携带的采样超参数
