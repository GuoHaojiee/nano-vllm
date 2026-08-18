from nanovllm.engine.llm_engine import LLMEngine


# LLM 只是 LLMEngine 的一个“马甲”类，不添加任何新逻辑，
# 目的是让用户 API 看起来跟 vllm 的 `LLM(...)` 一致，用起来更熟悉。
class LLM(LLMEngine):
    pass
