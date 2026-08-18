from dataclasses import dataclass


# 每条生成请求(seq)携带的采样超参数，随请求一起传入 generate()
@dataclass(slots=True)
class SamplingParams:
    temperature: float = 1.0   # softmax 温度，越大越随机；本实现不支持贪心(=0)采样
    max_tokens: int = 64       # 最多生成多少个新 token 后强制停止
    ignore_eos: bool = False   # True 时即使采样到 eos token 也不停止，一直生成到 max_tokens

    def __post_init__(self):
        # 温度必须严格大于 0，因为 Sampler 里用 logits/temperature，且不支持 argmax 贪心解码
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
