# 吞吐量压测脚本：用大量随机token构造的假prompt，一次性提交给引擎，观察连续批处理下的整体吞吐
import os
import time
from random import randint, seed
from nanovllm import LLM, SamplingParams
# from vllm import LLM, SamplingParams   # 换成这行可以用官方vllm跑同样的压测做对比


def main():
    seed(0)
    num_seqs = 256          # 同时提交256条请求，模拟高并发场景
    max_input_len = 1024
    max_ouput_len = 1024

    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    llm = LLM(path, enforce_eager=False, max_model_len=4096)

    # 用随机token id构造假prompt（不需要真实语义，只是压测计算吞吐），每条长度在[100, max_input_len]间随机
    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, max_input_len))] for _ in range(num_seqs)]
    # ignore_eos=True：随机token本来就不会正好采样到eos，这里显式忽略，保证每条序列都生成到各自的max_tokens
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_ouput_len)) for _ in range(num_seqs)]
    # uncomment the following line for vllm
    # prompt_token_ids = [dict(prompt_token_ids=p) for p in prompt_token_ids]

    llm.generate(["Benchmark: "], SamplingParams())   # 先跑一次小请求"预热"（触发CUDA Graph捕获等一次性开销，不计入计时）
    t = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)   # 真正计时的这一批：引擎内部会自动做连续批处理调度
    t = (time.time() - t)
    total_tokens = sum(sp.max_tokens for sp in sampling_params)   # 忽略了eos，所以总生成token数就是各自max_tokens之和
    throughput = total_tokens / t
    print(f"Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")


if __name__ == "__main__":
    main()
