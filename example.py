# 最小可运行示例：演示"一个seq进来"到"拿到生成结果"的完整用户侧调用方式
import os
import sys
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer

def main():
    path = os.path.expanduser("~/models/Qwen3-0.6B")
    # tokenizer = AutoTokenizer.from_pretrained(path)
    # 注意：下面第20行用到了 tokenizer.apply_chat_template，但这里的tokenizer被注释掉了，
    # 目前会因为 NameError 报错——如果要跑通，需要取消上面这行的注释。
    llm = LLM(path, enforce_eager=False, tensor_parallel_size=1)   # 构造LLMEngine：加载模型、分配KV cache等都在这一步完成
    #                ↑ 改成 False
    sampling_params = SamplingParams(temperature=0.6, max_tokens=512)   # 所有prompt共用同一份采样参数

    if len(sys.argv) > 1:
        prompts = sys.argv[1:]   # 支持命令行传入自定义prompt
    else:
        prompts = ["你是？"
                   , "武汉市多大？"]

    # Qwen系列是对话模型，需要先套用chat template（加上<|im_start|>等特殊token）才能得到模型真正期望的输入格式
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    # generate() 内部：add_request()把每个prompt包装成Sequence -> Scheduler循环调度 -> ModelRunner跑forward+采样，
    # 直到所有序列都生成完毕（命中eos或达到max_tokens）才返回
    outputs = llm.generate(prompts, sampling_params)
    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")

if __name__ == "__main__":
    main()
