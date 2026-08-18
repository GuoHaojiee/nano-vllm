import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


# LLMEngine 是整个引擎的“大脑”：持有 tokenizer、Scheduler、ModelRunner（可能多进程张量并行），
# 对外暴露 add_request()/generate() 作为一个 seq 进来后完整推理流程的起点。
class LLMEngine:

    def __init__(self, model, **kwargs):
        # kwargs 里混杂着 Config 的字段和其它无关参数，这里只挑出 Config dataclass 真正认识的字段
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size   # 把 KV cache 分页大小同步给 Sequence 类（类属性，全局生效）
        self.ps = []       # 子进程句柄列表（张量并行时，rank 1..N-1 跑在独立进程里）
        self.events = []   # 每个子进程一个 mp.Event，用于主进程和子进程之间的“一步一同步”握手
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            # 子进程直接以 ModelRunner(config, rank, event) 的方式启动：
            # rank>0 的 ModelRunner 内部会进入一个等待共享内存指令的循环，而不是立刻返回
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        # rank 0（主进程自己）的 ModelRunner：真正驱动模型 forward、也负责把指令广播给其它 rank
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id   # 结束符 id 依赖 tokenizer，加载完 tokenizer 后才能确定
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)   # 进程退出时自动清理子进程，避免残留

    def exit(self):
        self.model_runner.call("exit")   # 通知（含子进程在内的）ModelRunner 退出各自的等待循环
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        # === “一个 seq 进来”的起点 ===：字符串先 tokenize 成 token id 列表，
        # 包装成 Sequence 对象后扔进 Scheduler 的等待队列，此时还没有做任何计算
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        # 引擎的一步：调度一批序列 -> 跑一次模型 forward+采样 -> 用结果更新序列状态
        seqs, is_prefill = self.scheduler.schedule()
        # 统计口径：prefill 用正数记录本步处理了多少 token（吞吐分子），decode 用负数记录处理了多少条序列，
        # 靠符号区分两种阶段，供下面计算 prefill/decode 吞吐率时判断走哪个分支
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.model_runner.call("run", seqs, is_prefill)   # 真正的模型前向 + 采样，得到每条序列的新 token
        self.scheduler.postprocess(seqs, token_ids, is_prefill)        # 把新 token 写回序列，判断是否结束/回收显存
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        # 面向用户的同步批量生成接口：一次性提交一批 prompt，内部循环调用 step() 直到全部生成完毕
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)   # 允许所有 prompt 共用同一份采样参数
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)   # 把每个 prompt 都变成一个 Sequence 放进调度队列
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():   # 只要还有序列在 waiting 或 running，就持续推进
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)   # prefill：token数/耗时
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)   # decode：序列数/耗时（每条序列每步恰好生成1个token）
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids   # 收集已经生成完毕的序列结果
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]   # 按提交顺序（seq_id）恢复原始顺序
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
