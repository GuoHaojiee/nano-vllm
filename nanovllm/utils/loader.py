import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    # 没有自定义weight_loader的参数（比如没做张量并行切分的层）走这个兜底逻辑：直接整份拷贝
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    # 把HuggingFace格式(safetensors)的checkpoint权重，逐个加载进nanovllm自己定义的模型结构里。
    # 由于nanovllm把q_proj/k_proj/v_proj等合并成了qkv_proj，这里需要按 packed_modules_mapping
    # 做名字重映射，并且调用带shard_id的weight_loader来正确定位到合并权重里的对应位置。
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:   # 用safetensors的mmap方式打开，避免一次性读入所有权重
            for weight_name in f.keys():
                for k in packed_modules_mapping:
                    if k in weight_name:
                        # 命中了"这个权重属于某个合并模块"的情况，比如 weight_name 含 "q_proj" -> 实际要写入 "qkv_proj"
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)   # 带shard_id，切到合并权重的对应段
                        break
                else:
                    # 普通权重：名字不需要重映射，直接按参数名找到对应Parameter并加载
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
