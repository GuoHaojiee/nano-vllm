from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


# Block 表示 KV cache 里的一个物理页（page），存放固定 block_size 个 token 的 K/V 张量。
# BlockManager 用引用计数 + 哈希表实现了"分页显存管理 + 前缀缓存(prefix caching)"：
# 只要两条序列在某个 block 边界前的 token 完全一样，就能直接复用同一块物理显存，不用重新计算/存储。
class Block:

    def __init__(self, block_id):
        self.block_id = block_id   # 物理 block 编号，固定不变，用来索引实际显存中的 KV cache 张量
        self.ref_count = 0          # 有多少条序列正在使用这个 block（前缀缓存命中时可以 >1）
        self.hash = -1              # 这个 block 内容的哈希值（含前一个 block 的哈希，构成链式哈希），-1 表示还没被填充过
        self.token_ids = []         # 这个 block 实际存的 token 内容，用于哈希碰撞时做精确比对

    def update(self, hash: int, token_ids: list[int]):
        # prefill 计算完某个 block 后，把它的内容登记下来，供后续新请求做前缀匹配
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        # 一个 block 被重新分配给别的序列使用前的清空操作
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]   # 所有物理 block（显存页）的池子
        self.hash_to_block_id: dict[int, int] = dict()                      # 哈希 -> block_id，用于 O(1) 查找“这段前缀是否已经算过”
        self.free_block_ids: deque[int] = deque(range(num_blocks))          # 当前空闲、可分配的 block id 队列
        self.used_block_ids: set[int] = set()                                # 当前正被占用（ref_count>0）的 block id 集合

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        # 链式哈希：把“上一个 block 的哈希”也编码进当前哈希，这样两个 block 只有在
        # 前面所有 block 内容都相同的前提下，哈希才可能相同——保证的是“前缀”而不仅是单个 block 内容。
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self) -> int:
        # 从空闲队列里取一个 block 分配出去（不做哈希匹配的“全新分配”）
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        # 如果这个 block 之前登记过哈希（比如上一个用户释放后还没被复用），先把旧的哈希索引清掉，避免脏数据
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        # 引用计数归零后，把 block 放回空闲队列（注意：并不立即清空哈希索引，为的是让后来者还能命中缓存，
        # 只有等它被 _allocate_block 真正复用时才会清理）
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> int:
        # 调度前的“预演”：不真正分配，只是探测这条新序列的 prompt 有多少 block 能命中前缀缓存，
        # 以及还需要多少全新 block，从而判断当前空闲 block 是否够用。
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks
        # 注意最后一个 block 不参与前缀匹配（seq.num_blocks - 1）：因为最后一个 block 大概率没填满，
        # 内容会在后续 append 时继续变化，此刻拿去做哈希意义不大（且更常见的是它还不完整）。
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)   # 链式哈希：依赖前面所有 block 都命中
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                # 哈希没查到，或者哈希碰撞但内容对不上 —— 前缀匹配到此为止，后面全部按新 block 处理
                break
            num_cached_blocks += 1
            if block_id in self.used_block_ids:
                # 命中的 block 正被别人占用（ref_count 会 +1 共享），不需要消耗一个新的空闲 block
                num_new_blocks -= 1
        if len(self.free_block_ids) < num_new_blocks:
            return -1   # 空闲 block 不够，本次调度进不来，Scheduler 据此把它退回等待队列
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        # 真正执行分配：前 num_cached_blocks 个 block 复用缓存（增加引用计数），
        # 剩下的 block 全新分配。分配结果记录进 seq.block_table，即“这条序列的页表”。
        assert not seq.block_table
        h = -1
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1              # 共享已在用的 block，只加引用计数
            else:
                block.ref_count = 1                # 命中了曾经用过、现在空闲的 block，把它从空闲队列里“捞回来”
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        for i in range(num_cached_blocks, seq.num_blocks):
            # 没命中缓存的部分，走全新分配（这些 block 后面 prefill 计算完才会被 hash_blocks 登记进哈希表）
            seq.block_table.append(self._allocate_block())
        # 记录命中了多少 token 的前缀缓存，ModelRunner 据此跳过这部分 token 的注意力/KV写入计算
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    def deallocate(self, seq: Sequence):
        # 序列结束时释放它占用的所有 block；只有引用计数降为 0（没人再共享它）才真正回收
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        # decode 阶段每生成 1 个 token，只有当 token 数刚好跨过一个新 block 边界（len % block_size == 1，
        # 即上一个 block 恰好满了、新 token 是下一个 block 的第一个）时才需要占用一个新 block。
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        # 与 can_append 对应：真正在需要时才追加一个新 block 到 block_table 末尾
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        # prefill 计算完一批 token 后，把新填满的整块 block 登记进哈希表，供后续别的请求做前缀缓存命中。
        # 注意：只有“恰好被填满”的 block 才有资格登记（哈希依赖完整、固定的内容）。
        start = seq.num_cached_tokens // self.block_size          # 上次已经登记过的 block 数（从这里继续）
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size  # 这一步 forward 后新填满的 block 数上限
        if start == end: return   # 还没有新的整块被填满，跳过
        # 链式哈希要接着上一个已登记 block 的哈希值继续算，保证哈希代表的是“从头到这里的完整前缀”
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
