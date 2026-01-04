# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
The file has been adapted from two fairscale files:
 (1) https://github.com/facebookresearch/fairscale/blob/master/fairscale/nn/moe/moe_layer.py
 (2) https://github.com/facebookresearch/fairscale/blob/master/fairscale/nn/moe/top2gate.py
 Git commit hash: 34df606902a240567a0d898037ece55c2f1336cf
 We retain the following license from the original files:
"""

# Copyright (c) Facebook, Inc. and its affiliates. All rights reserved.
#
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.

from deepspeed.utils.timer import SynchronizedWallClockTimer
from deepspeed.utils import logger
from deepspeed.utils.bwc import bwc_tensor_model_parallel_world_size
from typing import Callable, Dict, TYPE_CHECKING, Any, Optional, Tuple, Union

import torch
from torch import Tensor
from torch.nn import Module
import torch.nn.functional as F
from deepspeed.utils import groups
from .mappings import drop_tokens, gather_tokens

if TYPE_CHECKING:
    Base = Module[Tensor]
else:
    Base = Module

TOPK_GATE_TIMER = 'topk_gate'
MOE_TIMER = 'moe'
FIRST_ALLTOALL_TIMER = '1st_a2a'
SECOND_ALLTOALL_TIMER = '2nd_a2a'

uniform_map: Dict[torch.device, Callable] = {}
gumbel_map: Dict[torch.device, Callable] = {}
exp_selection_uniform_map: Dict[torch.device, Callable] = {}

try:
    # To enable Tutel MoE optimizations:
    #   python3 -m pip install --user --upgrade git+https://github.com/deepspeedai/tutel@v0.1.x
    from tutel import moe as tutel_moe
    TUTEL_INSTALLED = True
except:
    # Fail silently so we don't spam logs unnecessarily if user isn't using tutel
    TUTEL_INSTALLED = False
    pass


def multiplicative_jitter(x, device: torch.device, epsilon=1e-2):
    """
    Modified from switch transformer paper. mesh transformers
    Multiply values by a random number between 1-epsilon and 1+epsilon.
    Makes models more resilient to rounding errors introduced by bfloat16.
    This seems particularly important for logits.
    Args:
        x: a torch.tensor
        device: torch.device
        epsilon: a floating point value
    Returns:
        a jittered x.
    """
    if epsilon == 0:
        return x
    uniform = uniform_map.get(device)
    if uniform is None:
        uniform = torch.distributions.uniform.Uniform(low=torch.tensor(1.0 - epsilon, device=device),
                                                      high=torch.tensor(1.0 + epsilon,
                                                                        device=device)).rsample  # type: ignore
        uniform_map[device] = uniform
    return x * uniform(x.shape)


def gumbel_rsample(shape: Tuple, device: torch.device) -> Tensor:
    gumbel = gumbel_map.get(device)
    if gumbel is None:
        one = torch.tensor(1.0, device=device)
        zero = torch.tensor(0.0, device=device)
        gumbel = torch.distributions.gumbel.Gumbel(zero, one).rsample  # type: ignore
        gumbel_map[device] = gumbel
    return gumbel(shape)


from deepspeed import comm as dist

# einsum dimensions: (g)roup, (s)equence, (e)xpert, (m)odel, (c)apacity
# See https://arxiv.org/pdf/2006.16668.pdf for details.


# Based on https://github.com/pytorch/pytorch/pull/40762
class _AllToAll(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, group: dist.ProcessGroup, input: Tensor) -> Tensor:  # type: ignore
        ctx.group = group
        input = input.contiguous()
        output = torch.empty_like(input)
        dist.all_to_all_single(output, input, group=group)
        return output

    @staticmethod
    def backward(ctx: Any, *grad_output: Tensor) -> Tuple[None, Tensor]:
        return (None, _AllToAll.apply(ctx.group, *grad_output))


# einsum rewrites are on par or more performant
# switch can be bubbled up in future
USE_EINSUM = True


# einsum dimensions: (g)roup, (s)equence, (e)xpert, (m)odel, (c)apacity
# See https://arxiv.org/pdf/2006.16668.pdf for details.
def einsum(rule, a, b):
    if USE_EINSUM:
        return torch.einsum(rule, a, b)
    elif rule == 's,se->se':
        return a.reshape(a.shape[0], -1) * b
    elif rule == 'se,sc->sec':
        return a.unsqueeze(2) * b.unsqueeze(1)
    elif rule == 'se,se->s':
        return torch.bmm(a.unsqueeze(1), b.unsqueeze(2)).reshape(-1)
    elif rule == 'se,sec->sec':
        return a.unsqueeze(2) * b
    elif rule == 'sec,sm->ecm':
        s = a.shape[0]
        e = a.shape[1]
        c = a.shape[2]
        m = b.shape[1]
        return torch.matmul(a.reshape(s, -1).t(), b).reshape(e, c, m)
    elif rule == 'sec,ecm->sm':
        return torch.matmul(a.reshape(a.shape[0], -1), b.reshape(-1, b.shape[-1]))
    elif rule == 'ks,ksm->sm':
        k = b.shape[0]
        s = b.shape[1]
        m = b.shape[2]
        # [k, s] -> [s, k] -> [s, 1, k]
        a = a.t().unsqueeze(1)
        # [k,s,m] -> [k, sm] -> [sm, k] -> [s, m, k]
        b = b.reshape(k, -1).t().reshape(s, m, k)
        # bmm([s, 1, k], [s, m, k]^t) -> [s, m, 1]
        return torch.bmm(a, b.transpose(1, 2)).squeeze(2)
    else:
        return torch.einsum(rule, a, b)


# The following functions are extracted and scripted
# because otherwise during a torch.jit.trace, the non-Tensor
# values used in the calculations get recorded as constants.
# torch.jit.script coerces them into Tensors and preserves
# their dynamic shapes. This enables ONNX export.
# We can't script the entire top1gating function because it
# includes stateful caching logic which is incompatible with ONNX.


@torch.jit.script
def _capacity(gates: Tensor, capacity_factor: Tensor, min_capacity: Tensor) -> Tensor:
    # gates has shape of SE
    num_tokens = gates.shape[0]
    num_experts = gates.shape[1]
    # to(torch.int64) works around a bug in torch.onnx.export:
    # it should cast k to int64 when converting torch.topk but it doesn't.
    capacity = torch.ceil((num_tokens / num_experts) * capacity_factor).to(torch.int64)
    if capacity < min_capacity:
        capacity = min_capacity.to(torch.int64)
    return capacity


@torch.jit.script
def _top_idx(source, k):
    return torch.topk(source, k=k, dim=0)[1]


@torch.jit.script
def _one_hot_to_float(x, num_classes):
    return F.one_hot(x, num_classes=num_classes).float()

import pynvml
import torch
import threading
import time
import math
class KalmanWeightTracker:
    def __init__(self, init_value=1.0, process_var=1e-3, measurement_var=1e-2):
        """
        简易一维卡尔曼滤波器，用于平滑 λ₁ / λ₂。
        """
        self.x = init_value  # 当前估计值
        self.P = 1.0         # 协方差
        self.Q = process_var # 过程噪声
        self.R = measurement_var  # 观测噪声

    def update(self, measurement):
        # 预测步骤
        self.P = self.P + self.Q
        # 卡尔曼增益
        K = self.P / (self.P + self.R)
        # 更新估计
        self.x = self.x + K * (measurement - self.x)
        # 更新协方差
        self.P = (1 - K) * self.P
        return self.x

kalman_lambda1 = KalmanWeightTracker(init_value=1.0, process_var=1e-3, measurement_var=5e-3)
kalman_lambda2 = KalmanWeightTracker(init_value=0.5, process_var=1e-3, measurement_var=5e-3)

# 全局缓冲区：存储 lambda2 的旧值历史
class Lambda2HistoryBuffer:
    def __init__(self, max_history=10):
        self.max_history = max_history  # 存储前 max_history 次的旧值
        self.history = []  # 旧值列表
    
    def add(self, old_lambda2):
        """添加一个旧值到历史缓冲区"""
        self.history.append(old_lambda2)
        # 只保留最近的 max_history 个值
        if len(self.history) > self.max_history:
            self.history.pop(0)
    
    def get_average(self):
        """获取历史旧值的平均值"""
        if len(self.history) == 0:
            return 1.0  # 初始值
        return sum(self.history) / len(self.history)
    
    def reset(self):
        """重置缓冲区"""
        self.history.clear()

lambda2_history = Lambda2HistoryBuffer(max_history=10)

def get_lambda1():
    """
    λ₁: 负载均衡损失权重（受GPU利用率影响）
    """
    # start_time = time.perf_counter()  # ⏱ 启动计时器
    # timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    try:
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        utils = []
        start_time = time.perf_counter()  # ⏱ 启动计时器
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            utils.append(util.gpu)
        avg_util = sum(utils) / len(utils)
        pynvml.nvmlShutdown()

        # 将 GPU 利用率映射到 [0.5, 1.5]
        measured_lambda = max(0.5, 1.5 - avg_util / 100.0)
        smoothed_lambda = kalman_lambda1.update(measured_lambda)

        # end_time = time.perf_counter()
        # elapsed_ms = (end_time - start_time) * 1000.0
        # print(f"[{timestamp}] get_lambda1(): time={elapsed_ms:.3f} ms")
        return smoothed_lambda
    except Exception:
        print("出错时回退为默认 λ1")
        return kalman_lambda1.update(1.0)

    
# def get_lambda2(prev_lambda2=[0.3], alpha_ema=0.8):
#     """
#     λ₂: 样本放置损失权重（基于当前 GPU 的吞吐量代理）
#     """
#     try:
#         import pynvml
#         pynvml.nvmlInit()
#         current_gpu = torch.cuda.current_device()
#         handle = pynvml.nvmlDeviceGetHandleByIndex(current_gpu)

#         # 获取 GPU 的 SM 吞吐率 (GPU utilization)
#         util = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
#         pynvml.nvmlShutdown()

#         # 归一化并映射
#         norm_comm = util / 100.0
#         measured_lambda = 0.1 + 0.9 * norm_comm

#         # 平滑 + 限幅
#         stable_lambda = max(0.05, min(0.5, measured_lambda))
#         stable_lambda = alpha_ema * prev_lambda2[0] + (1 - alpha_ema) * stable_lambda
#         prev_lambda2[0] = stable_lambda

#         if not math.isfinite(stable_lambda):
#             stable_lambda = 0.3
#         return stable_lambda
#     except Exception as e:
#         print(f"get_lambda2 fallback: {e}")
#         return 0.3

def get_lambda2(prev_lambda2=[1.0], alpha_ema=0.2):
    """
    λ₂: 基于 GPU 利用率的样本放置 / 通信损失权重
    目标区间：(0.5, 1.5)，中心值 ≈ 1.0
    
    修改后的逻辑：
    1. 计算旧值（measured_lambda）
    2. 存储旧值到全局历史缓冲区
    3. 计算前几次旧值的平均值
    4. 新值 = 旧值 / 平均值（得到相对比值，在1左右浮动）
    5. 新值限制在 [0.5, 1.5]
    """
    try:
        import pynvml
        pynvml.nvmlInit()

        current_gpu = torch.cuda.current_device()
        handle = pynvml.nvmlDeviceGetHandleByIndex(current_gpu)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu  # 0~100

        pynvml.nvmlShutdown()

        # ---- 1. 映射到 [0.5, 1.5] 计算旧值 ----
        norm = util / 100.0
        old_lambda = 0.5 + norm * 1.0  # 旧值（原来的 measured_lambda）
        old_lambda = max(0.5, min(1.5, old_lambda))  # 限幅
        
        # ---- 2. 将旧值存储到全局历史缓冲区 ----
        lambda2_history.add(old_lambda)
        
        # ---- 3. 获取前几次旧值的平均值 ----
        history_average = lambda2_history.get_average()
        
        # ---- 4. 计算新值：旧值与平均值的比 ----
        # 比值会在 1 左右浮动（当旧值==平均值时，比值==1）
        if history_average > 1e-6:  # 避免除以0
            new_lambda = 1 + (old_lambda / history_average - 1) * 10
        else:
            new_lambda = 1.0
        
        # ---- 5. 新值限制在 [0.5, 1.5] ----
        new_lambda = max(0.5, min(1.5, new_lambda))
        
        if not math.isfinite(new_lambda):
            return 1.0

        return new_lambda

    except Exception as e:
        print(f"get_lambda2 fallback: {e}")
        return 1.0


import concurrent.futures
# 全局线程池（可复用）
_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

def top1gating(logits: Tensor,
               capacity_factor: float,
               min_capacity: int,
               used_token: Tensor = None,
               noisy_gate_policy: Optional[str] = None,
               drop_tokens: bool = True,
               use_rts: bool = True,
               ep_group: Union[torch.distributed.ProcessGroup, None] = None,
               use_tutel: bool = False) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Implements Top1Gating on logits."""
    print("THIS IS TOPK GATING WITH K=",1)
    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
    # 异步预取 lambda 参数（提前启动）
    future_lambda1 = _executor.submit(get_lambda1)
    future_lambda2 = _executor.submit(get_lambda2)
    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

    if noisy_gate_policy == 'RSample':
        logits_w_noise = logits + gumbel_rsample(logits.shape, device=logits.device)
    # everything is in fp32 in this function

    gates = F.softmax(logits, dim=1)
    capacity = _capacity(gates, torch.tensor(capacity_factor), torch.tensor(min_capacity))

    # Create a mask for 1st's expert per token
    # noisy gating
    indices1_s = torch.argmax(logits_w_noise if noisy_gate_policy == 'RSample' else gates, dim=1)
    num_experts = int(gates.shape[1])
    mask1 = F.one_hot(indices1_s, num_classes=num_experts)

    # mask only used tokens
    if used_token is not None:
        mask1 = einsum("s,se->se", used_token, mask1)

    # gating decisions
    exp_counts = torch.sum(mask1, dim=0).detach().to(logits.device)

    # if we don't want to drop any tokens
    if not drop_tokens:
        new_capacity = torch.max(exp_counts).to(logits.device)
        # Communicate across expert processes to pick the maximum capacity.
        if ep_group is not None:
            dist.all_reduce(new_capacity, op=dist.ReduceOp.MAX, group=ep_group)
        if groups._get_expert_model_parallel_world_size() == 1:
            # If the non-expert is tensor-parallel, we need to pad the capacity to 'tp'.
            # This is since we are going to activate drop_tokens() to drop duplicate tokens.
            tp = 1 if groups.mpu is None else bwc_tensor_model_parallel_world_size(mpu=groups.mpu)
            new_capacity = torch.ceil(new_capacity / tp).mul(tp).to(new_capacity.dtype)
        # Make sure the capacity value does not exceed the number of tokens.
        capacity = min(new_capacity, torch.tensor(mask1.size(0)).to(new_capacity.device))

    # Compute l_aux
    me = torch.mean(gates, dim=0)
    ce = torch.mean(mask1.float(), dim=0)
    l_aux = torch.sum(me * ce) * num_experts

    # Random Token Selection
    if use_rts:
        uniform = exp_selection_uniform_map.get(logits.device)
        if uniform is None:
            uniform = torch.distributions.uniform.Uniform(low=torch.tensor(0.0, device=logits.device),
                                                          high=torch.tensor(1.0, device=logits.device)).rsample
            exp_selection_uniform_map[logits.device] = uniform

        mask1_rand = mask1 * uniform(mask1.shape)
    else:
        mask1_rand = mask1

    assert logits.shape[
        0] >= min_capacity, "No. of tokens (batch-size) should be greater than min_capacity. Either set min_capacity to 0 or increase your batch size."

    # print("mask1_rand shape---->",mask1_rand.shape,"capacity--->",capacity)
    top_idx = _top_idx(mask1_rand, capacity)

    new_mask1 = mask1 * torch.zeros_like(mask1).scatter_(0, top_idx, 1)
    mask1 = new_mask1

    if use_tutel:
        # Tutel doesn't support index values masked with zero
        # so we need to replace masked indices with -1
        indices_mask = mask1.sum(dim=1) * num_experts - 1
        indices1_s = torch.min(indices1_s, indices_mask)

    # Compute locations in capacity buffer
    if use_tutel:
        locations1 = tutel_moe.fast_cumsum_sub_one(mask1)
    else:
        locations1 = torch.cumsum(mask1, dim=0) - 1

    if use_tutel:
        gates1_s = (gates * mask1).sum(dim=1)
        locations1_s = torch.sum(locations1 * mask1, dim=1)
        return l_aux, capacity, num_experts, [
            indices1_s,
        ], [
            locations1_s,
        ], [
            gates1_s,
        ], exp_counts

    # Store the capacity location for each token
    locations1_s = torch.sum(locations1 * mask1, dim=1)

    # Normalize gate probabilities
    mask1_float = mask1.float()
    gates = gates * mask1_float

    locations1_sc = _one_hot_to_float(locations1_s, capacity)
    combine_weights = einsum("se,sc->sec", gates, locations1_sc)

    dispatch_mask = combine_weights.bool()

    # 放置损失实现
    world_size = torch.cuda.device_count()
    experts_per_gpu = num_experts // world_size
    current_gpu = torch.cuda.current_device()

    # 对每个 token 的 top-1 expert 进行映射，得到其目标 expert 和目标 GPU
    # top1_expert = top_idx[:, 0]
    top1_expert = mask1.argmax(dim=1)
    # print("top1_expert----->",top1_expert.shape)
    target_gpu = top1_expert // experts_per_gpu  # expert → gpu 映射

    # 判断是否跨 GPU
    cross_gpu_mask = (target_gpu != current_gpu).float()

    global cross_gpu_tokens
    cross_gpu_tokens = cross_gpu_mask.sum()

    placement_loss = cross_gpu_mask.mean()  # 跨GPU的平均比例
    placement_loss = torch.nan_to_num(placement_loss, nan=0.0, posinf=1.0, neginf=0.0)
    placement_loss = placement_loss / (placement_loss.detach().abs().mean() + 1e-6)

    # 在需要时才等待 lambda 结果
    lamda1 = future_lambda1.result()
    lamda2 = future_lambda2.result()

    # 最终组合损失
    l_aux = lamda1 * l_aux + lamda2 * placement_loss

    # print("l_aux and placement_loss---->",l_aux, placement_loss,"lamda1---->",lamda1,"lamda2--->",lamda2)

    return l_aux, combine_weights, dispatch_mask, exp_counts


def top2gating(logits: Tensor,
               capacity_factor: float,
               min_capacity: int,
               drop_tokens: bool = True,
               ep_group: Union[torch.distributed.ProcessGroup, None] = None,
               top2_2nd_expert_sampling: bool = True) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Implements Top2Gating on logits."""
    # everything is in fp32 in this function
    gates = F.softmax(logits, dim=1)

    # Create a mask for 1st's expert per token
    indices1_s = torch.argmax(gates, dim=1)
    num_experts = int(gates.shape[1])
    mask1 = F.one_hot(indices1_s, num_classes=num_experts)

    if top2_2nd_expert_sampling:
        # Create a mask for 2nd's expert per token using Gumbel-max trick
        # https://timvieira.github.io/blog/post/2014/07/31/gumbel-max-trick/
        logits += gumbel_rsample(logits.shape, device=logits.device)

    # Replace top-expert with min value
    logits_except1 = logits.masked_fill(mask1.bool(), float("-inf"))
    indices2_s = torch.argmax(logits_except1, dim=1)
    mask2 = F.one_hot(indices2_s, num_classes=num_experts)

    # Compute locations in capacity buffer
    locations1 = torch.cumsum(mask1, dim=0) - 1
    locations2 = torch.cumsum(mask2, dim=0) - 1
    # Update 2nd's location by accounting for locations of 1st
    locations2 += torch.sum(mask1, dim=0, keepdim=True)

    # Compute l_aux
    me = torch.mean(gates, dim=0)
    ce = torch.mean(mask1.float(), dim=0)
    l_aux = torch.mean(me * ce) * num_experts * num_experts

    # gating decisions
    exp_counts = torch.sum(mask1 + mask2, dim=0).detach().to(logits.device)

    if drop_tokens:
        # Calculate configured capacity and remove locations outside capacity from mask
        capacity = _capacity(gates, torch.tensor(capacity_factor * 2), torch.tensor(min_capacity))
        mask1 *= torch.lt(locations1, capacity)
        mask2 *= torch.lt(locations2, capacity)
    else:
        # Do not drop tokens - set capacity according to current expert assignments
        new_capacity = torch.max(exp_counts)
        if ep_group is not None:
            dist.all_reduce(new_capacity, op=dist.ReduceOp.MAX, group=ep_group)
        if groups._get_expert_model_parallel_world_size() == 1:
            # If the non-expert is tensor-parallel, we need to pad the capacity to 'tp'.
            # This is since we are going to activate drop_tokens() to drop duplicate tokens.
            tp = 1 if groups.mpu is None else bwc_tensor_model_parallel_world_size(mpu=groups.mpu)
            new_capacity = torch.ceil(new_capacity / tp).mul(tp).to(new_capacity.dtype)
        capacity = new_capacity

    # Store the capacity location for each token
    locations1_s = torch.sum(locations1 * mask1, dim=1)
    locations2_s = torch.sum(locations2 * mask2, dim=1)

    # Normalize gate probabilities
    mask1_float = mask1.float()
    mask2_float = mask2.float()
    gates1_s = einsum("se,se->s", gates, mask1_float)
    gates2_s = einsum("se,se->s", gates, mask2_float)
    denom_s = gates1_s + gates2_s
    # Avoid divide-by-zero
    denom_s = torch.clamp(denom_s, min=torch.finfo(denom_s.dtype).eps)
    gates1_s /= denom_s
    gates2_s /= denom_s

    # Calculate combine_weights and dispatch_mask
    gates1 = einsum("s,se->se", gates1_s, mask1_float)
    gates2 = einsum("s,se->se", gates2_s, mask2_float)
    locations1_sc = _one_hot_to_float(locations1_s, capacity)
    locations2_sc = _one_hot_to_float(locations2_s, capacity)
    combine1_sec = einsum("se,sc->sec", gates1, locations1_sc)
    combine2_sec = einsum("se,sc->sec", gates2, locations2_sc)
    combine_weights = combine1_sec + combine2_sec
    dispatch_mask = combine_weights.bool()

    return l_aux, combine_weights, dispatch_mask, exp_counts


def topkgating(
    pred_logits: Tensor,
    logits: Tensor,
    k: int,
    capacity_factor: float,
    min_capacity: int,
    drop_tokens: bool = True,
    ep_group: Union[torch.distributed.ProcessGroup, None] = None,
    drop_policy: str = "probs",
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Implements TopKGating on logits."""

        # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
    # 异步预取 lambda 参数（提前启动）
    # future_lambda1 = _executor.submit(get_lambda1)
    # future_lambda2 = _executor.submit(get_lambda2)
    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

    # everything is in fp32 in this function
    # get topk gates
    top_gate, top_idx = torch.topk(logits, k=k, dim=1)
    # gating decisions
    gates = F.softmax(logits, dim=1)
    num_experts = int(gates.shape[1])

    # get topk mask
    topk_masked_gates = torch.zeros_like(logits).scatter(1, top_idx, top_gate)

    mask = torch.zeros_like(gates, dtype=torch.bool).scatter_(1, top_idx, 1)

    exp_counts = torch.sum(mask, dim=0).detach().to(logits.device)

    # Compute l_aux
    me = torch.mean(gates, dim=0)
    ce = torch.mean(mask.float(), dim=0)
    l_aux = torch.mean(me * ce) * num_experts * num_experts / k
    locations = None
    if drop_tokens:
        # Calculate configured capacity and remove locations outside capacity from mask
        capacity = _capacity(gates, torch.tensor(capacity_factor * k), torch.tensor(min_capacity))
        # update mask and locations by capacity

        if drop_policy == 'probs':
            capacity_probs, capacity_indices = torch.topk(topk_masked_gates, k=capacity, dim=0, sorted=False)
            capacity_mask = torch.zeros_like(logits).scatter(0, capacity_indices, 1)
            mask = torch.logical_and(mask, capacity_mask)
            locations = torch.cumsum(mask, dim=0) - 1

        elif drop_policy == "position":
            locations = torch.cumsum(mask, dim=0) - 1
            mask *= torch.lt(locations, capacity)
        else:
            raise ValueError(f"Invalid drop_policy: {drop_policy}")

    else:
        # Do not drop tokens - set capacity according to current expert assignments
        new_capacity = torch.max(exp_counts)
        if ep_group is not None:
            dist.all_reduce(new_capacity, op=dist.ReduceOp.MAX, group=ep_group)
        if groups._get_expert_model_parallel_world_size() == 1:
            # If the non-expert is tensor-parallel, we need to pad the capacity to 'tp'.
            # This is since we are going to activate drop_tokens() to drop duplicate tokens.
            tp = 1 if groups.mpu is None else bwc_tensor_model_parallel_world_size(mpu=groups.mpu)
            new_capacity = torch.ceil(new_capacity / tp).mul(tp).to(new_capacity.dtype)
        capacity = new_capacity
        locations = torch.cumsum(mask, dim=0) - 1

    # normalize gates
    gates_masked = gates * mask
    gates_s = torch.sum(gates_masked, dim=-1, keepdim=True)
    denom_s = torch.clamp(gates_s, min=torch.finfo(gates_masked.dtype).eps)
    gates_masked = gates_masked / denom_s

    if locations is None:
        raise ValueError(f"Locations is not set: {locations}")
    # dispatch_mask
    locations_sc = _one_hot_to_float((locations * mask), capacity)

    combine_weights = torch.einsum("se,sec->sec", gates_masked, locations_sc)

    dispatch_mask = combine_weights.bool()


    # >>> 放置损失计算
    num_gpus = torch.cuda.device_count() 
    # experts_per_gpu = num_experts // num_gpus 
    # expert_gpus = torch.arange(num_experts, device=mask.device) // experts_per_gpu
    # has_cross_gpu_expert = (mask & (expert_gpus != torch.cuda.current_device()).view(1, -1)).any(dim=1)
    # cross_gpu_token_count = has_cross_gpu_expert.sum().float()
    # global cross_gpu_tokens
    # cross_gpu_tokens = int(cross_gpu_token_count.item())

    

    GlobalPlacementBuffer.collected_masks.append(mask.detach())
    placement_loss = 0
    if GlobalPlacementBuffer.need_compute() and pred_logits != None:
        placement_loss = compute_n_layer_placement_loss(pred_logits, num_experts, num_gpus, mask.device)
        # if dist.get_rank() == 0:
        #     print("comput")
        GlobalPlacementBuffer.mask_start_idx += GlobalPlacementBuffer.window_n
    # if dist.get_rank() == 0 :
    #         print(f"[{GlobalPlacementBuffer.layers_counter%12}]l_aux requires_grad: {l_aux.requires_grad}")  # 若 mask 依赖模型参数，需为 True
    #         print(f"[{GlobalPlacementBuffer.layers_counter%12}]l_aux grad_fn: {l_aux.grad_fn}")  # 若 mask 依赖模型参数，需非 None
    # if dist.get_rank() == 0:
    #     print("logits",len(GlobalPlacementBuffer.collected_pred_logits))
    #     print("maskidx",GlobalPlacementBuffer.mask_start_idx)
    #     print("mask",len(GlobalPlacementBuffer.collected_masks))

    # 统计token分配
    # rank = dist.get_rank() if dist.is_initialized() else 0
    # token_count_per_expert = mask.sum(dim=0)
    # for expert_id, count in enumerate(token_count_per_expert.tolist()):
    #     print(f"[Rank {rank}] Expert {expert_id}: {count} tokens")

    # >>> 等待 λ₁/λ₂ 并组合最终 l_aux
    # lamda1 = future_lambda1.result()
    # lamda2 = future_lambda2.result()
    # l_aux = lamda1 * l_aux + lamda2 * placement_loss * 10
    # l_aux = l_aux + placement_loss

    # global log_interval
    # if dist.get_rank() == 0 and GlobalPlacementBuffer.layers_counter%log_interval < 12:
        # print(f"lambda1: {lamda1}")
        # print(f"lambda2: {lamda2}")
        # print(f"balance_loss: {balance_loss}")
        # print(f"placement_loss: {placement_loss}")

    return l_aux, placement_loss, combine_weights, dispatch_mask, exp_counts



class TopKGate(Module):
    """Gate module which implements Top2Gating as described in Gshard_.
    ::

        gate = TopKGate(model_dim, num_experts)
        l_aux, combine_weights, dispatch_mask = gate(input)

    .. Gshard_: https://arxiv.org/pdf/2006.16668.pdf

    Args:
        model_dim (int):
            size of model embedding dimension
        num_experts (int):
            number of experts in model
    """

    wg: torch.nn.Linear

    def __init__(self,
                 model_dim: int,
                 num_experts: int,
                 k: int = 3,
                 capacity_factor: float = 1.0,
                 eval_capacity_factor: float = 1.0,
                 min_capacity: int = 8,
                 noisy_gate_policy: Optional[str] = None,
                 drop_tokens: bool = True,
                 use_rts: bool = True,
                 ep_group: Union[torch.distributed.ProcessGroup, None] = None,
                 top2_2nd_expert_sampling: bool = True) -> None:
        super().__init__()

        self.wg = torch.nn.Linear(model_dim, num_experts, bias=False)
        self.ep_group = ep_group
        self.k = k
        self.capacity_factor = capacity_factor
        self.eval_capacity_factor = eval_capacity_factor
        self.min_capacity = min_capacity
        self.noisy_gate_policy = noisy_gate_policy
        self.timers = SynchronizedWallClockTimer()
        self.wall_clock_breakdown = False
        self.gate_time = 0.0
        self.drop_tokens = drop_tokens
        self.use_rts = use_rts
        self.top2_2nd_expert_sampling = top2_2nd_expert_sampling

    def _set_ep_group(self, ep_group):
        assert self.ep_group is None, 'Attempting to override an existing ep_group'
        self.ep_group = ep_group

    def forward(self,
                pred_logits: Tensor,
                input: torch.Tensor,
                used_token: torch.Tensor = None,
                use_tutel: bool = False) -> Tuple[Tensor, Tensor, Tensor]:  # type: ignore

        if self.wall_clock_breakdown:
            self.timers(TOPK_GATE_TIMER).start()

        input_fp32 = input.float()

        # input jittering
        if self.noisy_gate_policy == 'Jitter' and self.training:
            input_fp32 = multiplicative_jitter(input_fp32, device=input.device)
        
        logits = torch.nn.functional.linear(input_fp32, weight=self.wg.weight.float(), bias=None)
        # if dist.get_rank() == 0:
        #     print(f"logits requires_grad: {logits.requires_grad}")  # 必须为 True
        #     print(f"logits grad_fn: {logits.grad_fn}")  # 必须非 None（如 LinearBackward0、AddBackward0）

        if self.k == 1:
            gate_output = top1gating(logits, self.capacity_factor if self.training else self.eval_capacity_factor,
                                     self.min_capacity, used_token, self.noisy_gate_policy if self.training else None,
                                     self.drop_tokens, self.use_rts, self.ep_group, use_tutel)

        elif self.k == 2:
            gate_output = top2gating(logits, self.capacity_factor if self.training else self.eval_capacity_factor,
                                     self.min_capacity, self.drop_tokens, self.ep_group, self.top2_2nd_expert_sampling)
        else:
            gate_output = topkgating(pred_logits, logits, self.k,
                                     self.capacity_factor if self.training else self.eval_capacity_factor,
                                     self.min_capacity, self.drop_tokens, self.ep_group)

        if self.wall_clock_breakdown:
            self.timers(TOPK_GATE_TIMER).stop()
            self.gate_time = self.timers(TOPK_GATE_TIMER).elapsed(reset=False)

        return gate_output


class MOELayer(Base):
    """MOELayer module which implements MixtureOfExperts as described in Gshard_.
    ::

        gate = TopKGate(model_dim, num_experts)
        moe = MOELayer(gate, expert)
        output = moe(input)
        l_aux = moe.l_aux

    .. Gshard_: https://arxiv.org/pdf/2006.16668.pdf

    Args:
        gate (torch.nn.Module):
            gate network
        expert (torch.nn.Module):
            expert network
    """

    def __init__(self,
                 gate: Module,
                 experts: Module,
                 ep_group_name,
                 ep_size,
                 num_local_experts: int,
                 use_tutel: bool = False) -> None:
        super().__init__()
        self.gate = gate
        self.experts = experts
        self.ep_group = None
        self.ep_size = ep_size
        self.ep_group_name = ep_group_name
        self.num_local_experts = num_local_experts
        self.time_falltoall = 0.0
        self.time_salltoall = 0.0
        self.time_moe = 0.0
        self.timers = SynchronizedWallClockTimer()
        self.wall_clock_breakdown = False

        self.use_tutel = use_tutel and TUTEL_INSTALLED and gate.k == 1

        if self.use_tutel:
            logger.info('Using Tutel optimizations.')
        elif use_tutel and not TUTEL_INSTALLED:
            logger.warning("Tutel optimization requested but not installed. "
                           "Proceeding without Tutel.")
        elif use_tutel and TUTEL_INSTALLED and gate.k != 1:
            logger.warning("To enable Tutel optimization, use top-1 instead of top-2 gate. "
                           "Proceeding without Tutel.")
        
        # 新增：双GPU点对点传输所需配置
        self.ep_size = dist.get_world_size(group=self.ep_group)
        assert self.ep_size == 2, "当前优化仅支持双GPU场景"
        self.local_rank = dist.get_rank(group=self.ep_group)  # 当前GPU ID（0或1）
        self.E_total = self.ep_size * self.num_local_experts  # 总专家数
        # 构建专家→GPU归属映射
        self.expert_to_gpu = {}
        for gpu_id in range(self.ep_size):
            for e_local in range(self.num_local_experts):
                expert_id = gpu_id * self.num_local_experts + e_local
                self.expert_to_gpu[expert_id] = gpu_id
            

    def _set_ep_group(self, ep_group):
        self.ep_group = ep_group
        self.gate._set_ep_group(ep_group)

    def forward(self, transtumple, *input: Tensor, **kwargs: Any) -> Tensor:

        global cross_gpu_tokens, log_interval

        # if self.wall_clock_breakdown:
        # if True:
        #     self.timers(MOE_TIMER).start()

        # adding
        # 计时 NCCL send/recv wait
        # self.timers("NCCL_WAIT_TIMER").start()

        send_work, recv_work, pred_logits = transtumple
        # flag = False
        if recv_work !=None and send_work != None:
            recv_work.wait()
            send_work.wait()
            # flag = True
        # if shape != None and dtype != None:
        #     input0, pred_logits = split_tensors(input[0], shape, dtype)
        # else:
        #     input0 = input[0]
        #     pred_logits = None

        # self.timers("NCCL_WAIT_TIMER").stop()
        # self.time_nccl_wait = self.timers("NCCL_WAIT_TIMER").elapsed(reset=False)
        # if torch.distributed.get_rank() == 0:
        #     print(f"[Timer] NCCL wait time: {self.time_nccl_wait:.3f} ms")

        # Implement Algorithm 2 from GShard paper.
        d_model = input[0].shape[-1]

        # Initial implementation -> Reshape into S tokens by dropping sequence dimension.
        # Reshape into G groups so that each group can distribute tokens equally
        # group_size = kwargs['group_size'] if 'group_size' in kwargs.keys() else 1
        reshaped_input = input[0].reshape(-1, d_model)

        # self.timers("TUTEL_DISPATCH_TIMER").start()

        if self.use_tutel:
            # self.l_aux, C, E, indices_, locations_, gates_, self.exp_counts = self.gate(reshaped_input, input[1], True)
            self.l_aux, placement_loss, C, E, indices_, locations_, gates_, self.exp_counts = self.gate(reshaped_input, input[1], True)
            S, M = reshaped_input.size(0), reshaped_input.size(1)

            if not hasattr(self, '_tutel_dispatcher'):
                self._tutel_dispatcher = tutel_moe.fast_dispatcher(E, C, M, dispatch_dtype=reshaped_input.dtype)
            self._tutel_dispatcher.update(indices_, locations_, gates_, capacity=C)
            dispatched_input = self._tutel_dispatcher.encode(reshaped_input)
        else:
            # adding
            # 认为接近 0 的元素
            # is_zero = torch.abs(reshaped_input) <= 0.0
            # zero_ratio = is_zero.sum().item() / reshaped_input.numel()
            # if zero_ratio >= 0.95:
            #     # 生成随机张量（保持 dtype / device）
            #     reshaped_input = torch.randn_like(reshaped_input)
            #     # 极端安全：确保不是全 0
            #     if torch.all(reshaped_input == 0):
            #         reshaped_input.view(-1)[0] = 1.0

            # self.l_aux, combine_weights, dispatch_mask, self.exp_counts = self.gate(pred_logits, reshaped_input, input[1])
            self.l_aux, placement_loss, combine_weights, dispatch_mask, self.exp_counts = self.gate(pred_logits, reshaped_input, input[1])
            dispatched_input = einsum("sec,sm->ecm", dispatch_mask.type_as(input[0]), reshaped_input)

        tensor_model_world_size = bwc_tensor_model_parallel_world_size(groups.mpu)
        if tensor_model_world_size > 1:
            # If the non-expert is tensor-parallel,
            # Whether expert is tensor-parallel or not , it will create
            # duplicate tokens on the tensor-parallel ranks.
            # drop duplicate tokens also doubles up as a communication
            # optimization as we are reducing the all-to-all communication volume.
            # 1: for not tensor-parallel expert,drop duplicate tokens to ensure
            # both correctness and reduce all-to-all communication.
            # 2: for tensor-parallel expert,drop duplicate tokens to reduce all-to-all
            # communication volume,before expert execution, it is necessary to perform
            # an allgather to ensure correctness,
            dispatched_input = drop_tokens(dispatched_input, dim=1)

        # -------------------------------------------------------------------------
        # 点对点传输：将token发给对应专家（双GPU优化，取消Padding）
        # -------------------------------------------------------------------------
        future_lambda2 = _executor.submit(get_lambda2)
        future_lambda1 = _executor.submit(get_lambda1)

        C = dispatched_input.shape[1]  # 原有固定容量C
        M = d_model
        dispatched_input = _P2PAllToAll.apply(
            self.ep_group,
            dispatched_input,          # (E_total, C, M)
            dispatch_mask,             # 新增：传入原始路由掩码
            self.local_rank,           # 当前GPU ID
            self.num_local_experts,    # 本地专家数
            self.expert_to_gpu,        # 专家→GPU映射
            C, M, self.E_total         # 容量、特征维度、总专家数
        )

        # 兼容原有 (G, e_local, C, M) 输入格式（G=2，当前GPU占1份）
        dispatched_input = dispatched_input.unsqueeze(0)  # 输出：(1, e_local, C, M)

        expert_output = self.experts(dispatched_input)

        if tensor_model_world_size > 1 and groups._get_expert_model_parallel_world_size() > 1:
            # if both expert and non-expert are tensor-parallel
            # the dropped duplicate tokens need to be gathered on each
            # tensor parallel rank again to ensure correctness
            dispatched_input = gather_tokens(dispatched_input, dim=1)

        if tensor_model_world_size > 1 and groups._get_expert_model_parallel_world_size() > 1:
            # if both expert and non-expert are tensor-parallel
            # drop duplicate tokens to ensure both correctness
            # and reduce all-to-all communication.
            expert_output = drop_tokens(expert_output, dim=1)

        # -------------------------------------------------------------------------
        # 7. 点对点回传：将计算结果返回原GPU（双GPU优化，修复维度不匹配）
        # -------------------------------------------------------------------------
        # 1. 提取本地专家计算结果（shape: (e_local, C, M)）
        local_expert_output = expert_output.squeeze(0) 
        C = local_expert_output.shape[1]
        M = local_expert_output.shape[2]

        local_output_total = _local_to_total_expert(
            local_expert_output,
            gpu_id=self.local_rank,  # 当前GPU的ID
            num_local_experts=self.num_local_experts,
            E_total=self.E_total
        )

        # 3. 准备发送给对方的结果（本地专家中属于对方GPU的专家计算结果）
        send_expert_total = _local_to_total_expert(
            local_expert_output,
            gpu_id=self.local_rank,
            num_local_experts=self.num_local_experts,
            E_total=self.E_total
        )

        # 4. 点对点回传：接收对方GPU发送的、属于当前GPU本地专家的结果（shape: (e_local, C, M)）
        recv_expert_output = _P2PAllToAll.apply(
            self.ep_group,
            send_expert_total,         # (E_total, C, M)
            dispatch_mask,             # 新增：传入原始路由掩码
            self.local_rank,           # 当前GPU ID
            self.num_local_experts,    # 本地专家数
            self.expert_to_gpu,        # 专家→GPU映射
            C, M, self.E_total         # 容量、特征维度、总专家数
        )

        lamda2 = future_lambda2.result()
        lamda1 = future_lambda1.result()
        if dist.get_rank() == 0 and GlobalPlacementBuffer.layers_counter%log_interval < 12:
            print(f"lambda1: {lamda1}")
            print(f"lambda2: {lamda2}")
            print(f"placement_loss: {placement_loss}")
            print(f"balance_loss: {self.l_aux}")
        self.l_aux = lamda1 * self.l_aux + lamda2 * placement_loss

        # 5. 接收的结果 → 总专家格式（填充对方GPU的专家位置，其余为0）
        other_gpu_id = 1 - self.local_rank
        recv_output_total = _local_to_total_expert(
            recv_expert_output,
            gpu_id=other_gpu_id,  # 对方GPU的ID
            num_local_experts=self.num_local_experts,
            E_total=self.E_total
        )

        # 6. 合并本地+接收的结果 → (E_total, C, M)（与原始代码shape完全一致）
        # 注：两个张量的专家位置不重叠（本地→当前GPU专家，接收→对方GPU专家），相加即合并
        expert_output = local_output_total + recv_output_total

        if tensor_model_world_size > 1:
            # the dropped duplicate tokens need to be gathered on each
            # tensor parallel rank again for the tensor-parallel
            # non-expert of the next layer.
            expert_output = gather_tokens(expert_output, dim=1)

        if self.use_tutel:
            combined_output = self._tutel_dispatcher.decode(expert_output.view(E * C, M))
        else:
            combined_output = einsum("sec,ecm->sm", combine_weights.type_as(input[0]), expert_output)

        a = combined_output.reshape(input[0].shape)

        if GlobalPlacementBuffer.layers_counter%log_interval < 12 and self.local_rank == 0:
            print("-" * 80)
            
        GlobalPlacementBuffer.layers_counter += 1

        return a

cross_gpu_tokens = 0
log_interval = 480

class GlobalPlacementBuffer:
    # 全局计数器
    layers_counter = 0

    collected_masks = []      # 每个元素 shape=[S,E]
    collected_pred_logits = []   # pred_logits

    mask_start_idx: Optional[int] = 0  # 参与计算的 masks 起始层索引

    # 用户设置的 n 层
    window_n = 3

    @staticmethod
    def reset():
        GlobalPlacementBuffer.collected_masks.clear()
        GlobalPlacementBuffer.collected_pred_logits.clear()
        GlobalPlacementBuffer.mask_start_idx = 0

    @staticmethod
    def need_compute():
        return len(GlobalPlacementBuffer.collected_masks) \
                    - GlobalPlacementBuffer.mask_start_idx >= GlobalPlacementBuffer.window_n

import torch.nn.functional as F
from typing import Optional

def compute_n_layer_placement_loss(pred_logits, num_experts, num_gpus, device):
    """
    使用 GlobalPlacementBuffer 中存储的 n 层数据，计算最终的 placement loss。
    """

    masks = GlobalPlacementBuffer.collected_masks[GlobalPlacementBuffer.mask_start_idx:GlobalPlacementBuffer.mask_start_idx+GlobalPlacementBuffer.window_n]     # list of n tensors [S,E]
    # pred_logits = GlobalPlacementBuffer.collected_pred_logits[-1]  # [S,G]
    # if dist.get_rank() == 0:
    #     print("mask_start",GlobalPlacementBuffer.mask_start_idx)
    #     print("logit",len(GlobalPlacementBuffer.collected_pred_logits))

    #     print("=== 梯度追踪检查 ===")
    #     print(f"target_logits requires_grad: {pred_logits.requires_grad}")  # 必须为 True
    #     print(f"target_logits grad_fn: {pred_logits.grad_fn}")  # 必须非 None（如 LinearBackward0、AddBackward0）
    #     print(f"target_masks[0] requires_grad: {masks[0].requires_grad}")  # 若 mask 依赖模型参数，需为 True
    #     print(f"target_masks[0] grad_fn: {masks[0].grad_fn}")  # 若 mask 依赖模型参数，需非 None

    # 1) 堆叠到 [n, S, E]
    masks_tensor = torch.stack(masks, dim=0).float()   # [n, S, E]

    # 2) 跨层求和 → [S, E] 每个 token 在 n 层进入某 expert 的次数
    expert_counts = masks_tensor.sum(dim=0)            # [S, E]

    # 3) experts → gpu 一样需要映射
    experts_per_gpu = num_experts // num_gpus
    expert_gpu_ids = (torch.arange(num_experts, device=device) // experts_per_gpu).clamp(max=num_gpus-1)
    expert_to_gpu = F.one_hot(expert_gpu_ids, num_classes=num_gpus).float()  # [E, G]

    # 4) token-level GPU counts = expert_counts * expert_to_gpu
    #   expert_counts: [S,E], expert_to_gpu: [E,G]
    token_gpu_counts = expert_counts @ expert_to_gpu   # [S, G]

    # 5) 得到最终标签
    token_gpu_labels = torch.argmax(token_gpu_counts, dim=1)  # [S]

    # 6) zero case
    zero_tokens = token_gpu_counts.sum(dim=1) == 0
    token_gpu_labels[zero_tokens] = -100

    # 7) 使用已有函数 compute_placement_loss
    loss = F.cross_entropy(pred_logits, token_gpu_labels, ignore_index=-100)

    return loss

def compute_placement_loss(
    pred_logits: torch.Tensor,     # [S, G] 每个 token 的预测 logits
    mask: torch.Tensor,            # [S, E] bool，topk+capacity 后得到的最终 mask
    num_experts: int,
    num_gpus: int,
    ignore_index: int = -100,
    device: Optional[torch.device] = None,
    reduction: str = "mean"
) -> torch.Tensor:
    """
    token-level placement loss
    """
    if device is None:
        device = pred_logits.device

    S, E = mask.shape
    S_pred, G = pred_logits.shape
    assert S == S_pred, f"pred_logits S={S_pred} != mask S={S}"
    assert G == num_gpus
    assert E == num_experts

    # 1) 构造 expert -> gpu 映射 [E, G] one-hot
    experts_per_gpu = num_experts // num_gpus
    expert_gpu_ids = (torch.arange(num_experts, device=device) // experts_per_gpu).clamp(max=num_gpus-1)
    expert_to_gpu = F.one_hot(expert_gpu_ids, num_classes=num_gpus).float().to(device)  # [E, G]

    # 2) mask -> token-level gpu counts [S, G]
    token_gpu_counts = mask.float().to(device) @ expert_to_gpu  # [S, G]

    # 3) 得到 token-level label: argmax
    token_gpu_labels = torch.argmax(token_gpu_counts, dim=1)  # [S]

    # 4) 如果某个 token 全部为 0（被 drop），设为 ignore_index
    zero_tokens = token_gpu_counts.sum(dim=1) == 0
    token_gpu_labels[zero_tokens] = ignore_index

    # 5) 计算 token-level cross-entropy
    placement_loss = F.cross_entropy(pred_logits, token_gpu_labels, ignore_index=ignore_index, reduction=reduction)

    return placement_loss

def split_tensors(merged_tensor, shape_info, dtype_info):
    """
    根据形状信息将合并后的张量还原为原始的两个张量
    
    参数:
        merged_tensor: 合并后的张量
        shape_info: 由merge_tensors返回的形状信息元组 (shape1, shape2)
    
    返回:
        tensor1: 还原后的第一个张量
        tensor2: 还原后的第二个张量（保持原始顺序）
    """
    shape1, shape2 = shape_info
    dtype1, dtype2 = dtype_info
    
    # 计算两个原始张量的元素数量
    num_elements1 = torch.prod(torch.tensor(shape1)).item()
    num_elements2 = torch.prod(torch.tensor(shape2)).item()
    
    # 分割展平的张量
    flat1 = merged_tensor[:num_elements1]
    flat2 = merged_tensor[num_elements1:num_elements1+num_elements2]
    
    # 恢复原始形状
    tensor1 = flat1.view(shape1).to(dtype1)
    tensor2 = flat2.view(shape2).to(dtype2)
    
    return tensor1, tensor2


# new all2all tools ------------------------------------

class _P2PAllToAll(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: Any,
        group: dist.ProcessGroup,
        input_tensor: torch.Tensor,
        dispatch_mask: torch.Tensor,  # 新增：传入dispatch_mask
        local_gpu_id: int,
        num_local_experts: int,
        expert_to_gpu: Dict[int, int],
        C: int,
        M: int,
        E_total: int
    ) -> torch.Tensor:
        # 存储反向传播所需信息（新增dispatch_mask）
        ctx.group = group
        ctx.dispatch_mask = dispatch_mask
        ctx.local_gpu_id = local_gpu_id
        ctx.num_local_experts = num_local_experts
        ctx.expert_to_gpu = expert_to_gpu
        ctx.C = C
        ctx.M = M
        ctx.E_total = E_total

        # 步骤2-4：筛选拼接token、交换元信息、P2P传输（调用修复后的函数）
        send_tokens, send_meta = _prepare_send_data(
            input_tensor, dispatch_mask,  # 传入dispatch_mask
            local_gpu_id, num_local_experts, expert_to_gpu
        )
        total_send_len, exp_len_list_send = send_meta
        ctx.exp_len_list_send = exp_len_list_send  # 保存用于反向

        # 交换元信息+传输
        recv_meta = _exchange_meta_info(group, send_meta)
        if dist.get_rank() == 0 and GlobalPlacementBuffer.layers_counter%log_interval < 12:
            print("recv_meta ",recv_meta)
            print("send_meta ",send_meta)
        ctx.recv_meta = recv_meta  # 保存用于反向
        recv_tokens = _p2p_transfer(group, send_tokens, recv_meta)

        # 还原为 (e_local, C, M) 格式
        recovered_ecm = _recover_ecm_format(recv_tokens, recv_meta, num_local_experts, C, M)
        return recovered_ecm

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[None, torch.Tensor, None, None, None, None, None, None, None]:
        # 反向传播逻辑（无需修改，因为梯度回传的是“对方GPU需要的本地专家结果”，与正向对称）
        send_grad = _split_output_for_send(
            grad_output, ctx.exp_len_list_send, ctx.num_local_experts, ctx.C
        )
        send_meta = (send_grad.shape[0], ctx.exp_len_list_send)
        recv_meta = _exchange_meta_info(ctx.group, send_meta)
        recv_grad = _p2p_transfer(ctx.group, send_grad, recv_meta)

        # 还原梯度为总专家格式
        total_recv_len, exp_len_list_recv = recv_meta
        grad_recovered = torch.zeros((ctx.E_total, ctx.C, ctx.M),
                                     device=grad_output.device, dtype=grad_output.dtype)
        target_gpu_id = 1 - ctx.local_gpu_id
        target_expert_ids = [e for e, g in ctx.expert_to_gpu.items() if g == target_gpu_id]
        start_idx = 0
        for idx, e_id in enumerate(target_expert_ids):
            e_len = exp_len_list_recv[idx]
            if e_len > 0:
                # if e_len > ctx.C:
                #     e_len = ctx.C
                end_idx = start_idx + e_len
                grad_recovered[e_id, :e_len, :] = recv_grad[start_idx:end_idx, :]
                start_idx = end_idx

        return (None, grad_recovered, None, None, None, None, None, None, None)

from typing import Tuple, List, Dict, Any

def _prepare_send_data(
    dispatched_input: torch.Tensor,
    dispatch_mask: torch.Tensor,  # 新增：传入原始dispatch_mask，用于计算非本地专家的有效token数
    local_gpu_id: int,
    num_local_experts: int,
    expert_to_gpu: Dict[int, int]
) -> Tuple[torch.Tensor, Tuple[int, List[int]]]:
    """
    修复逻辑：从当前GPU的序列中，提取被路由到对方GPU专家的有效token（核心修正）
    Args:
        dispatch_mask: (s, E_total, C) 原始路由掩码（用于计算所有专家的有效token数）
        其他参数不变
    """
    target_gpu_id = 1 - local_gpu_id  # 对方GPU ID
    E_total = dispatched_input.shape[0]  # 总专家数
    s, _, C = dispatch_mask.shape
    M = dispatched_input.shape[-1]

    # 步骤1：计算所有专家的有效token数（包括本地和非本地，E_total维）
    # 逻辑：dispatch_mask中True的数量 = 该专家的有效token数
    all_experts_token_count = dispatch_mask.bool().sum(dim=(0, 2)).cpu().numpy().tolist()

    # 步骤2：找到对方GPU的所有专家ID（非本地专家，需要传输token给这些专家）
    target_expert_ids = [e for e, g in expert_to_gpu.items() if g == target_gpu_id]
    # if dist.get_rank() == 0:
    #     print(f"[MOE-P2P-Debug] Rank {local_gpu_id} | 对方GPU {target_gpu_id} 的专家ID：{target_expert_ids}")
    #     print(f"[MOE-P2P-Debug] Rank {local_gpu_id} | 各专家有效token数（全局）：{all_experts_token_count}")

    # 步骤3：提取这些非本地专家的有效token（从当前GPU的dispatched_input中）
    send_tokens_list: List[torch.Tensor] = []
    exp_len_list: List[int] = []  # 记录对方每个专家的有效token数（用于接收方还原）

    for e_id in target_expert_ids:
        e_len = all_experts_token_count[e_id]  # 该非本地专家的有效token数（来自当前GPU序列）
        exp_len_list.append(e_len)
        if e_len <= 0:
            continue
        # 关键：直接从dispatched_input提取该专家的有效token（e_id是全局专家ID，对应非本地专家）
        # dispatched_input[e_id, :e_len, :] → 第e_id个专家的前e_len个有效token（来自当前GPU序列）
        valid_tokens = dispatched_input[e_id, :e_len, :].contiguous()
        send_tokens_list.append(valid_tokens)
        # if dist.get_rank() == 0:
        #     print(f"[MOE-P2P-Debug] Rank {local_gpu_id} | 传输给专家{e_id}的token数：{e_len}，shape：{valid_tokens.shape}")

    # 拼接待传输token（空传输时返回空张量）
    if send_tokens_list:
        send_tokens = torch.cat(send_tokens_list, dim=0)
    else:
        send_tokens = torch.empty((0, M), device=dispatched_input.device, dtype=dispatched_input.dtype)

    # 打印传输汇总信息
    total_send_len = send_tokens.shape[0]
    # if dist.get_rank() == 0:
    #     original_send_len = len(target_expert_ids) * C  # 原始all2all的传输量（有Padding）
    #     print(f"[MOE-P2P] Rank {local_gpu_id} → Rank {target_gpu_id} | 传输信息：")
    #     print(f"  - 有效token数：{total_send_len}（无Padding）")
    #     print(f"  - 原始all2all传输量：{original_send_len}（有Padding）")
    #     print(f"  - 传输量优化比例：{(1 - total_send_len/original_send_len)*100:.1f}%" if original_send_len > 0 else "无传输")
    #     print(f"  - 每个目标专家有效token数：{exp_len_list}")
    #     print("-" * 80)

    return send_tokens, (total_send_len, exp_len_list)

def _exchange_meta_info(group: dist.ProcessGroup, send_meta: Tuple[int, List[int]]) -> Tuple[int, List[int]]:
    """双GPU场景下交换元信息（总长度+专家有效长度列表）"""
    world_size = dist.get_world_size(group)
    assert world_size == 2, "仅支持双GPU点对点传输"
    
    meta_list = [None] * world_size
    dist.all_gather_object(meta_list, send_meta, group=group)
    return meta_list[1 - dist.get_rank(group)]  # 取对方的元信息

def _p2p_transfer(
    group: dist.ProcessGroup,
    send_tokens: torch.Tensor,
    recv_meta: Tuple[int, List[int]]
) -> torch.Tensor:
    """非阻塞点对点传输token（修复空传输返回None的问题）"""
    rank = dist.get_rank(group)
    target_rank = 1 - rank
    device = send_tokens.device
    # 避免因send_tokens.numel()=0导致M=0
    M = send_tokens.shape[-1] if send_tokens.dim() > 0 and send_tokens.shape[-1] > 0 else 768  # 兜底为d_model（如768，可改为动态获取）
    total_recv_len, _ = recv_meta
    
    # 初始化接收张量（即使接收长度为0，也创建空张量避免后续报错）
    recv_tokens = torch.empty((total_recv_len, M), device=device, dtype=send_tokens.dtype)
    
    # 处理发送：空张量时不执行isend（避免返回None）
    timer = SynchronizedWallClockTimer()
    CHANGE_TIMER = "change"
    timer(CHANGE_TIMER).start()
    req_send = None
    req_recv = None
    if rank == 0:
        req_send = dist.isend(send_tokens, dst=target_rank, group=group)
        req_recv = dist.irecv(recv_tokens, src=target_rank, group=group)
    else:
        req_recv = dist.irecv(recv_tokens, src=target_rank, group=group)
        req_send = dist.isend(send_tokens, dst=target_rank, group=group)
    timer(CHANGE_TIMER).stop()
    change_time = timer(CHANGE_TIMER).elapsed(reset=False)
    if dist.get_rank() == 0 and GlobalPlacementBuffer.layers_counter%log_interval < 12:
        print(f"op_change time: {change_time}")

    # 等待通信完成（只等待非None的request）
    # if req_send is not None:
    #     req_send.wait()
    # if req_recv is not None:
    #     req_recv.wait()
    
    return recv_tokens

def _recover_ecm_format(
    recv_tokens: torch.Tensor,
    recv_meta: Tuple[int, List[int]],
    num_local_experts: int,
    C: int,
    M: int
) -> torch.Tensor:
    """将接收的拼接token还原为 (num_local_experts, C, M) 格式（补零兼容原有专家计算）"""
    total_recv_len, exp_len_list = recv_meta
    assert len(exp_len_list) == num_local_experts, "元信息专家数与本地专家数不匹配"
    
    if recv_tokens.numel() == 0 or recv_tokens.shape[-1] != M:
        # if dist.get_rank() == 0:
        #     print(f"[MOE-P2P-Warn] 接收张量为空或维度错误：recv_tokens.shape={recv_tokens.shape}，返回全零张量")
        return torch.zeros((num_local_experts, C, M), device=recv_tokens.device, dtype=recv_tokens.dtype)
    
    # 初始化补零张量
    recovered_ecm = torch.zeros((num_local_experts, C, M), 
                               device=recv_tokens.device, dtype=recv_tokens.dtype)
    
    # 拆分token并分配到对应专家的有效位置
    start_idx = 0
    for e_idx in range(num_local_experts):
        e_len = exp_len_list[e_idx]
        # if e_len > C:
        #     e_len = C
        if e_len <= 0:
            continue
        end_idx = start_idx + e_len
        recovered_ecm[e_idx, :e_len, :] = recv_tokens[start_idx:end_idx, :]
        start_idx = end_idx
    
    return recovered_ecm

def _split_output_for_send(
    expert_output: torch.Tensor,
    exp_len_list_send: List[int],
    num_local_experts: int,
    C: int
) -> torch.Tensor:
    """将专家计算结果拆分为拼接格式（用于回传）"""
    send_tokens_list: List[torch.Tensor] = []
    for e_idx in range(num_local_experts):
        e_len = exp_len_list_send[e_idx]
        if e_len > 0:
            send_tokens_list.append(expert_output[e_idx, :e_len, :])
    
    return torch.cat(send_tokens_list, dim=0) if send_tokens_list else \
           torch.empty((0, expert_output.shape[-1]), device=expert_output.device, dtype=expert_output.dtype)

def _local_to_total_expert(
    local_tensor: torch.Tensor,
    gpu_id: int,  # 新增：指定该本地张量对应的GPU ID（用于正确映射总专家位置）
    num_local_experts: int,
    E_total: int
) -> torch.Tensor:
    """将指定GPU的本地专家格式 (e_local, C, M) 映射为总专家格式 (E_total, C, M)"""
    total_tensor = torch.zeros((E_total, local_tensor.shape[1], local_tensor.shape[2]),
                               device=local_tensor.device, dtype=local_tensor.dtype)
    # 计算该GPU对应的总专家ID区间（比如GPU0：0~3，GPU1：4~7）
    local_expert_ids = list(range(
        gpu_id * num_local_experts,
        (gpu_id + 1) * num_local_experts
    ))
    # 映射本地专家到总专家位置
    for local_idx, e_id in enumerate(local_expert_ids):
        total_tensor[e_id, :, :] = local_tensor[local_idx, :, :]
    return total_tensor