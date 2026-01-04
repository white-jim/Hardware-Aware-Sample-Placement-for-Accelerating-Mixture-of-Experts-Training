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
    logits: Tensor,
    k: int,
    capacity_factor: float,
    min_capacity: int,
    drop_tokens: bool = True,
    ep_group: Union[torch.distributed.ProcessGroup, None] = None,
    drop_policy: str = "probs",
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Implements TopKGating on logits."""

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


    num_gpus = torch.cuda.device_count() 
    # experts_per_gpu = num_experts // num_gpus 
    # expert_gpus = torch.arange(num_experts, device=mask.device) // experts_per_gpu
    # has_cross_gpu_expert = (mask & (expert_gpus != torch.cuda.current_device()).view(1, -1)).any(dim=1)
    # cross_gpu_token_count = has_cross_gpu_expert.sum().float()
    # global cross_gpu_tokens
    # cross_gpu_tokens = int(cross_gpu_token_count.item())

    # return l_aux, combine_weights, dispatch_mask, exp_counts
    return 0, combine_weights, dispatch_mask, exp_counts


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
                 k: int = 1,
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

        if self.k == 1:
            gate_output = top1gating(logits, self.capacity_factor if self.training else self.eval_capacity_factor,
                                     self.min_capacity, used_token, self.noisy_gate_policy if self.training else None,
                                     self.drop_tokens, self.use_rts, self.ep_group, use_tutel)

        elif self.k == 2:
            gate_output = top2gating(logits, self.capacity_factor if self.training else self.eval_capacity_factor,
                                     self.min_capacity, self.drop_tokens, self.ep_group, self.top2_2nd_expert_sampling)
        else:
            gate_output = topkgating(logits, self.k,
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

    def forward(self, *input: Tensor, **kwargs: Any) -> Tensor:

        global layers_counter, cross_gpu_tokens, log_interval

        # if self.wall_clock_breakdown:
        # if True:
        #     self.timers(MOE_TIMER).start()

        # Implement Algorithm 2 from GShard paper.
        d_model = input[0].shape[-1]

        # Initial implementation -> Reshape into S tokens by dropping sequence dimension.
        # Reshape into G groups so that each group can distribute tokens equally
        # group_size = kwargs['group_size'] if 'group_size' in kwargs.keys() else 1
        reshaped_input = input[0].reshape(-1, d_model)

        if self.use_tutel:
            self.l_aux, C, E, indices_, locations_, gates_, self.exp_counts = self.gate(reshaped_input, input[1], True)
            S, M = reshaped_input.size(0), reshaped_input.size(1)

            if not hasattr(self, '_tutel_dispatcher'):
                self._tutel_dispatcher = tutel_moe.fast_dispatcher(E, C, M, dispatch_dtype=reshaped_input.dtype)
            self._tutel_dispatcher.update(indices_, locations_, gates_, capacity=C)
            dispatched_input = self._tutel_dispatcher.encode(reshaped_input)
        else:
            self.l_aux, combine_weights, dispatch_mask, self.exp_counts = self.gate(reshaped_input, input[1])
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

        # if self.wall_clock_breakdown:
        # if True:
        #     self.timers(FIRST_ALLTOALL_TIMER).start()

        # -----------------------------------------------------------------------------------------------------------------------------------
        # dispatched_input = _AllToAll.apply(self.ep_group, dispatched_input)

        # # if True:
        # # # if self.wall_clock_breakdown:
        # #     self.timers(FIRST_ALLTOALL_TIMER).stop()
        # #     self.time_falltoall = self.timers(FIRST_ALLTOALL_TIMER).elapsed(reset=False)

        # if tensor_model_world_size > 1 and groups._get_expert_model_parallel_world_size() > 1:
        #     # if both expert and non-expert are tensor-parallel
        #     # the dropped duplicate tokens need to be gathered on each
        #     # tensor parallel rank again to ensure correctness
        #     dispatched_input = gather_tokens(dispatched_input, dim=1)

        # # Re-shape after all-to-all: ecm -> gecm
        # dispatched_input = dispatched_input.reshape(self.ep_size, self.num_local_experts, -1, d_model)
        # expert_output = self.experts(dispatched_input)
        # # Re-shape before drop_tokens: gecm -> ecm
        # expert_output = expert_output.reshape(self.ep_size * self.num_local_experts, -1, d_model)
        # if tensor_model_world_size > 1 and groups._get_expert_model_parallel_world_size() > 1:
        #     # if both expert and non-expert are tensor-parallel
        #     # drop duplicate tokens to ensure both correctness
        #     # and reduce all-to-all communication.
        #     expert_output = drop_tokens(expert_output, dim=1)

        # # if True:
        # # # if self.wall_clock_breakdown:
        # #     self.timers(SECOND_ALLTOALL_TIMER).start()

        # expert_output = _AllToAll.apply(self.ep_group, expert_output)

        # # if True:
        # # # if self.wall_clock_breakdown:
        # #     self.timers(SECOND_ALLTOALL_TIMER).stop()
        # #     self.time_salltoall = self.timers(SECOND_ALLTOALL_TIMER).elapsed(reset=False)
        # # time_total_alltoall = self.time_salltoall + self.time_falltoall

        # if tensor_model_world_size > 1:
        #     # the dropped duplicate tokens need to be gathered on each
        #     # tensor parallel rank again for the tensor-parallel
        #     # non-expert of the next layer.
        #     expert_output = gather_tokens(expert_output, dim=1)

        # if self.use_tutel:
        #     combined_output = self._tutel_dispatcher.decode(expert_output.view(E * C, M))
        # else:
        #     combined_output = einsum("sec,ecm->sm", combine_weights.type_as(input[0]), expert_output)

        # a = combined_output.reshape(input[0].shape)
        # -----------------------------------------------------------------------------------------------------------------------------------


        # -----------------------------------------------------------------------------------------------------------------------------------
        C = dispatched_input.shape[1]  
        M = d_model
        dispatched_input = _P2PAllToAll.apply(
            self.ep_group,
            dispatched_input,          
            dispatch_mask,             
            self.local_rank,           
            self.num_local_experts,    
            self.expert_to_gpu,        
            C, M, self.E_total         
        )

        dispatched_input = dispatched_input.unsqueeze(0) 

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

        local_expert_output = expert_output.squeeze(0) 
        C = local_expert_output.shape[1]
        M = local_expert_output.shape[2]

        local_output_total = _local_to_total_expert(
            local_expert_output,
            gpu_id=self.local_rank, 
            num_local_experts=self.num_local_experts,
            E_total=self.E_total
        )

        send_expert_total = _local_to_total_expert(
            local_expert_output,
            gpu_id=self.local_rank,
            num_local_experts=self.num_local_experts,
            E_total=self.E_total
        )

        recv_expert_output = _P2PAllToAll.apply(
            self.ep_group,
            send_expert_total,      
            dispatch_mask,        
            self.local_rank, 
            self.num_local_experts,
            self.expert_to_gpu,
            C, M, self.E_total
        )

        other_gpu_id = 1 - self.local_rank
        recv_output_total = _local_to_total_expert(
            recv_expert_output,
            gpu_id=other_gpu_id, 
            num_local_experts=self.num_local_experts,
            E_total=self.E_total
        )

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

        if layers_counter%log_interval < 12 and self.local_rank == 0:
            print("-" * 80)
        # -----------------------------------------------------------------------------------------------------------------------------------

        # if self.wall_clock_breakdown:
        # if True:
        #     self.timers(MOE_TIMER).stop()
        #     self.time_moe = self.timers(MOE_TIMER).elapsed(reset=False)
        # if layers_counter%log_interval < 2:
        #     print(f"[Rank {torch.distributed.get_rank()}, layers {layers_counter%12+1}] Total MoE layer time: {self.time_moe:.3f} ms")
        #     print(f"[Rank {torch.distributed.get_rank()}, layers {layers_counter%12+1}] Total AllToAll time: {time_total_alltoall:.3f} ms, {cross_gpu_tokens} tokens cross gpu")

        layers_counter += 1

        return a
    

layers_counter = 0
cross_gpu_tokens = 0
log_interval = 480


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
        if dist.get_rank() == 0 and layers_counter%log_interval < 12:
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
    if dist.get_rank() == 0 and layers_counter%log_interval < 12:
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