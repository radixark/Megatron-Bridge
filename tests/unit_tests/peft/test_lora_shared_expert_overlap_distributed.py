# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LoRA on MoE shared experts gives the same result with and without moe_shared_expert_overlap at TP=2.

The overlap only reschedules the shared experts' TP communication, so it must not change what the adapters compute.

Run with:
uv run python -m torch.distributed.run --nproc_per_node=2 -m pytest \
    tests/unit_tests/peft/test_lora_shared_expert_overlap_distributed.py
"""

import pytest
import torch
import torch.distributed as dist
from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TERowParallelLinear
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from megatron.core.transformer.transformer_config import TransformerConfig

from megatron.bridge.peft.lora import LoRA
from tests.unit_tests.peft.test_multi_lora_seeded_slot_distributed import (
    _model_parallel,
    two_rank_process_group,  # noqa: F401
)


HIDDEN_SIZE, SEQ_LENGTH = 32, 8
LINEARS = {
    "mcore": (ColumnParallelLinear, RowParallelLinear),
    "te": (TEColumnParallelLinear, TERowParallelLinear),
}


def _shared_expert_with_lora(linears: str, *, sequence_parallel: bool, overlap: bool) -> SharedExpertMLP:
    config = TransformerConfig(
        num_layers=1,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=4,
        num_moe_experts=2,
        moe_shared_expert_intermediate_size=64,
        moe_shared_expert_overlap=overlap,
        moe_token_dispatcher_type="alltoall",
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        tensor_model_parallel_size=2,
        sequence_parallel=sequence_parallel,
        params_dtype=torch.float32,
        gradient_accumulation_fusion=False,
    )
    column, row = LINEARS[linears]
    submodules = MLPSubmodules(linear_fc1=column, linear_fc2=row)
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    shared = SharedExpertMLP(config=config, submodules=submodules, gate=False, pg_collection=pg_collection).cuda()
    lora = LoRA(target_modules=["linear_fc1", "linear_fc2"], dim=8, alpha=16)
    for name in ("linear_fc1", "linear_fc2"):
        base = getattr(shared, name).requires_grad_(False)
        setattr(shared, name, lora.transform(base, name=name, prefix="mlp.shared_experts"))
    shared.cuda()
    # Each rank draws its own shards; the draw repeats for every model built.
    generator = torch.Generator(device="cuda").manual_seed(7 + dist.get_rank())
    with torch.no_grad():
        for parameter in shared.parameters():
            parameter.normal_(std=0.2, generator=generator)
    return shared


def _run(shared: SharedExpertMLP, hidden_states: torch.Tensor, *, overlap: bool) -> dict[str, torch.Tensor]:
    hidden_states = hidden_states.clone().requires_grad_()
    if overlap:
        shared.pre_forward_comm(hidden_states)
        shared.linear_fc1_forward_and_act()
        shared.linear_fc2_forward()
        shared.post_forward_comm()
        output = shared.get_output()
    else:
        output = shared(hidden_states)
    output.square().sum().backward()
    torch.cuda.synchronize()
    grads = {name: p.grad for name, p in shared.named_parameters() if p.requires_grad}
    return {"output": output.detach(), "input grad": hidden_states.grad, **grads}


@pytest.mark.usefixtures("two_rank_process_group")
@pytest.mark.parametrize("sequence_parallel", [False, True])
@pytest.mark.parametrize("linears", list(LINEARS))
def test_the_overlap_does_not_change_shared_expert_lora(linears: str, sequence_parallel: bool) -> None:
    with _model_parallel(tp=2, ep=1):
        generator = torch.Generator(device="cuda").manual_seed(3)
        full = torch.randn(SEQ_LENGTH, 1, HIDDEN_SIZE, device="cuda", generator=generator)
        hidden_states = full.chunk(2)[dist.get_rank()] if sequence_parallel else full
        results = []
        for overlap in (False, True):
            shared = _shared_expert_with_lora(linears, sequence_parallel=sequence_parallel, overlap=overlap)
            results.append(_run(shared, hidden_states, overlap=overlap))
        expected, actual = results

        assert sum("adapter" in name for name in expected) == 4
        errors = []
        for name, value in expected.items():
            try:
                torch.testing.assert_close(actual[name], value, atol=1e-4, rtol=1e-4)
            except AssertionError as error:
                errors.append(f"{name}: {error}")
        every_rank = [None, None]
        dist.all_gather_object(every_rank, errors)
        assert every_rank == [[], []], every_rank
