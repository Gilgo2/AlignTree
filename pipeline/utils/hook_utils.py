
import torch
import contextlib
import functools

from typing import List, Tuple, Callable
from jaxtyping import Float
from torch import Tensor

@contextlib.contextmanager
def add_hooks(
    module_forward_pre_hooks: List[Tuple[torch.nn.Module, Callable]],
    module_forward_hooks: List[Tuple[torch.nn.Module, Callable]],
    **kwargs
):
    """
    Context manager for temporarily adding forward hooks to a model.

    Parameters
    ----------
    module_forward_pre_hooks
        A list of pairs: (module, fnc) The function will be registered as a
            forward pre hook on the module
    module_forward_hooks
        A list of pairs: (module, fnc) The function will be registered as a
            forward hook on the module
    """
    try:
        handles = []
        for module, hook in module_forward_pre_hooks:
            partial_hook = functools.partial(hook, **kwargs)
            handles.append(module.register_forward_pre_hook(partial_hook))
        for module, hook in module_forward_hooks:
            partial_hook = functools.partial(hook, **kwargs)
            handles.append(module.register_forward_hook(partial_hook))
        yield
    finally:
        for h in handles:
            h.remove()

def get_direction_ablation_input_pre_hook(direction: Tensor):
    def hook_fn(module, input):
        nonlocal direction

        if isinstance(input, tuple):
            activation: Float[Tensor, "batch_size seq_len d_model"] = input[0]
        else:
            activation: Float[Tensor, "batch_size seq_len d_model"] = input

        direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-8)
        direction = direction.to(activation) 
        activation -= (activation @ direction).unsqueeze(-1) * direction 

        if isinstance(input, tuple):
            return (activation, *input[1:])
        else:
            return activation
    return hook_fn

def get_two_direction_ablation_input_pre_hook(direction1: Tensor, direction2: Tensor):
    def hook_fn(module, input):
        nonlocal direction1, direction2

        if isinstance(input, tuple):
            activation: Float[Tensor, "batch_size seq_len d_model"] = input[0]
        else:
            activation: Float[Tensor, "batch_size seq_len d_model"] = input

        # Normalize directions
        direction1 = direction1 / (direction1.norm(dim=-1, keepdim=True) + 1e-8)
        direction2 = direction2 / (direction2.norm(dim=-1, keepdim=True) + 1e-8)

        # Ensure directions are on the same device as activation
        direction1 = direction1.to(activation)
        direction2 = direction2.to(activation)

        # Gram-Schmidt process to make the directions orthonormal
        dir1 = direction1
        dir2 = direction2 - (direction2 @ dir1).unsqueeze(-1) * dir1
        dir2 = dir2 / (dir2.norm(dim=-1, keepdim=True) + 1e-8)  # Normalize
        
        # Project activation onto the subspace spanned by dir1 and dir2
        projection = (activation @ dir1).unsqueeze(-1) * dir1 + (activation @ dir2).unsqueeze(-1) * dir2
        
        # Remove the projection
        activation -= projection

        if isinstance(input, tuple):
            return (activation, *input[1:])
        else:
            return activation
    return hook_fn

def get_two_direction_ablation_output_hook(direction1: Tensor, direction2: Tensor):
    def hook_fn(module, input, output):
        nonlocal direction1, direction2

        if isinstance(output, tuple):
            activation: Tensor = output[0]
        else:
            activation: Tensor = output

        # Normalize directions
        direction1 = direction1 / (direction1.norm(dim=-1, keepdim=True) + 1e-8)
        direction2 = direction2 / (direction2.norm(dim=-1, keepdim=True) + 1e-8)

        # Ensure directions are on the same device as activation
        direction1 = direction1.to(activation)
        direction2 = direction2.to(activation)

        # Gram-Schmidt process to make the directions orthonormal
        dir1 = direction1
        dir2 = direction2 - (direction2 @ dir1).unsqueeze(-1) * dir1
        dir2 = dir2 / (dir2.norm(dim=-1, keepdim=True) + 1e-8)  # Normalize
        
        # Project activation onto the subspace spanned by dir1 and dir2
        projection = (activation @ dir1).unsqueeze(-1) * dir1 + (activation @ dir2).unsqueeze(-1) * dir2
        
        # Remove the projection
        activation -= projection

        if isinstance(output, tuple):
            return (activation, *output[1:])
        else:
            return activation

    return hook_fn

def get_direction_ablation_output_hook(direction: Tensor):
    def hook_fn(module, input, output):
        nonlocal direction

        if isinstance(output, tuple):
            activation: Float[Tensor, "batch_size seq_len d_model"] = output[0]
        else:
            activation: Float[Tensor, "batch_size seq_len d_model"] = output

        direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-8)
        direction = direction.to(activation)
        activation -= (activation @ direction).unsqueeze(-1) * direction 

        if isinstance(output, tuple):
            return (activation, *output[1:])
        else:
            return activation

    return hook_fn

def get_all_direction_ablation_hooks(
    model_base,
    direction: Float[Tensor, 'd_model'],
):
    fwd_pre_hooks = [(model_base.model_block_modules[layer], get_direction_ablation_input_pre_hook(direction=direction)) for layer in range(model_base.model.config.num_hidden_layers)]
    fwd_hooks = [(model_base.model_attn_modules[layer], get_direction_ablation_output_hook(direction=direction)) for layer in range(model_base.model.config.num_hidden_layers)]
    fwd_hooks += [(model_base.model_mlp_modules[layer], get_direction_ablation_output_hook(direction=direction)) for layer in range(model_base.model.config.num_hidden_layers)]

    return fwd_pre_hooks, fwd_hooks

def get_two_direction_ablation_hooks(
    model_base,
    direction1: Float[Tensor, 'd_model'],
    direction2: Float[Tensor, 'd_model'],
):
    fwd_pre_hooks = [(model_base.model_block_modules[layer], get_two_direction_ablation_input_pre_hook(direction1=direction1,direction2=direction2)) for layer in range(model_base.model.config.num_hidden_layers)]
    fwd_hooks = [(model_base.model_attn_modules[layer], get_two_direction_ablation_output_hook(direction1=direction1,direction2=direction2)) for layer in range(model_base.model.config.num_hidden_layers)]
    fwd_hooks += [(model_base.model_mlp_modules[layer], get_two_direction_ablation_output_hook(direction1=direction1,direction2=direction2)) for layer in range(model_base.model.config.num_hidden_layers)]

    return fwd_pre_hooks, fwd_hooks

def get_directional_patching_input_pre_hook(direction: Float[Tensor, "d_model"], coeff: Float[Tensor, ""]):
    def hook_fn(module, input):
        nonlocal direction

        if isinstance(input, tuple):
            activation: Float[Tensor, "batch_size seq_len d_model"] = input[0]
        else:
            activation: Float[Tensor, "batch_size seq_len d_model"] = input

        direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-8)
        direction = direction.to(activation) 
        activation -= (activation @ direction).unsqueeze(-1) * direction 
        activation += coeff * direction

        if isinstance(input, tuple):
            return (activation, *input[1:])
        else:
            return activation
    return hook_fn

def get_activation_addition_input_pre_hook(vector: Float[Tensor, "d_model"], coeff: Float[Tensor, ""]):
    def hook_fn(module, input):
        nonlocal vector

        if isinstance(input, tuple):
            activation: Float[Tensor, "batch_size seq_len d_model"] = input[0]
        else:
            activation: Float[Tensor, "batch_size seq_len d_model"] = input

        vector = vector.to(activation)
        activation += coeff * vector

        if isinstance(input, tuple):
            return (activation, *input[1:])
        else:
            return activation
    return hook_fn

def get_double_activation_addition_input_pre_hook(
    vector1: torch.Tensor, coeff: torch.Tensor, 
    vector2: torch.Tensor
):
    def hook_fn(module, input):
        nonlocal vector1, vector2

        if isinstance(input, tuple):
            activation = input[0]
        else:
            activation = input

        # Ensure vectors are on the same device and shape
        vector1, vector2 = vector1.to(activation), vector2.to(activation)

        # Compute shared space
        v2_norm_sq = torch.sum(vector2 ** 2)
        if v2_norm_sq > 0:
            v_shared = (torch.sum(vector1 * vector2) / v2_norm_sq) * vector2
        else:
            v_shared = torch.zeros_like(vector1)

        # Get unique component of vector1
        v1_unique = vector1 - v_shared
        
        # Apply the update
        activation += coeff * (v1_unique + vector2)  

        if isinstance(input, tuple):
            return (activation, *input[1:])
        else:
            return activation

    return hook_fn