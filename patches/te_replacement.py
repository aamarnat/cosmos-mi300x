import torch
import torch.nn as nn
import torch.nn.functional as F


class Linear(torch.nn.Linear):
    """
    Drop-in replacement for transformer_engine.pytorch.Linear.

    Behaves identically to torch.nn.Linear while silently ignoring all
    TE-specific keyword arguments such as init_method, gather_output,
    sequence_parallel, tp_size, tp_group, params_dtype, etc.
    """

    def __init__(self, in_features, out_features, bias=True, **kwargs):
        # Silently ignore all TE-specific kwargs.
        super().__init__(in_features, out_features, bias=bias)


class LayerNormLinear(torch.nn.Module):
    """
    Drop-in replacement for transformer_engine.pytorch.LayerNormLinear.

    Composes torch.nn.LayerNorm(in_features) followed by
    torch.nn.Linear(in_features, out_features, bias=bias).

    All TE-specific kwargs are silently ignored.

    Input shape:  (..., in_features)
    Output shape: (..., out_features)
    """

    def __init__(self, in_features, out_features, bias=True, **kwargs):
        # Silently ignore all TE-specific kwargs.
        super().__init__()
        self.layer_norm = nn.LayerNorm(in_features)
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        return self.linear(self.layer_norm(x))


class LayerNormMLP(torch.nn.Module):
    """
    Drop-in replacement for transformer_engine.pytorch.LayerNormMLP.

    Composes:
        LayerNorm(hidden_size)
        → Linear(hidden_size, ffn_hidden_size)
        → activation_func
        → Linear(ffn_hidden_size, hidden_size)

    All TE-specific kwargs are silently ignored.

    Input shape:  (..., hidden_size)
    Output shape: (..., hidden_size)
    """

    def __init__(
        self,
        hidden_size,
        ffn_hidden_size,
        bias=True,
        activation_func=F.gelu,
        **kwargs,
    ):
        # Silently ignore all TE-specific kwargs.
        super().__init__()
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, ffn_hidden_size, bias=bias)
        self.fc2 = nn.Linear(ffn_hidden_size, hidden_size, bias=bias)
        # Store as a plain attribute (not a sub-module) because it is a
        # callable/function, not an nn.Module.
        self.activation_func = activation_func

    def forward(self, x):
        x = self.layer_norm(x)
        x = self.fc1(x)
        x = self.activation_func(x)
        x = self.fc2(x)
        return x


class fp8_autocast:
    """
    No-op drop-in replacement for transformer_engine.pytorch.fp8_autocast.

    Usage (identical to the real TE context manager)::

        with fp8_autocast(enabled=True, fp8_recipe=...):
            ...
    """

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def get_fp8_recipe(**kwargs):
    """
    No-op drop-in replacement for transformer_engine.pytorch.get_fp8_recipe.

    Always returns None — callers that pass the result to fp8_autocast or
    similar APIs must handle None gracefully (the no-op fp8_autocast above
    does so).
    """
    return None


class DelayedScaling:
    """
    No-op drop-in replacement for transformer_engine.pytorch.DelayedScaling.

    The real class is an FP8 recipe; this stub accepts all the same
    constructor arguments and does nothing.
    """

    def __init__(self, *args, **kwargs):
        pass
