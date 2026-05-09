# Migrated from https://github.com/google-research/google-research/blob/master/neural_additive_models/models.py

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812


def exu(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """ExU hidden unit: exp(weight) * (x - bias). Direct migration from TF."""
    return torch.exp(weight) * (x - bias)


def relu_n(x: torch.Tensor, n: float = 1.0) -> torch.Tensor:
    """ReLU clipped at n. Direct migration from TF."""
    return torch.clamp(x, 0.0, n)


class ActivationLayer(nn.Module):
    """Migrated from TF ActivationLayer.
    Input x is always (batch, 1) — a single feature passed from FeatureNN.
    beta: (1, num_units), c: (1, num_units) — broadcast over batch dimension.
    """

    def __init__(self, num_units: int, activation: str = "exu"):
        super().__init__()
        self.activation_type = activation

        self.beta = nn.Parameter(torch.empty(1, num_units))
        self.c = nn.Parameter(torch.empty(1, num_units))

        if activation == "exu":
            nn.init.trunc_normal_(self.beta, mean=4.0, std=0.5)
        elif activation == "relu":
            nn.init.xavier_uniform_(self.beta)
        else:
            raise ValueError(f"Unknown activation: {activation}")

        nn.init.trunc_normal_(self.c, mean=0.0, std=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        center = self.c.expand(x.shape[0], -1)
        if self.activation_type == "exu":
            return relu_n(exu(x, self.beta, center))
        else:
            return F.relu(self.beta * (x - center))


class FeatureNN(nn.Module):
    """Migrated from TF FeatureNN.
    shallow=True  → ActivationLayer + linear (paper default for ExU)
    shallow=False → ActivationLayer + Dense(64, ReLU) + Dense(32, ReLU) + linear
    """

    def __init__(
        self,
        num_units: int,
        dropout: float = 0.5,
        shallow: bool = True,
        activation: str = "exu",
    ):
        super().__init__()
        self.dropout_p = dropout
        self.activation_layer = ActivationLayer(
            num_units=num_units, activation=activation
        )

        if not shallow:
            self.h1 = nn.Linear(num_units, 64)
            self.h2 = nn.Linear(64, 32)
            nn.init.xavier_uniform_(self.h1.weight)
            nn.init.zeros_(self.h1.bias)
            nn.init.xavier_uniform_(self.h2.weight)
            nn.init.zeros_(self.h2.bias)
            self.hidden_layers = [self.h1, self.h2]
            linear_in = 32
        else:
            self.hidden_layers = []
            linear_in = num_units

        self.linear = nn.Linear(linear_in, 1, bias=False)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        x = x.unsqueeze(-1)
        x = self.activation_layer(x)
        x = F.dropout(x, p=self.dropout_p, training=training)
        for layer in self.hidden_layers:
            x = F.relu(layer(x))
            x = F.dropout(x, p=self.dropout_p, training=training)
        return self.linear(x).squeeze(-1)


class NAM(nn.Module):
    """Migrated from TF NAM.
    Prediction = bias + sum_k FeatureNN_k(x_k)
    """

    def __init__(
        self,
        num_inputs: int,
        num_units: int | list[int],
        shallow: bool = True,
        feature_dropout: float = 0.0,
        dropout: float = 0.0,
        activation: str = "exu",
    ):
        super().__init__()
        if isinstance(num_units, int):
            num_units_list = [num_units] * num_inputs
        else:
            assert len(num_units) == num_inputs
            num_units_list = num_units

        self.feature_nns = nn.ModuleList(
            [
                FeatureNN(
                    num_units=num_units_list[i],
                    dropout=dropout,
                    shallow=shallow,
                    activation=activation,
                )
                for i in range(num_inputs)
            ]
        )

        self.bias = nn.Parameter(torch.zeros(1))
        self.feature_dropout = feature_dropout
        self.num_inputs = num_inputs

    def calc_outputs(
        self, x: torch.Tensor, training: bool = True
    ) -> list[torch.Tensor]:
        """Per-feature outputs f_k(x_k). Mirrors TF calc_outputs."""
        return [
            self.feature_nns[k](x[:, k], training=training)
            for k in range(self.num_inputs)
        ]

    def forward(
        self,
        x: torch.Tensor,
        training: bool = True,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        individual = self.calc_outputs(x, training=training)
        stacked = torch.stack(individual, dim=-1)

        if self.feature_dropout > 0:
            stacked = F.dropout(stacked, p=self.feature_dropout, training=training)

        logits = stacked.sum(dim=-1) + self.bias.squeeze()

        if return_features:
            return logits, stacked
        return logits
