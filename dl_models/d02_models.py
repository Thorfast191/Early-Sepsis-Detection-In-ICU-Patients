import torch
from torch import nn

DL_MODELS = ["MLP", "GRU", "LSTM", "TCN", "Transformer"]
DEFAULT_CONFIG = {"hidden": 64, "layers": 2, "dropout": 0.1, "lr": 1e-3}


class SepsisNet(nn.Module):
    """One network for all five architectures; every one returns the logit of the current hour.

    The padding mask is given to the sequence models as an extra input channel, so they
    can tell a padded hour from a real one.
    """

    def __init__(self, kind, n_features, hidden, layers, dropout, seq_len):
        super().__init__()
        self.kind = kind
        width = n_features + 1
        if kind == "MLP":
            blocks, size = [], n_features
            for _ in range(layers):
                blocks += [nn.Linear(size, hidden), nn.ReLU(), nn.Dropout(dropout)]
                size = hidden
            self.body = nn.Sequential(*blocks)
        elif kind in ["GRU", "LSTM"]:
            rnn = nn.GRU if kind == "GRU" else nn.LSTM
            self.body = rnn(width, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        elif kind == "TCN":
            convs, size = [], width
            for i in range(layers):
                dilation = 2 ** i
                convs.append(nn.Conv1d(size, hidden, kernel_size=3, dilation=dilation, padding=2 * dilation))
                size = hidden
            self.convs = nn.ModuleList(convs)
            self.drop = nn.Dropout(dropout)
        elif kind == "Transformer":
            self.proj = nn.Linear(width, hidden)
            self.pos = nn.Parameter(torch.zeros(1, seq_len, hidden))
            layer = nn.TransformerEncoderLayer(hidden, nhead=4, dim_feedforward=2 * hidden, dropout=dropout,
                                               batch_first=True)
            self.body = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        else:
            raise ValueError(kind)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, mask):
        if self.kind == "MLP":
            return self.head(self.body(x[:, -1])).squeeze(-1)
        z = torch.cat([x, mask[..., None].float()], dim=-1)
        if self.kind in ["GRU", "LSTM"]:
            out, _ = self.body(z)
            h = out[:, -1]
        elif self.kind == "TCN":
            h = z.transpose(1, 2)
            length = h.shape[-1]
            for conv in self.convs:
                # padding on both sides, then keep the first `length` steps: a causal convolution
                h = self.drop(torch.relu(conv(h)[..., :length]))
            h = h[..., -1]
        else:
            h = self.proj(z) + self.pos[:, -z.shape[1]:]
            h = self.body(h, src_key_padding_mask=~mask)[:, -1]
        return self.head(h).squeeze(-1)


def build(kind, n_features, cfg, seq_len):
    return SepsisNet(kind, n_features, cfg["hidden"], cfg["layers"], cfg["dropout"], seq_len)
