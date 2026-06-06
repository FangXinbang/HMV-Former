import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba
from layers.Embed import DataEmbedding


class Model(nn.Module):
    """
    Mamba‐based long‐term forecaster (specialized version)
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.pred_len = configs.pred_len  # remove task_name dependency

        # Mamba core
        self.mamba = Mamba(
            d_model=configs.d_model,
            d_state=configs.d_ff,
            d_conv=configs.d_conv,
            expand=configs.expand,
        )

        # input / output transforms
        self.embedding = DataEmbedding(configs.enc_in, configs.d_model,
                                       configs.embed, configs.freq,
                                       configs.dropout)
        self.out_layer = nn.Linear(configs.d_model, configs.c_out, bias=False)

    # ---- single forecast method (keeps layer-norm & de-norm) ----
    def forecast(self, x_enc, x_mark_enc):
        # De-norm
        mean_enc = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - mean_enc
        std_enc = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
        ).detach()
        x_enc = x_enc / std_enc

        # Mamba forward
        x = self.embedding(x_enc, x_mark_enc)
        x = self.mamba(x)
        x_out = self.out_layer(x)

        # Re-norm
        x_out = x_out * std_enc + mean_enc
        return x_out

    # ---- pure forecasting forward ----
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        out = self.forecast(x_enc, x_mark_enc)
        return out[:, -self.pred_len:, :]  # [B, pred_len, D]
