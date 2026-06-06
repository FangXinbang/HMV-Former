import torch
import torch.nn as nn
from layers.Embed import DataEmbedding
from layers.Autoformer_EncDec import series_decomp_multi, series_decomp


class MIC(nn.Module):
    """
    MIC layer to extract local and global features
    """
    def __init__(self, feature_size=512, n_heads=8, dropout=0.05, decomp_kernel=[32],
                 conv_kernel=[24], isometric_kernel=[18, 6], device='cuda'):
        super(MIC, self).__init__()
        self.conv_kernel = conv_kernel
        self.device = device

        # isometric convolution
        self.isometric_conv = nn.ModuleList([
            nn.Conv1d(in_channels=feature_size, out_channels=feature_size,
                      kernel_size=i, padding=0, stride=1)
            for i in isometric_kernel
        ])

        # downsampling convolution
        self.conv = nn.ModuleList([
            nn.Conv1d(in_channels=feature_size, out_channels=feature_size,
                      kernel_size=i, padding=i//2, stride=i)
            for i in conv_kernel
        ])

        # upsampling convolution
        self.conv_trans = nn.ModuleList([
            nn.ConvTranspose1d(in_channels=feature_size, out_channels=feature_size,
                               kernel_size=i, padding=0, stride=i)
            for i in conv_kernel
        ])

        self.decomp = nn.ModuleList([series_decomp(k) for k in decomp_kernel])
        self.merge = nn.Conv2d(in_channels=feature_size,
                               out_channels=feature_size,
                               kernel_size=(len(self.conv_kernel), 1))

        # FFN
        self.conv1 = nn.Conv1d(in_channels=feature_size,
                               out_channels=feature_size * 4, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=feature_size * 4,
                               out_channels=feature_size, kernel_size=1)
        self.norm1 = nn.LayerNorm(feature_size)
        self.norm2 = nn.LayerNorm(feature_size)
        self.norm = nn.LayerNorm(feature_size)
        self.act = nn.Tanh()
        self.drop = nn.Dropout(0.05)

    def conv_trans_conv(self, input, conv1d, conv1d_trans, isometric):
        batch, seq_len, channel = input.shape
        x = input.permute(0, 2, 1)

        # downsample
        x1 = self.drop(self.act(conv1d(x)))
        x = x1

        # isometric
        zeros = torch.zeros((x.shape[0], x.shape[1], x.shape[2] - 1),
                            device=self.device)
        x = torch.cat((zeros, x), dim=-1)
        x = self.drop(self.act(isometric(x)))
        x = self.norm((x + x1).permute(0, 2, 1)).permute(0, 2, 1)

        # upsample
        x = self.drop(self.act(conv1d_trans(x)))[:, :, :seq_len]

        x = self.norm(x.permute(0, 2, 1) + input)
        return x

    def forward(self, src):
        self.device = src.device
        # multi-scale
        multi = []
        for i in range(len(self.conv_kernel)):
            src_out, _ = self.decomp[i](src)
            src_out = self.conv_trans_conv(src_out,
                                           self.conv[i],
                                           self.conv_trans[i],
                                           self.isometric_conv[i])
            multi.append(src_out)

        # merge
        mg = torch.cat([m.unsqueeze(1) for m in multi], dim=1)
        mg = self.merge(mg.permute(0, 3, 1, 2)).squeeze(-2).permute(0, 2, 1)

        y = self.norm1(mg)
        y = self.conv2(self.conv1(y.transpose(-1, 1))).transpose(-1, 1)
        return self.norm2(mg + y)


class SeasonalPrediction(nn.Module):
    def __init__(self, embedding_size=512, n_heads=8, dropout=0.05,
                 d_layers=1, decomp_kernel=[32], c_out=1,
                 conv_kernel=[2, 4], isometric_kernel=[18, 6], device='cuda'):
        super(SeasonalPrediction, self).__init__()
        self.mic = nn.ModuleList([
            MIC(feature_size=embedding_size, n_heads=n_heads,
              decomp_kernel=decomp_kernel,
              conv_kernel=conv_kernel,
              isometric_kernel=isometric_kernel, device=device)
            for _ in range(d_layers)
        ])
        self.projection = nn.Linear(embedding_size, c_out)

    def forward(self, dec):
        for mic_layer in self.mic:
            dec = mic_layer(dec)
        return self.projection(dec)


class Model(nn.Module):
    """
    Paper link: https://openreview.net/pdf?id=zt53IDUR1U
    """

    def __init__(self, configs, conv_kernel=[12, 16]):
        super(Model, self).__init__()

        # decomp & isometric kernels
        decomp_kernel, isometric_kernel = [], []
        for k in conv_kernel:
            if k % 2 == 0:
                decomp_kernel.append(k + 1)
                isometric_kernel.append((configs.seq_len + configs.pred_len + k) // k)
            else:
                decomp_kernel.append(k)
                isometric_kernel.append((configs.seq_len + configs.pred_len + k - 1) // k)

        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len

        # decomposition
        self.decomp_multi = series_decomp_multi(decomp_kernel)

        # embedding
        self.dec_embedding = DataEmbedding(configs.enc_in, configs.d_model,
                                          configs.embed, configs.freq,
                                          configs.dropout)

        # seasonal prediction module
        self.conv_trans = SeasonalPrediction(embedding_size=configs.d_model,
                                             n_heads=configs.n_heads,
                                             dropout=configs.dropout,
                                             d_layers=configs.d_layers,
                                             decomp_kernel=decomp_kernel,
                                             c_out=configs.c_out,
                                             conv_kernel=conv_kernel,
                                             isometric_kernel=isometric_kernel,
                                             device=torch.device('cuda:0'))

        # long-term forecaster (refer to DLinear)
        self.regression = nn.Linear(configs.seq_len, configs.pred_len)
        self.regression.weight = nn.Parameter(
            (1 / configs.pred_len) * torch.ones([configs.pred_len, configs.seq_len]),
            requires_grad=True)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # Multi-scale Hybrid Decomposition
        seasonal_init_enc, trend = self.decomp_multi(x_enc)
        trend = self.regression(trend.permute(0, 2, 1)).permute(0, 2, 1)

        # embedding
        zeros = torch.zeros([x_dec.shape[0], self.pred_len, x_dec.shape[2]],
                            device=x_enc.device)
        seasonal_init_dec = torch.cat(
            [seasonal_init_enc[:, -self.seq_len:, :], zeros], dim=1)

        dec_out = self.dec_embedding(seasonal_init_dec, x_mark_dec)
        dec_out = self.conv_trans(dec_out)
        dec_out = dec_out[:, -self.pred_len:, :] + \
                  trend[:, -self.pred_len:, :]
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]  # [B, L, D]
