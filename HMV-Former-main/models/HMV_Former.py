import torch
from torch import nn
import torch.nn.functional as F
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding, PositionalEmbedding
from .tca_lagmix_wrapper import LagAwareTCAWrapperSchemeB

class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = dims, contiguous

    def forward(self, x):
        if self.contiguous:
            return x.transpose(*self.dims).contiguous()
        else:
            return x.transpose(*self.dims)

class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = x.reshape(x.shape[0] // self.n_vars, self.n_vars, x.shape[-2], x.shape[-1])
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x

class TemporalChannelAdapter(nn.Module):
    def __init__(self, n_vars, reduction_factor=4):
        super().__init__()
        self.n_vars = n_vars
        bottleneck_dim = max(1, n_vars // reduction_factor)
        self.adapter = nn.Sequential(
            nn.Linear(n_vars, bottleneck_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(bottleneck_dim, n_vars, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x_attn):
        bs_x_nvars, num_patches, d_model = x_attn.shape
        bs = bs_x_nvars // self.n_vars
        x_reshaped = x_attn.view(bs, self.n_vars, num_patches, d_model)
        pooled_info = x_reshaped.mean(dim=(-2, -1))
        weights = self.adapter(pooled_info)
        reweighted_x = x_reshaped * weights.unsqueeze(-1).unsqueeze(-1)
        return reweighted_x.view(bs_x_nvars, num_patches, d_model)

class EncoderLayer(nn.Module):
    class _BaseTCAAdapter(nn.Module):
        def __init__(self, tca_core: nn.Module, n_vars: int):
            super().__init__()
            self.tca_core = tca_core
            self.n_vars = n_vars

        def forward(self, E: torch.Tensor) -> torch.Tensor:
            B, C, N, D = E.shape
            x_flat = E.reshape(B * C, N, D)
            y_flat = self.tca_core(x_flat)
            y = y_flat.reshape(B, C, N, D)
            return y

    def __init__(self, attention, d_model, n_vars, d_ff=None, dropout=0.1, activation="relu",
                 use_tca=False, tca_reduction_factor=4,
                 tca_use_lagmix: bool = False,
                 tca_lagmix_alpha: float = 0.2,
                 lre_topk: int = 0,
                 lre_d_rel: int = 64):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

        self.n_vars = n_vars
        self.use_tca = bool(use_tca)
        self.tca_use_lagmix = bool(tca_use_lagmix)

        if self.use_tca:
            self.tca_core = TemporalChannelAdapter(n_vars, reduction_factor=tca_reduction_factor)

            if self.tca_use_lagmix:
                base_adapter = EncoderLayer._BaseTCAAdapter(self.tca_core, n_vars)
                self.tca_wrapper = LagAwareTCAWrapperSchemeB(
                    base_tca=base_adapter,
                    d_model=d_model,
                    d_rel=int(lre_d_rel),
                    topk=int(lre_topk),
                    alpha=float(tca_lagmix_alpha),
                    normalize_sim=True
                )
            else:
                self.tca_wrapper = None

    def forward(self, x, attn_mask=None):
        attn_out, attn = self.attention(x, x, x, attn_mask=attn_mask)

        if self.use_tca:
            if self.tca_use_lagmix:
                bs_x_nvars, N, D = attn_out.shape
                B = bs_x_nvars // self.n_vars
                E = attn_out.view(B, self.n_vars, N, D)
                E = self.tca_wrapper(E)
                attn_out = E.view(B * self.n_vars, N, D)
            else:
                attn_out = self.tca_core(attn_out)

        x = x + self.dropout(attn_out)
        y = self.norm1(x)
        ffn_out = self.conv2(self.dropout(self.activation(self.conv1(y.transpose(-1, 1)))))
        ffn_out = ffn_out.transpose(-1, 1)
        x = y + self.dropout(ffn_out)
        return self.norm2(x), attn

class Encoder(nn.Module):
    def __init__(self, attn_layers, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        attns = []
        for attn_layer in self.attn_layers:
            x, attn = attn_layer(x, attn_mask=attn_mask)
            attns.append(attn)
        if self.norm is not None:
            x = self.norm(x)
        return x, attns

class ComplexLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias

        self.weight_r = nn.Parameter(torch.Tensor(out_features, in_features))
        self.weight_i = nn.Parameter(torch.Tensor(out_features, in_features))

        if bias:
            self.bias_r = nn.Parameter(torch.Tensor(out_features))
            self.bias_i = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias_r', None)
            self.register_parameter('bias_i', None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight_r, a=5 ** 0.5)
        nn.init.kaiming_uniform_(self.weight_i, a=5 ** 0.5)
        if self.bias:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight_r)
            bound = 1 / (fan_in ** 0.5) if fan_in > 0 else 0
            nn.init.uniform_(self.bias_r, -bound, bound)
            nn.init.uniform_(self.bias_i, -bound, bound)

    def forward(self, x):
        x_real, x_imag = x.real, x.imag

        out_real = F.linear(x_real, self.weight_r) - F.linear(x_imag, self.weight_i)
        out_imag = F.linear(x_real, self.weight_i) + F.linear(x_imag, self.weight_r)

        if self.bias:
            out_real += self.bias_r
            out_imag += self.bias_i

        return torch.complex(out_real, out_imag)

    def extra_repr(self):
        return f'in_features={self.in_features}, out_features={self.out_features}, bias={self.bias}'

class PrePatchTimeFreqFusion(nn.Module):
    def __init__(self, seq_len, n_vars):
        super().__init__()
        self.seq_len = seq_len
        freq_dim = seq_len // 2 + 1

        self.complex_linear = ComplexLinear(freq_dim, freq_dim)

        self.fusion_norm = nn.LayerNorm(seq_len)

    def forward(self, x):
        x_time = x

        x_ft = torch.fft.rfft(x, dim=-1, norm='ortho')

        x_ft_processed = self.complex_linear(x_ft)

        x_freq = torch.fft.irfft(x_ft_processed, n=self.seq_len, dim=-1, norm='ortho')

        x_fused = self.fusion_norm(x_time + x_freq)

        return x_fused

class FrequencyBlock(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.complex_linear = ComplexLinear(d_model, d_model)

    def forward(self, x):
        x_ft = torch.fft.rfft(x, dim=1, norm='ortho')

        x_ft_real = torch.fft.rfft(x.real, dim=1, norm='ortho')
        x_ft_imag = torch.fft.rfft(x.imag, dim=1, norm='ortho') if x.is_complex() else None

        if x_ft_imag is not None:
            x_ft = torch.complex(x_ft_real, x_ft_imag)
        else:
            x_ft = x_ft_real

        real_part = F.linear(x_ft.real, self.complex_linear.weight_r)
        imag_part = F.linear(x_ft.imag, self.complex_linear.weight_r)
        x_ft_processed = torch.complex(real_part, imag_part)
        x_processed = torch.fft.irfft(x_ft_processed, n=x.size(1), dim=1, norm='ortho')
        return x_processed

class HybridEncoder(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout, activation, e_layers, factor,
                 use_tca, n_vars, tca_reduction_factor,
                 tca_use_lagmix: bool = False,
                 tca_lagmix_alpha: float = 0.2,
                 lre_topk: int = 0,
                 lre_d_rel: int = 64):
        super().__init__()
        self.time_encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, factor, attention_dropout=dropout, output_attention=True),
                        d_model, n_heads),
                    d_model, n_vars, d_ff, dropout=dropout, activation=activation,
                    use_tca=use_tca, tca_reduction_factor=tca_reduction_factor,
                    tca_use_lagmix=tca_use_lagmix,
                    tca_lagmix_alpha=tca_lagmix_alpha,
                    lre_topk=lre_topk,
                    lre_d_rel=lre_d_rel
                ) for _ in range(e_layers)
            ],
            norm_layer=nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(d_model), Transpose(1, 2))
        )
        self.freq_block = FrequencyBlock(d_model)
        self.fusion_norm = nn.LayerNorm(d_model)

    def forward(self, x, attn_mask=None):
        time_output, attns = self.time_encoder(x, attn_mask=attn_mask)
        freq_output = self.freq_block(x)
        output = self.fusion_norm(time_output + freq_output)
        return output, attns

class HierarchicalBlock(nn.Module):
    def __init__(self, patch_len, stride, d_model, dropout, encoder_module):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.projection = nn.Linear(patch_len * d_model, d_model)
        self.pos_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)
        self.encoder_module = encoder_module

    def forward(self, x):
        x_unfolded = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        x_permuted = x_unfolded.permute(0, 1, 3, 2)
        x_flattened = torch.flatten(x_permuted, start_dim=2)
        x_projected = self.projection(x_flattened)
        x_out = self.dropout(x_projected + self.pos_embedding(x_projected))
        x_out, attns = self.encoder_module(x_out)
        return x_out, attns

class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        self.use_hierarchical_patching = getattr(configs, 'use_hierarchical_patching', False)
        self.use_freq_processing = getattr(configs, 'use_freq_processing', False)
        self.use_tca = getattr(configs, 'use_tca', False)
        self.tca_reduction_factor = getattr(configs, 'tca_reduction_factor', 4)
        self.use_pre_patch_freq_fusion = getattr(configs, 'use_pre_patch_freq_fusion', False)

        self.tca_use_lagmix = getattr(configs, 'tca_use_lagmix', False)
        self.tca_lagmix_alpha = getattr(configs, 'tca_lagmix_alpha', 0.2)
        self.lre_topk = getattr(configs, 'lre_topk', 0)
        self.lre_d_rel = getattr(configs, 'lre_d_rel', 64)

        self.use_attn_l_reg = getattr(configs, 'use_attn_l_reg', False)
        self.attn_l_reg_alphas = getattr(configs, 'attn_l_reg_alphas', [])

        if self.use_pre_patch_freq_fusion:
            self.pre_patch_fusion = PrePatchTimeFreqFusion(configs.seq_len, configs.enc_in)

        self.patch_embedding = PatchEmbedding(
            configs.d_model, configs.patch_len, configs.stride, configs.stride, configs.dropout
        )

        if self.use_freq_processing:
            self.encoder = HybridEncoder(
                d_model=configs.d_model, n_heads=configs.n_heads, d_ff=configs.d_ff,
                dropout=configs.dropout, activation=configs.activation,
                e_layers=configs.e_layers, factor=configs.factor,
                use_tca=self.use_tca, n_vars=self.n_vars, tca_reduction_factor=self.tca_reduction_factor,
                tca_use_lagmix=self.tca_use_lagmix,
                tca_lagmix_alpha=self.tca_lagmix_alpha,
                lre_topk=self.lre_topk,
                lre_d_rel=self.lre_d_rel
            )
        else:
            self.encoder = Encoder(
                [
                    EncoderLayer(
                        AttentionLayer(
                            FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                          output_attention=True),
                            configs.d_model, configs.n_heads
                        ),
                        configs.d_model, self.n_vars, configs.d_ff,
                        dropout=configs.dropout, activation=configs.activation,
                        use_tca=self.use_tca, tca_reduction_factor=self.tca_reduction_factor,
                        tca_use_lagmix=self.tca_use_lagmix,
                        tca_lagmix_alpha=self.tca_lagmix_alpha,
                        lre_topk=self.lre_topk,
                        lre_d_rel=self.lre_d_rel
                    ) for _ in range(configs.e_layers)
                ],
                norm_layer=nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(configs.d_model), Transpose(1, 2))
            )

        num_patches = int((configs.seq_len - configs.patch_len) / configs.stride + 2)

        if self.use_hierarchical_patching:
            self.hierarchical_layers = nn.ModuleList()
            h_patch_len = configs.hierarchical_patch_len
            h_stride = configs.hierarchical_stride

            for _ in range(configs.num_hierarchical_layers):
                if self.use_freq_processing:
                    hier_encoder = HybridEncoder(
                        d_model=configs.d_model, n_heads=configs.n_heads, d_ff=configs.d_ff,
                        dropout=configs.dropout, activation=configs.activation,
                        e_layers=configs.e_layers, factor=configs.factor,
                        use_tca=self.use_tca, n_vars=self.n_vars, tca_reduction_factor=self.tca_reduction_factor,
                        tca_use_lagmix=self.tca_use_lagmix,
                        tca_lagmix_alpha=self.tca_lagmix_alpha,
                        lre_topk=self.lre_topk,
                        lre_d_rel=self.lre_d_rel
                    )
                else:
                    hier_encoder = Encoder(
                        [
                            EncoderLayer(
                                AttentionLayer(
                                    FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                                  output_attention=True),
                                    configs.d_model, configs.n_heads
                                ),
                                configs.d_model, self.n_vars, configs.d_ff,
                                dropout=configs.dropout, activation=configs.activation,
                                use_tca=self.use_tca, tca_reduction_factor=self.tca_reduction_factor,
                                tca_use_lagmix=self.tca_use_lagmix,
                                tca_lagmix_alpha=self.tca_lagmix_alpha,
                                lre_topk=self.lre_topk,
                                lre_d_rel=self.lre_d_rel
                            ) for _ in range(configs.e_layers)
                        ],
                        norm_layer=nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(configs.d_model), Transpose(1, 2))
                    )

                self.hierarchical_layers.append(
                    HierarchicalBlock(
                        patch_len=h_patch_len, stride=h_stride, d_model=configs.d_model,
                        dropout=configs.dropout, encoder_module=hier_encoder
                    )
                )
                num_patches = int((num_patches - h_patch_len) / h_stride + 1)

        self.head_nf = configs.d_model * num_patches
        self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len,
                                head_dropout=configs.dropout)

    def _calculate_reg_loss(self, attns):
        if not self.use_attn_l_reg or not attns:
            return 0.0
        reg_loss = 0.0
        num_attn_layers = len(attns)
        if not self.attn_l_reg_alphas:
            print("Warning: Attn-L-Reg is enabled, but --attn_l_reg_alphas is empty. No regularization will be applied.")
            return 0.0
        alphas = self.attn_l_reg_alphas
        if len(alphas) == 1:
            alphas = alphas * num_attn_layers
        if len(alphas) != num_attn_layers:
            print(f"Warning: Mismatch between number of alphas ({len(alphas)}) and attention layers ({num_attn_layers}).")
        for i, attn_map in enumerate(attns):
            if i < len(alphas) and attn_map is not None:
                alpha = alphas[i]
                reg_loss += alpha * torch.norm(attn_map, p=1)
        return reg_loss

    def _process_input(self, x_enc, mask=None):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        x_enc_permuted = x_enc.permute(0, 2, 1)
        if self.use_pre_patch_freq_fusion:
            x_enc_permuted = self.pre_patch_fusion(x_enc_permuted)

        enc_out, n_vars = self.patch_embedding(x_enc_permuted)
        enc_out, attns = self.encoder(enc_out)
        all_attns = attns if attns is not None else []

        if self.use_hierarchical_patching:
            for layer in self.hierarchical_layers:
                enc_out, hier_attns = layer(enc_out)
                if hier_attns is not None:
                    all_attns.extend(hier_attns)

        return enc_out, n_vars, means, stdev, all_attns

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        enc_out, n_vars, means, stdev, attns = self._process_input(x_enc)
        dec_out = self.head(enc_out)
        dec_out = dec_out.permute(0, 2, 1)
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out, attns

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out, attns = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        dec_out = dec_out[:, -self.pred_len:, :]
        reg_loss = self._calculate_reg_loss(attns)
        return dec_out, reg_loss