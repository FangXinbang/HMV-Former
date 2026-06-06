import torch
import torch.nn as nn
import torch.nn.functional as F


class IEBlock(nn.Module):
    def __init__(self, input_dim, hid_dim, output_dim, num_node):
        super(IEBlock, self).__init__()

        self.input_dim = input_dim
        self.hid_dim = hid_dim
        self.output_dim = output_dim
        self.num_node = num_node

        self._build()

    def _build(self):
        self.spatial_proj = nn.Sequential(
            nn.Linear(self.input_dim, self.hid_dim),
            nn.LeakyReLU(),
            nn.Linear(self.hid_dim, self.hid_dim // 4)
        )

        self.channel_proj = nn.Linear(self.num_node, self.num_node)
        torch.nn.init.eye_(self.channel_proj.weight)

        self.output_proj = nn.Linear(self.hid_dim // 4, self.output_dim)

    def forward(self, x):
        x = self.spatial_proj(x.permute(0, 2, 1))
        # Note: Original code had x.permute(0, 2, 1) + self.channel_proj(x.permute(0, 2, 1))
        # Assuming the second permute was intended for the channel_proj input
        x = x.permute(0, 2, 1) + self.channel_proj(x)  # Apply channel_proj on [B, N, H]
        x = self.output_proj(x.permute(0, 2, 1))  # Back to [B, H, N] for output projection

        x = x.permute(0, 2, 1)  # Final permute back to [B, N, Out]

        return x


class Model(nn.Module):
    """
    LightTS
    Paper link: https://arxiv.org/abs/2207.01186
    """

    def __init__(self, configs, chunk_size=24):
        """
        chunk_size: int, reshape T into [num_chunks, chunk_size]
        """
        super(Model, self).__init__()
        # self.task_name = configs.task_name # <-- [REMOVED]
        self.seq_len = configs.seq_len

        # [MODIFIED]: Removed if/else logic, fixed to pred_len
        self.pred_len = configs.pred_len

        # [MODIFIED]: Removed if/else logic, fixed chunk_size for forecast
        self.chunk_size = min(configs.pred_len, configs.seq_len, chunk_size)

        # Padding logic remains the same
        padded_seq_len = self.seq_len
        if self.seq_len % self.chunk_size != 0:
            padded_seq_len += (self.chunk_size - self.seq_len % self.chunk_size)
        self.num_chunks = padded_seq_len // self.chunk_size
        self.padded_seq_len = padded_seq_len  # Store padded length if needed later

        self.d_model = configs.d_model
        self.enc_in = configs.enc_in
        self.dropout = configs.dropout  # Keep dropout if used elsewhere, although classification dropout removed

        # [REMOVED] classification specific layers
        # if self.task_name == 'classification':
        #     self.act = F.gelu
        #     self.dropout = nn.Dropout(configs.dropout)
        #     self.projection = nn.Linear(configs.enc_in * configs.seq_len, configs.num_class)

        self._build()

    def _build(self):
        self.layer_1 = IEBlock(
            input_dim=self.chunk_size,
            hid_dim=self.d_model // 4,
            output_dim=self.d_model // 4,
            num_node=self.num_chunks
        )

        self.chunk_proj_1 = nn.Linear(self.num_chunks, 1)

        self.layer_2 = IEBlock(
            input_dim=self.chunk_size,
            hid_dim=self.d_model // 4,
            output_dim=self.d_model // 4,
            num_node=self.num_chunks
        )

        self.chunk_proj_2 = nn.Linear(self.num_chunks, 1)

        self.layer_3 = IEBlock(
            input_dim=self.d_model // 2,
            hid_dim=self.d_model // 2,
            output_dim=self.pred_len,
            num_node=self.enc_in
        )

        self.ar = nn.Linear(self.padded_seq_len, self.pred_len)  # Use padded length for AR

    def encoder(self, x):
        B, T, N = x.size()

        # Apply padding if necessary before AR and chunking
        if T < self.padded_seq_len:
            padding = torch.zeros((B, self.padded_seq_len - T, N), device=x.device)
            x_padded = torch.cat([x, padding], dim=1)
        else:
            x_padded = x

        highway = self.ar(x_padded.permute(0, 2, 1))
        highway = highway.permute(0, 2, 1)

        # Use padded sequence length for reshaping
        # continuous sampling
        x1 = x_padded.reshape(B, self.num_chunks, self.chunk_size, N)
        x1 = x1.permute(0, 3, 2, 1)  # [B, N, chunk_size, num_chunks]
        x1 = x1.reshape(-1, self.chunk_size, self.num_chunks)  # [B*N, chunk_size, num_chunks]
        x1 = self.layer_1(x1)  # Output: [B*N, chunk_size, D/4]
        x1 = self.chunk_proj_1(x1.permute(0, 2, 1)).squeeze(
            dim=-1)  # Input: [B*N, D/4, num_chunks] -> Output: [B*N, D/4]

        # interval sampling
        x2 = x_padded.reshape(B, self.num_chunks, self.chunk_size,
                              N)  # Reshape to ensure correct interval sampling view
        x2 = x2.permute(0, 3, 1, 2)  # [B, N, num_chunks, chunk_size]
        x2 = x2.reshape(-1, self.num_chunks, self.chunk_size)  # [B*N, num_chunks, chunk_size]
        # IEBlock expects [Batch, Num Nodes, Features] -> [B*N, num_chunks, chunk_size]
        # It seems layer_2 expects [Batch, chunk_size, num_chunks] like layer_1, let's adjust the input view
        x2_reshaped_for_layer2 = x_padded.reshape(B, self.num_chunks, self.chunk_size, N).permute(0, 3, 1, 2).reshape(
            -1, self.num_chunks, self.chunk_size).permute(0, 2, 1)  # [B*N, chunk_size, num_chunks]
        x2 = self.layer_2(x2_reshaped_for_layer2)  # Output: [B*N, chunk_size, D/4]
        x2 = self.chunk_proj_2(x2.permute(0, 2, 1)).squeeze(
            dim=-1)  # Input: [B*N, D/4, num_chunks] -> Output: [B*N, D/4]

        x3 = torch.cat([x1, x2], dim=-1)  # [B*N, D/2]

        x3 = x3.reshape(B, N, -1)  # [B, N, D/2]
        # IEBlock layer_3 expects [Batch, Num Nodes, Features] -> [B, N, D/2]
        out = self.layer_3(x3)  # Output: [B, N, pred_len]

        out = out.permute(0, 2, 1)  # [B, pred_len, N]
        out = out + highway
        return out

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        return self.encoder(x_enc)

    # [REMOVED] def imputation(...)
    # [REMOVED] def anomaly_detection(...)
    # [REMOVED] def classification(...)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # [MODIFIED]: Removed all task_name checks, fixed to forecast logic
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]  # [B, L, D]