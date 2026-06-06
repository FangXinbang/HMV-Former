import torch
import torch.nn as nn

__all__ = ["LagRelationshipExtractor", "LagAwareTCAWrapperSchemeB"]

class LagRelationshipExtractor(nn.Module):
    def __init__(self, d_model: int, d_rel: int = 64, topk: int = 0):
        super().__init__()
        self.topk = int(topk)
        self.rel_mlp = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_rel)
        )
        self.fuse = nn.Linear(d_model + d_rel, d_model)

    @staticmethod
    def _topk_mask(sim: torch.Tensor, k: int) -> torch.Tensor:
        B, C, _ = sim.shape
        if k <= 0 or k >= C:
            return torch.ones_like(sim, dtype=torch.bool)
        _, topi = torch.topk(sim, k=k, dim=-1)
        mask = torch.zeros_like(sim, dtype=torch.bool)
        mask.scatter_(dim=-1, index=topi, value=True)
        return mask

    def forward(self, HL: torch.Tensor) -> torch.Tensor:
        B, C, D = HL.shape

        Hsrc = HL.unsqueeze(2).expand(-1, -1, C, -1)
        Htgt = HL.unsqueeze(1).expand(-1, C, -1, -1)
        pair = torch.cat([Hsrc, Htgt], dim=-1)

        if self.topk and self.topk < C:
            denom = (HL.norm(dim=-1, keepdim=True) * HL.norm(dim=-1, keepdim=True).transpose(1, 2) + 1e-6)
            sim = torch.einsum('bcd,bed->bce', HL, HL) / denom
            mask = self._topk_mask(sim, self.topk)
            pair = pair * mask.unsqueeze(-1)

        Hrel = self.rel_mlp(pair)
        Hrel_aggr = Hrel.sum(dim=2)

        fused = self.fuse(torch.cat([HL, Hrel_aggr], dim=-1))
        return fused


class LagAwareTCAWrapperSchemeB(nn.Module):
    def __init__(self,
                 base_tca: nn.Module,
                 d_model: int,
                 d_rel: int = 64,
                 topk: int = 0,
                 alpha: float = 0.2,
                 normalize_sim: bool = True):
        super().__init__()
        self.base_tca = base_tca
        self.lre = LagRelationshipExtractor(d_model=d_model, d_rel=int(d_rel), topk=int(topk))
        self.alpha = float(alpha)
        self.normalize_sim = bool(normalize_sim)
        self.eps = 1e-6

    def _build_affinity(self, H_hat: torch.Tensor) -> torch.Tensor:
        B, C, D = H_hat.shape
        if self.normalize_sim:
            Hn = H_hat / (H_hat.norm(dim=-1, keepdim=True) + self.eps)
            S = torch.matmul(Hn, Hn.transpose(1, 2))
        else:
            S = torch.matmul(H_hat, H_hat.transpose(1, 2)) / (D ** 0.5)
        A = torch.softmax(S, dim=-1)
        return A

    def forward(self, E: torch.Tensor) -> torch.Tensor:
        assert E.dim() == 4, f"Expected E as [B,C,N,D], got {tuple(E.shape)}"
        B, C, N, D = E.shape

        E_tca = self.base_tca(E) if self.base_tca is not None else E

        HL = E.mean(dim=2)

        H_hat = self.lre(HL)

        A = self._build_affinity(H_hat)

        E_mix = torch.einsum('bij,bjnd->bind', A, E)

        out = E_tca + self.alpha * E_mix
        return out