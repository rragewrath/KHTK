"""Attention cộng với một query chung cho lâm sàng và MRI của từng người."""

import torch
from torch import Tensor, nn

from .attention_fusion import AttentionFusion


class AdditiveAttentionFusion(AttentionFusion):
    """Chấm điểm từng nguồn bằng vᵀ tanh(z_i + q), rồi lấy tổng có trọng số.

    Hai encoder đã đưa các vector z_i về cùng số chiều với q. Cả hai nguồn
    dùng chung vector v. Đầu ra giữ D chiều như AttentionFusion.
    """

    def __init__(self, embedding_dim: int = 8):
        super().__init__(embedding_dim)
        # Một bias chung cho hai điểm sẽ bị triệt tiêu trong softmax.
        self.score = nn.Linear(embedding_dim, 1, bias=False)

    def _scores(self, tokens: Tensor, query: Tensor) -> Tensor:
        hidden = torch.tanh(tokens + query.unsqueeze(1))
        return self.score(hidden).squeeze(-1)
