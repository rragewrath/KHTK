"""Giữ hai vector sau encoder và dùng attention để điều chỉnh từng vector."""

from torch import Tensor

from .attention_fusion import AttentionFusion


class ResidualAttentionFusion(AttentionFusion):
    """Cộng phần điều chỉnh (w_i - 0.5) * z_i vào từng nhánh của Early Fusion.

    Khi attention chia đều, đầu ra bằng đúng phép ghép [lâm sàng, MRI].
    Hệ số nhân mỗi nhánh nằm trong [0.5, 1.5]. return_weights trả về
    hai trọng số softmax trước khi cộng đường tắt.
    """

    def __init__(self, embedding_dim: int = 8):
        super().__init__(embedding_dim)
        self.output_dim = 2 * embedding_dim

    def _combine(self, tokens: Tensor, weights: Tensor) -> Tensor:
        residual = (weights - 0.5).unsqueeze(-1) * tokens
        return (tokens + residual).flatten(start_dim=1)
