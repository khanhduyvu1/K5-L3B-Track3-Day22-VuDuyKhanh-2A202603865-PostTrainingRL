"""S4 · Biến thể objective Dr. GRPO (Liu et al., 2025, "Understanding R1-Zero-Like Training").

Hai thay đổi so với GRPO:
  1. Advantage chỉ trừ trung bình nhóm, KHÔNG chia std (bỏ "difficulty bias": nhóm gần
     như toàn đúng/toàn sai có std nhỏ, chia std làm advantage của chúng bị phóng đại).
  2. Loss chia cho một hằng số (số completion x max_completion_length) thay vì độ dài
     từng completion (bỏ "length bias": GRPO chia theo độ dài nên completion sai mà dài
     bị phạt nhẹ hơn trên mỗi token).

Dùng lại group_advantages(scale="none") của rlvr/objectives.py.
"""

import math

from rlvr.objectives import group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_aggregate(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng độ dài.")
    if not per_token:
        return 0.0
    total = 0.0
    for losses, bits in zip(per_token, mask):
        if len(losses) != len(bits) or len(losses) > max_len:
            raise ValueError("Hàng loss/mask sai kích thước.")
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in losses):
            raise ValueError("Token loss phải hữu hạn.")
        total += sum(x for x, b in zip(losses, bits) if b == 1)
    return total / (len(per_token) * max_len)
