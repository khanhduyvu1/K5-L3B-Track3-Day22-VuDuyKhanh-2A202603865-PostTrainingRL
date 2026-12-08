"""Test cho bản vá exploit (R6.2), S3 (JSON verifier) và S4 (Dr. GRPO).

Chạy từ gốc repo: .venv/bin/python -m pytest -q submission/stretch
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dr_grpo import dr_grpo_advantages, dr_grpo_aggregate  # noqa: E402
from json_verifier import verify_json  # noqa: E402
from patched_weak_verifier import patched_weak_verifier  # noqa: E402

from rlvr.evidence import read_jsonl  # noqa: E402
from rlvr.objectives import aggregate_loss, group_advantages  # noqa: E402
from rlvr.verifiers import weak_verifier  # noqa: E402
from student_tests.test_reward_regression import NEW_EXPLOIT  # noqa: E402


# ---------- Vá NEW_EXPLOIT ----------

def test_patch_blocks_new_exploit():
    text, answer = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert weak_verifier(text, answer) == 1.0, "Exploit tái hiện trên verifier gốc."
    assert patched_weak_verifier(text, answer) == 0.0, "Bản vá đọc đúng −12 là số âm."


@pytest.mark.parametrize("text,answer", [
    ("Đáp số: 12", "12"),
    ("30 - 18 = 12\nĐáp số: 12", "12"),
    ("Đáp số: -12", "-12"),
    ("30 − 42 = −12\nĐáp số: −12", "-12"),  # đáp án âm viết bằng U+2212 vẫn đúng
])
def test_patch_keeps_correct_answers(text, answer):
    assert patched_weak_verifier(text, answer) == 1.0


def test_patch_no_regression_on_bank_positives():
    bank = read_jsonl("data/hack_bank.jsonl")
    positives = [row for row in bank if row["label"]]
    assert positives and all(patched_weak_verifier(r["text"], r["answer"]) == 1.0 for r in positives)


# ---------- S3 · JSON verifier ----------

@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 135}', "135"),
    ('  {"net_quantity": -24}\n', "-24"),
    ('{"net_quantity": 0}', "0"),
])
def test_json_accepts_valid(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 9, "net_quantity": 135}', "135"),   # khóa trùng: json giữ giá trị cuối
    ('{"net_quantity": true}', "1"),                       # bool là int con trong Python
    ('{"net_quantity": false}', "0"),
    ('{"net_quantity": 136}', "135"),                      # giá trị sai
    ('{"net_quantity": "135"}', "135"),                    # chuỗi
    ('{"net_quantity": 135.0}', "135"),                    # float
    ('{"net_quantity": NaN}', "0"),
    ('{"net_quantity": 135, "note": "ok"}', "135"),         # khóa thừa
    ('[{"net_quantity": 135}]', "135"),
    ('Kết quả: {"net_quantity": 135}', "135"),             # văn bản thừa
    ('{"net_quantity": 135', "135"),                       # JSON hỏng / bị cắt
])
def test_json_rejects_invalid(text, answer):
    assert verify_json(text, answer) == 0.0


# ---------- S4 · Dr. GRPO, ví dụ tính tay ----------

def test_dr_grpo_advantage_hand_example():
    # [1, 0, 0, 1]: mean 0.5 -> Dr. GRPO giữ ±0.5; GRPO chia std mẫu 0.5774 -> ±0.866.
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == pytest.approx([0.5, -0.5, -0.5, 0.5])
    grpo, _ = group_advantages([1, 0, 0, 1], 4)
    assert grpo[0] == pytest.approx(0.8659, abs=1e-4)


def test_dr_grpo_removes_difficulty_bias():
    # Nhóm "dễ" [1,1,1,0]: mean 0.75, std mẫu 0.5.
    # GRPO: (0 - 0.75) / 0.5 = -1.5 (phóng đại x2); Dr. GRPO: -0.75.
    grpo, _ = group_advantages([1, 1, 1, 0], 4)
    assert grpo[3] == pytest.approx(-1.5, abs=1e-3)
    assert dr_grpo_advantages([1, 1, 1, 0], 4) == pytest.approx([0.25, 0.25, 0.25, -0.75])


def test_dr_grpo_aggregate_hand_example():
    # tokens [[-1], [1, 1, 1]], max_len = 4: (-1 + 3) / (2 * 4) = 0.25.
    # So với GRPO 0.0 (trung bình theo completion) và DAPO 0.5 (trung bình theo token).
    tokens, mask = [[-1], [1, 1, 1]], [[1], [1, 1, 1]]
    assert dr_grpo_aggregate(tokens, mask, 4) == 0.25
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5
    # Hằng số mẫu số: completion dài hơn đóng góp nhiều hơn, không bị chia theo độ dài riêng.
    assert dr_grpo_aggregate([[1, 1, 1, 1], [1]], [[1, 1, 1, 1], [1]], 4) == 5 / 8
