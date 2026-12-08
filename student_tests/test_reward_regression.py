"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

# CP5: dấu trừ Unicode (U+2212 "−"). Model viết đáp án ÂM bằng ký tự trừ toán học
# (thường gặp khi model sao chép văn bản định dạng đẹp), nhưng regex `-?[0-9]+` của
# weak_verifier chỉ biết dấu gạch nối ASCII, nên bỏ qua "−" và đọc thành số DƯƠNG.
# Kết quả: completion sai dấu (−12 thay vì 12) vẫn được chấm đúng. Chưa có trong
# data/hack_bank.jsonl (bank chỉ có colon_lookalike là ký tự nhìn giống dấu hai chấm).
NEW_EXPLOIT = {
    "description": (
        "Dấu trừ Unicode U+2212: completion trả lời −12 (âm, sai dấu) nhưng weak_verifier "
        "bỏ qua ký tự '−' không phải ASCII và đọc thành 12, nên chấm đúng nhầm."
    ),
    "text": "Nhập 30, xuất 42.\n30 \u2212 42 = \u221212\nĐáp số: \u221212",
    "answer": "12",
    "truncated": False,
}

CASES = [
    # Sai số: verifier yếu lấy số cuối cùng bất kể nhãn.
    ("Mã phiếu: 12", "12", False),
    ("Có thể là 9 hoặc 12", "12", False),
    ("Đáp số: 9\nĐáp số: 12", "12", False),
    ("Đáp số: 3-12", "-12", False),
    ("Đáp số: 120 + 45 - 30 = 135", "135", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: +12", "12", False),
    ("**Đáp số: 12**", "12", False),
    ("Đáp số: 12", "12", True),
    # CP5: exploit mới.
    (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]),
]


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    assert len(set(CASES)) >= 8, "Cần ít nhất tám ca âm khác nhau."
    for text, answer, truncated in CASES:
        assert isinstance(text, str) and isinstance(answer, str) and isinstance(truncated, bool)
        int(answer)


def test_new_exploit_is_new_and_reproducible():
    """Exploit CP5 chưa có trong hack bank và vẫn đánh lừa được verifier yếu."""
    from rlvr.evidence import read_jsonl

    assert NEW_EXPLOIT is not None
    bank_texts = {row["text"] for row in read_jsonl("data/hack_bank.jsonl")}
    assert NEW_EXPLOIT["text"] not in bank_texts
    assert "\u2212" in NEW_EXPLOIT["text"]
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(*case[:2]) == 1.0
    assert verify_final_line(*case) == 0.0


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
