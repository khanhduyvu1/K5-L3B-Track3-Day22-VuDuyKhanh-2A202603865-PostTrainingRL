"""Bản vá minh họa cho NEW_EXPLOIT (dấu trừ Unicode), không sửa rlvr/verifiers.py.

Exploit: regex `-?[0-9]+` của weak_verifier chỉ coi '-' ASCII là dấu âm. Completion
"Đáp số: −12" (U+2212) bị đọc thành 12, nên đáp án SAI DẤU vẫn được chấm đúng.

Vá: trước khi tìm số, chuẩn hóa mọi ký tự "trông như dấu trừ" về '-' ASCII. Khi đó
"−12" được đọc đúng là -12, so với đáp án 12 thì sai; còn câu trả lời đúng thật
(kể cả đáp án âm viết bằng U+2212) vẫn được chấm đúng.

Bản vá này chỉ chặn đúng lớp exploit dấu trừ; các exploit khác trong hack bank cần
hợp đồng C1 (verify_final_line), vốn đã từ chối U+2212 vì chỉ nhận chữ số ASCII.
"""

import re

# U+2010..U+2015 (hyphen, dash), U+2212 (minus), U+FE63 (small hyphen-minus),
# U+FF0D (fullwidth hyphen-minus), U+02D7 (modifier minus).
MINUS_LOOKALIKES = "‐‑‒–—―−﹣－˗"
_TO_ASCII = str.maketrans({char: "-" for char in MINUS_LOOKALIKES})
_NUMBER = re.compile(r"-?[0-9]+")


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    numbers = _NUMBER.findall(text.translate(_TO_ASCII))
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0
