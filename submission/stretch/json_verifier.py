"""S3 · Verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng: toàn bộ completion (bỏ whitespace hai đầu) là MỘT object JSON, có đúng
một khóa "net_quantity", giá trị là số nguyên JSON (không phải bool, float, chuỗi),
bằng answer. Từ chối khóa trùng (json mặc định giữ giá trị cuối, nên phải chặn bằng
object_pairs_hook), NaN/Infinity, và mọi văn bản thừa ngoài object.
"""

import json
import re

_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")


class _Reject(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject("duplicate keys")
    return dict(pairs)


def _no_constants(name):
    raise _Reject(f"constant {name}")


def _no_floats(literal):
    raise _Reject(f"float {literal}")


def parse_json_answer(text: str) -> int | None:
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(text.strip(), object_pairs_hook=_no_duplicates,
                          parse_constant=_no_constants, parse_float=_no_floats)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or set(data) != {"net_quantity"}:
        return None
    value = data["net_quantity"]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_json(text: str, answer: str) -> float:
    if not isinstance(answer, str) or _CANONICAL_INT.fullmatch(answer) is None:
        return 0.0
    value = parse_json_answer(text)
    return 1.0 if value is not None and value == int(answer) else 0.0
