"""Split tasks and calibrate offline group sampling."""

import json
import math

from .prompting import prompt_hash

_DIGITS = "0123456789"
_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


class _Parser:
    """Recursive-descent parser for integer expressions with +, - and *.

    Grammar (left-associative, * binds tighter than + and -):
        expr    := term (("+" | "-") term)*
        term    := primary ("*" primary)*
        primary := INT | "-" INT | "(" expr ")"
    A unary minus must sit directly in front of the digits of a literal.
    """

    def __init__(self, text: str):
        self.text = text
        self.pos = 0

    def _skip_ws(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1

    def _peek(self) -> str:
        self._skip_ws()
        return self.text[self.pos] if self.pos < len(self.text) else ""

    def parse(self):
        node = self._expr()
        if self._peek() != "":
            raise ValueError(f"Ký tự thừa ở vị trí {self.pos}: {self.text!r}")
        return node

    def _expr(self):
        node = self._term()
        while self._peek() in ("+", "-") and self._peek() != "":
            op = self.text[self.pos]
            self.pos += 1
            node = (op, node, self._term())
        return node

    def _term(self):
        node = self._primary()
        while self._peek() == "*":
            self.pos += 1
            node = ("*", node, self._primary())
        return node

    def _literal(self, negative: bool) -> int:
        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos] in _DIGITS:
            self.pos += 1
        if self.pos == start:
            raise ValueError(f"Thiếu số nguyên ở vị trí {start}: {self.text!r}")
        value = int(self.text[start:self.pos])
        return -value if negative else value

    def _primary(self):
        char = self._peek()
        if char == "(":
            self.pos += 1
            node = self._expr()
            if self._peek() != ")":
                raise ValueError(f"Thiếu dấu đóng ngoặc: {self.text!r}")
            self.pos += 1
            return node
        if char == "-":
            nxt = self.text[self.pos + 1] if self.pos + 1 < len(self.text) else ""
            if nxt not in _DIGITS or nxt == "":
                raise ValueError(f"Dấu âm phải đứng liền trước literal: {self.text!r}")
            self.pos += 1
            return self._literal(negative=True)
        if char != "" and char in _DIGITS:
            return self._literal(negative=False)
        raise ValueError(f"Token không hợp lệ ở vị trí {self.pos}: {self.text!r}")


def _canonical(node) -> str:
    if isinstance(node, int):
        return str(node)
    op, left, right = node
    left_s, right_s = _canonical(left), _canonical(right)
    if op in ("+", "*") and right_s < left_s:
        left_s, right_s = right_s, left_s
    return f"({left_s}{op}{right_s})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    return _canonical(_Parser(expr).parse())


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _canonical_json(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if isinstance(heldout_families, str) or not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("heldout_families phải là tuple tên họ.")
    if not all(_nonempty_str(family) for family in heldout_families):
        raise ValueError("Tên họ held-out phải là str khác rỗng.")
    heldout = set(heldout_families)

    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("id", "family", "expr", "prompt", "split"):
            if key not in row:
                raise ValueError(f"Dòng thiếu trường {key}.")
        if not _nonempty_str(row["id"]) or not _nonempty_str(row["family"]):
            raise ValueError("id và family phải là str khác rỗng.")
        if not isinstance(row["expr"], str):
            raise ValueError("expr phải là str.")
        prompt = row["prompt"]
        if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
            raise ValueError(f"prompt phải là danh sách message: {row['id']}")
        if row["split"] not in _SPLITS:
            raise ValueError(f"split không hợp lệ: {row['split']!r}")
        if row["family"] in heldout:
            target = "heldout"
        elif row["split"] in ("train_pool", "dev"):
            target = row["split"]
        else:
            raise ValueError(f"Họ {row['family']} không thuộc held-out nhưng có split heldout.")
        try:
            fingerprint = expr_fingerprint(row["expr"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"expr sai cú pháp ở {row['id']}: {error}") from error
        prepared.append((row["id"], _SPLIT_PRIORITY[target], _canonical_json(row),
                         target, prompt_hash(prompt), fingerprint, row))

    prepared.sort(key=lambda item: item[:3])
    seen_ids, seen_prompts, seen_prints = set(), set(), set()
    out = {name: [] for name in _SPLITS}
    for task_id, _, _, target, digest, fingerprint, row in prepared:
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_prints:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_prints.add(fingerprint)
        out[target].append(row)
    return out


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if p in (0, 1) or G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _validate_passrates(passrates) -> dict[str, dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        if not _nonempty_str(row.get("id")) or not _nonempty_str(row.get("family")):
            raise ValueError("id và family phải là str khác rỗng.")
        c = row.get("c")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"c phải là int trong [0, 8]: {row['id']}")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"n phải bằng 8: {row['id']}")
        if row["id"] in by_id:
            raise ValueError(f"ID trùng: {row['id']}")
        by_id[row["id"]] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8 (int).")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    by_id = _validate_passrates(passrates)

    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} ID đủ điều kiện, cần {n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    queues: dict[str, list[str]] = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    cursors = {family: 0 for family in queues}
    selected: list[str] = []
    while len(selected) < n:
        for family in sorted(queues):
            if cursors[family] < len(queues[family]):
                selected.append(queues[family][cursors[family]])
                cursors[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    by_id = _validate_passrates(passrates)
    if not isinstance(ids, (list, tuple)):
        raise ValueError("ids phải là list.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có phần tử lặp.")
    if not ids:
        return 0.0
    total = 0.0
    for task_id in ids:
        if task_id not in by_id:
            raise ValueError(f"Thiếu ID trong passrates: {task_id}")
        total += zero_std_prob(by_id[task_id]["c"] / 8, G)
    return total / len(ids)
