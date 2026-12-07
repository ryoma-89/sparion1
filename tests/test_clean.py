import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.clean import mask_pii, process, quality_ok, split_of, doc_hash  # noqa: E402


def test_pii():
    s = mask_pii("連絡先 taro.yamada@example.co.jp または 03-1234-5678 / +81 90-1234-5678")
    assert "example" not in s and "1234" not in s
    assert "[EMAIL]" in s and "[PHONE]" in s


def test_quality_lang():
    ja = "これは日本語の文章です。" * 30
    en = "This is a reasonably long English sentence about science. " * 10
    assert quality_ok(ja, "ja")[0]
    assert not quality_ok(ja, "en")[0]
    assert quality_ok(en, "en")[0]
    assert not quality_ok(en, "ja")[0]
    assert not quality_ok("短い", "ja")[0]


def test_repeat_lines():
    t = "\n".join(["同じ行です。同じ行です。同じ行です。"] * 20)
    assert quality_ok(t, "ja") == (False, "dup_lines")


def test_split_deterministic():
    h = doc_hash("abc")
    assert split_of(h) == split_of(doc_hash("abc"))
    vals = sum(split_of(doc_hash(str(i))) == "val" for i in range(20000))
    assert 50 < vals < 150


def test_process():
    out, why = process("  " + "日本語のテキスト。" * 40 + "\r\n\r\n\r\n", "ja")
    assert why == "ok" and out.startswith("日本語")


