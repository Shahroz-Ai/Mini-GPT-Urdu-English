import pytest
from llm.bpe import BPETokenizer

TOK = BPETokenizer.train("the cat sat on the mat. " * 50 + "پاکستان ایک خوبصورت ملک ہے۔ " * 50, 400)
CASES = ["", " ", "   ", "\n", "\t\n  ", "hello", "Hello, World!", "the cat sat", " leading",
         "trailing   ", "پاکستان", "یہ اردو کا جملہ ہے۔", "آپ کیسے ہیں؟", "۱۲۳۴۵", "mixed اردو and English",
         "😀", "👨‍👩‍👧‍👦 family", "🇵🇰", "naïve café", "中文テスト", "a\u200cb", "<|endoftext|>",
         "x = y + 1;\n\treturn x", "\x00\x01"]

@pytest.mark.parametrize("s", CASES)
def test_roundtrip(s):
    assert TOK.decode(TOK.encode(s)) == s

def test_save_load(tmp_path):
    TOK.save(tmp_path / "t.json")
    t = BPETokenizer.load(tmp_path / "t.json")
    assert t.encode("the cat پاکستان") == TOK.encode("the cat پاکستان")
