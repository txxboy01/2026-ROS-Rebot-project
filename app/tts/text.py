"""읽을 문장 다듬기와 나누기."""
from __future__ import annotations

import re

_OBJ_ID = re.compile(r"obj_\d+", re.IGNORECASE)        # LLM이 실수로 말한 물체 id ("obj_3을")
_MARKDOWN = re.compile(r"[*_`#>|~]+")
_SPACES = re.compile(r"\s+")
_SENTENCE_END = re.compile(r"(?<=[.!?…。])\s+|\n+")
_SOFT_BREAK = re.compile(r"(?<=[,，、;:])\s*")


def clean(text: str) -> str:
    """소리로 읽기 어색한 것을 지운다. 클로바는 괄호 안 글자를 읽지 않으므로 그대로 둔다."""
    text = _OBJ_ID.sub("", text)
    text = _MARKDOWN.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def split_sentences(text: str, max_len: int = 200) -> list[str]:
    """문장 단위로 나눈다. 한 문장이 max_len보다 길면 쉼표, 그다음 띄어쓰기에서 자른다.

    첫 문장을 먼저 합성해 바로 재생하면 첫 소리까지 시간이 줄어든다.
    """
    out: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= max_len:
            out.append(sentence)
            continue
        out.extend(_split_long(sentence, max_len))
    return out


def _split_long(sentence: str, max_len: int) -> list[str]:
    pieces: list[str] = []
    buf = ""
    for part in _SOFT_BREAK.split(sentence):
        for word in _words_fitting(part, max_len):
            candidate = f"{buf} {word}".strip() if buf else word
            if len(candidate) <= max_len:
                buf = candidate
            else:
                pieces.append(buf)
                buf = word
    if buf:
        pieces.append(buf)
    return pieces


def _words_fitting(part: str, max_len: int) -> list[str]:
    words: list[str] = []
    for w in part.split():
        while len(w) > max_len:          # 띄어쓰기 없이 아주 긴 덩어리
            words.append(w[:max_len])
            w = w[max_len:]
        if w:
            words.append(w)
    return words
