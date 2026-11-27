"""
Data loading, shard merging, text cleaning, and vocabulary utilities
for the Combined Corpus fake news classification task.
"""

from __future__ import annotations

import csv
import glob
import io
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import ftfy
import numpy as np
import pandas as pd

csv.field_size_limit(sys.maxsize)

# Precompiled regexes
RE_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
RE_IP = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
RE_MULTI_SPACE = re.compile(r"\s+")
RE_BASIC_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?.,;:\-]")
RE_ALPHA_TOKEN = re.compile(r"[a-z0-9]+")

CONTRACTIONS = [
    (re.compile(r"\bwhat's\b", re.I), "what is"),
    (re.compile(r"\bthat's\b", re.I), "that is"),
    (re.compile(r"\bthere's\b", re.I), "there is"),
    (re.compile(r"\bhere's\b", re.I), "here is"),
    (re.compile(r"\bit's\b", re.I), "it is"),
    (re.compile(r"\bhe's\b", re.I), "he is"),
    (re.compile(r"\bshe's\b", re.I), "she is"),
    (re.compile(r"\bi'm\b", re.I), "i am"),
    (re.compile(r"\bcan't\b", re.I), "can not"),
    (re.compile(r"\bwon't\b", re.I), "will not"),
    (re.compile(r"\bain't\b", re.I), "is not"),
    (re.compile(r"n't\b", re.I), " not"),
    (re.compile(r"'re\b", re.I), " are"),
    (re.compile(r"'ve\b", re.I), " have"),
    (re.compile(r"'ll\b", re.I), " will"),
    (re.compile(r"'d\b", re.I), " would"),
    (re.compile(r"'s\b", re.I), ""),
]

# Standard English stopwords (aligned with NLTK English stopwords, self-contained fallback)
DEFAULT_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "you're",
    "you've", "you'll", "you'd", "your", "yours", "yourself", "yourselves", "he",
    "him", "his", "himself", "she", "she's", "her", "hers", "herself", "it",
    "it's", "its", "itself", "they", "them", "their", "theirs", "themselves",
    "what", "which", "who", "whom", "this", "that", "that'll", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for", "with",
    "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too",
    "very", "s", "t", "can", "will", "just", "don", "don't", "should", "should've",
    "now", "d", "ll", "m", "o", "re", "ve", "y", "ain", "aren", "aren't", "couldn",
    "couldn't", "didn", "didn't", "doesn", "doesn't", "hadn", "hadn't", "hasn",
    "hasn't", "haven", "haven't", "isn", "isn't", "ma", "mightn", "mightn't",
    "mustn", "mustn't", "needn", "needn't", "shan", "shan't", "shouldn",
    "shouldn't", "wasn", "wasn't", "weren", "weren't", "won", "won't", "wouldn",
    "wouldn't",
}


def merge_shards_to_df(shard_dir: str | Path, expected_rows: int | None = None) -> pd.DataFrame:
    """
    Merge numbered CSV shards following the homework specification:
    - Sort shards by filename (numerical suffix order).
    - Keep the header line of the first shard only; drop the first line of remaining shards.
    - Preserve raw newlines because news statements can span across shard boundaries.
    - Parse the merged text stream with csv.DictReader by column name (Statement, Label).
    """
    shard_paths = sorted(glob.glob(str(Path(shard_dir) / "*.csv")))
    if not shard_paths:
        raise FileNotFoundError(f"No CSV shards found in {shard_dir}")

    buf = io.StringIO()
    for idx, path in enumerate(shard_paths):
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as fp:
            if idx > 0:
                fp.readline()  # remove header of subsequent shards
            buf.write(fp.read())

    buf.seek(0)
    reader = csv.DictReader(buf)
    statements: List[str] = []
    labels: List[int] = []
    for row in reader:
        statements.append(row["Statement"] if row["Statement"] is not None else "")
        labels.append(int(str(row["Label"]).strip()))

    df = pd.DataFrame({"Statement": statements, "Label": labels})
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(
            f"Merged row count mismatch for {shard_dir}: got {len(df)}, expected {expected_rows}"
        )
    return df


def load_or_merge_corpus(data_root: str | Path, cache_dir: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load cached merged DataFrames or merge raw shards and verify counts (79,522 / 7,011)."""
    data_root = Path(data_root)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_cache = cache_dir / "train_merged.csv"
    test_cache = cache_dir / "test_merged.csv"

    if train_cache.exists() and test_cache.exists():
        train_df = pd.read_csv(train_cache, keep_default_na=False)
        test_df = pd.read_csv(test_cache, keep_default_na=False)
        train_df["Label"] = train_df["Label"].astype(int)
        test_df["Label"] = test_df["Label"].astype(int)
        assert len(train_df) == 79522, f"Unexpected train rows: {len(train_df)}"
        assert len(test_df) == 7011, f"Unexpected test rows: {len(test_df)}"
        return train_df, test_df

    train_df = merge_shards_to_df(data_root / "Train", expected_rows=79522)
    test_df = merge_shards_to_df(data_root / "Test", expected_rows=7011)
    train_df.to_csv(train_cache, index=False)
    test_df.to_csv(test_cache, index=False)
    return train_df, test_df


def _repair_mojibake(text: str) -> str:
    """Repair UTF-8-as-Latin1/CP1252 mojibake (e.g., â€™ -> ', â€œ -> ", â€” -> -)."""
    if "â" in text or "Ã" in text or "Â" in text:
        text = ftfy.fix_text(text)
    # Normalize curly quotes & dashes to standard ASCII
    text = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2014", " - ")
        .replace("\u2013", " - ")
        .replace("\u2026", " ... ")
        .replace("\u00a0", " ")
    )
    return text


def _expand_contractions(text: str) -> str:
    for pat, repl in CONTRACTIONS:
        text = pat.sub(repl, text)
    return text


_STEMMER = None


def _get_stemmer():
    global _STEMMER
    if _STEMMER is None:
        from nltk.stem import SnowballStemmer
        _STEMMER = SnowballStemmer("english")
    return _STEMMER


def tokenize_single(args: Tuple[str, str]) -> List[str]:
    """Tokenize a single article under one of four cleaning modes."""
    text, mode = args
    if not isinstance(text, str):
        text = ""

    if mode == "raw":
        # Minimal cleaning: lowercase + whitespace split (retains raw mojibake & attached punctuation)
        return text.lower().split()

    # Step 1: Repair encoding mojibake & normalize unicode punctuation
    text = _repair_mojibake(text)
    # Step 2: Replace URLs and IP addresses before punctuation handling
    text = RE_URL.sub(" urltoken ", text)
    text = RE_IP.sub(" iptoken ", text)
    text = text.lower()

    if mode == "fix_basic":
        # Light cleaning: fix mojibake + expand contractions + keep punctuation tokens & stopwords
        text = _expand_contractions(text)
        return RE_BASIC_TOKEN.findall(text)

    if mode == "alpha_clean":
        # Pure alphanumeric clean: fix mojibake + contractions + remove punctuation/non-ASCII, keep stopwords & forms
        text = _expand_contractions(text)
        return RE_ALPHA_TOKEN.findall(text)

    if mode == "paper_heavy":
        # Bug-fixed version of author's Clean_Texts.py:
        # fix mojibake + URL/IP + contractions + strip punct + remove stopwords & len<3 + Snowball stemming
        text = _expand_contractions(text)
        tokens = RE_ALPHA_TOKEN.findall(text)
        stemmer = _get_stemmer()
        return [
            stemmer.stem(w)
            for w in tokens
            if len(w) >= 3 and w not in DEFAULT_STOPWORDS
        ]

    raise ValueError(f"Unknown cleaning mode: {mode}")


def tokenize_corpus(texts: Sequence[str], mode: str, num_workers: int | None = None) -> List[List[str]]:
    """Parallel tokenization of a list of texts."""
    if num_workers is None:
        num_workers = min(16, max(1, (os.cpu_count() or 4) // 2))
    items = [(t, mode) for t in texts]
    if num_workers <= 1 or len(items) < 2000:
        return [tokenize_single(x) for x in items]
    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        return list(ex.map(tokenize_single, items, chunksize=500))


class Vocabulary:
    """Word-to-index vocabulary fitted strictly on training split tokens."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, max_size: int = 30000, min_freq: int = 2):
        self.max_size = max_size
        self.min_freq = min_freq
        self.word2idx = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.idx2word = [self.PAD_TOKEN, self.UNK_TOKEN]

    def fit(self, token_lists: Iterable[List[str]]) -> "Vocabulary":
        counter: Counter[str] = Counter()
        for toks in token_lists:
            counter.update(toks)
        for word, freq in counter.most_common(self.max_size - 2):
            if freq < self.min_freq:
                break
            self.word2idx[word] = len(self.idx2word)
            self.idx2word.append(word)
        return self

    def __len__(self) -> int:
        return len(self.idx2word)

    def encode_corpus(
        self,
        token_lists: Sequence[List[str]],
        max_len: int = 300,
        truncation: str = "head",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Encode tokenized articles into padded int32 arrays and true lengths.
        truncation: 'head' (first max_len tokens) or 'head_tail' (first half + last half).
        """
        n = len(token_lists)
        arr = np.zeros((n, max_len), dtype=np.int32)
        lengths = np.ones(n, dtype=np.int32)
        w2i = self.word2idx
        unk = 1

        half_head = max_len // 2
        half_tail = max_len - half_head

        for i, toks in enumerate(token_lists):
            if len(toks) > max_len:
                if truncation == "head":
                    sel = toks[:max_len]
                elif truncation == "head_tail":
                    sel = toks[:half_head] + toks[-half_tail:]
                else:
                    raise ValueError(f"Unknown truncation mode: {truncation}")
            else:
                sel = toks

            L = len(sel)
            if L == 0:
                # Keep length 1 with PAD/UNK to avoid zero-length pack_padded_sequence error
                arr[i, 0] = unk
                lengths[i] = 1
            else:
                arr[i, :L] = [w2i.get(w, unk) for w in sel]
                lengths[i] = L

        return arr, lengths
