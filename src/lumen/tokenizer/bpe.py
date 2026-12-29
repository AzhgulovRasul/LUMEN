"""From-scratch byte-level BPE tokenizer built on ``tokenizers``."""

from __future__ import annotations

import heapq
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

from tokenizers import AddedToken, Regex, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Split
from tokenizers.pre_tokenizers import Sequence as PreTokenizerSequence
from tokenizers.trainers import BpeTrainer

SPECIAL_TOKENS: tuple[str, ...] = (
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|img_start|>",
    "<|img_row_break|>",
    "<|img_end|>",
    "<|think|>",
    "<|/think|>",
    "<|tool_call|>",
    "<|tool_result|>",
)

_PRETOKENIZE_PATTERN = r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+"
_PRETOKENIZE_RE = re.compile(_PRETOKENIZE_PATTERN)
_SPECIAL_SPLIT_RE = re.compile(
    "|".join(re.escape(token) for token in sorted(SPECIAL_TOKENS, key=len, reverse=True))
)


def _bytes_to_unicode() -> dict[int, str]:
    """Return GPT-2's invertible mapping from raw byte values (0..255) to printable chars."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    next_code = 0
    for byte_val in range(256):
        if byte_val not in bs:
            bs.append(byte_val)
            cs.append(256 + next_code)
            next_code += 1
    return dict(zip(bs, (chr(code) for code in cs), strict=True))


_BYTE_ENCODER: dict[int, str] = _bytes_to_unicode()


def _merge_symbols(symbols: tuple[str, ...], left: str, right: str, merged: str) -> tuple[str, ...]:
    out: list[str] = []
    i = 0
    n = len(symbols)
    while i < n:
        if i + 1 < n and symbols[i] == left and symbols[i + 1] == right:
            out.append(merged)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


def _word_pairs(symbols: tuple[str, ...]) -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for i in range(len(symbols) - 1):
        counts[(symbols[i], symbols[i + 1])] += 1
    return counts


def _train_byte_level_bpe(
    texts: Iterable[str],
    vocab_size: int,
) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """Train byte-level BPE ``(vocab, merges)`` from scratch with deterministic tie-breaking."""
    vocab: dict[str, int] = {token: idx for idx, token in enumerate(SPECIAL_TOKENS)}
    for byte_val in range(256):
        symbol = _BYTE_ENCODER[byte_val]
        vocab[symbol] = len(vocab)

    word_freqs: Counter[tuple[str, ...]] = Counter()
    for text in texts:
        for segment in _SPECIAL_SPLIT_RE.split(text):
            if not segment:
                continue
            for piece in _PRETOKENIZE_RE.findall(segment):
                encoded = tuple(_BYTE_ENCODER[b] for b in piece.encode("utf-8"))
                if len(encoded) >= 2:
                    word_freqs[encoded] += 1

    words: list[tuple[str, ...]] = list(word_freqs.keys())
    freqs: list[int] = [word_freqs[w] for w in words]
    pair_counts: dict[tuple[str, str], int] = defaultdict(int)
    pair_to_words: dict[tuple[str, str], set[int]] = defaultdict(set)

    for word_idx, (word, freq) in enumerate(zip(words, freqs, strict=True)):
        local_pairs = _word_pairs(word)
        for pair, occ in local_pairs.items():
            pair_counts[pair] += occ * freq
            pair_to_words[pair].add(word_idx)

    merges: list[tuple[str, str]] = []
    num_merges = vocab_size - len(vocab)
    heap: list[tuple[int, tuple[str, str]]] = [
        (-count, pair) for pair, count in pair_counts.items() if count > 0
    ]
    heapq.heapify(heap)

    for _ in range(num_merges):
        best_pair: tuple[str, str] | None = None
        while heap:
            neg_count, pair = heapq.heappop(heap)
            current_count = pair_counts.get(pair, 0)
            if current_count > 0 and -neg_count == current_count:
                best_pair = pair
                break
        if best_pair is None:
            break

        left, right = best_pair
        merged = left + right
        merges.append((left, right))
        vocab[merged] = len(vocab)

        affected_words = list(pair_to_words.pop(best_pair, ()))
        pair_counts.pop(best_pair, None)
        dirty_pairs: set[tuple[str, str]] = set()

        for word_idx in affected_words:
            old_word = words[word_idx]
            freq = freqs[word_idx]
            new_word = _merge_symbols(old_word, left, right, merged)
            if new_word == old_word:
                continue

            old_pairs = _word_pairs(old_word)
            for pair, occ in old_pairs.items():
                if pair == best_pair:
                    continue
                new_count = pair_counts[pair] - occ * freq
                if new_count <= 0:
                    pair_counts.pop(pair, None)
                    pair_to_words.pop(pair, None)
                else:
                    pair_counts[pair] = new_count
                    pair_to_words[pair].discard(word_idx)
                    dirty_pairs.add(pair)

            words[word_idx] = new_word
            new_pairs = _word_pairs(new_word)
            for pair, occ in new_pairs.items():
                pair_counts[pair] += occ * freq
                pair_to_words[pair].add(word_idx)
                dirty_pairs.add(pair)

        for pair in dirty_pairs:
            count = pair_counts.get(pair, 0)
            if count > 0:
                heapq.heappush(heap, (-count, pair))

    return vocab, merges


class LumenTokenizer:
    """Thin typed wrapper around a HuggingFace ``tokenizers`` byte-level BPE tokenizer."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer
        self._bos_id = self._resolve_special_id("<|bos|>")
        self._eos_id = self._resolve_special_id("<|eos|>")

    def _resolve_special_id(self, token: str) -> int:
        if token not in SPECIAL_TOKENS:
            raise KeyError(f"Unknown special token: {token!r}")
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise KeyError(f"Special token {token!r} is missing from tokenizer vocabulary")
        return int(token_id)

    @classmethod
    def from_file(cls, path: Path) -> LumenTokenizer:
        """Load a serialized tokenizer from disk."""
        return cls(Tokenizer.from_file(str(path)))

    def save(self, path: Path) -> None:
        """Serialize the tokenizer to ``path``, creating parent directories."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(target))

    @property
    def vocab_size(self) -> int:
        """Return total vocabulary size including special tokens."""
        return int(self._tokenizer.get_vocab_size(with_added_tokens=True))

    def special_token_id(self, token: str) -> int:
        """Return the integer ID for a known LUMEN special token."""
        return self._resolve_special_id(token)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode ``text`` into token IDs, optionally wrapping with BOS/EOS."""
        ids = list(self._tokenizer.encode(text, add_special_tokens=False).ids)
        if add_bos:
            ids.insert(0, self._bos_id)
        if add_eos:
            ids.append(self._eos_id)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        """Decode token IDs back into a UTF-8 string."""
        return str(self._tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens))


def train_bpe_tokenizer(
    texts: Iterable[str],
    vocab_size: int = 65_536,
    save_path: Path | None = None,
    *,
    backend: Literal["rust", "python"] = "rust",
) -> LumenTokenizer:
    """Train a byte-level BPE tokenizer from scratch on ``texts``."""
    if backend not in ("rust", "python"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'rust' or 'python'")

    min_vocab_size = 256 + len(SPECIAL_TOKENS)
    if vocab_size < min_vocab_size:
        raise ValueError(
            f"vocab_size must be >= {min_vocab_size} (256 byte symbols + "
            f"{len(SPECIAL_TOKENS)} special tokens), got {vocab_size}"
        )

    pre_tokenizer = PreTokenizerSequence(
        [
            Split(Regex(_PRETOKENIZE_PATTERN), behavior="isolated"),
            ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )

    if backend == "rust":
        tokenizer = Tokenizer(BPE())
        tokenizer.pre_tokenizer = pre_tokenizer
        tokenizer.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=ByteLevel.alphabet(),
        )
        tokenizer.train_from_iterator(texts, trainer=trainer)
        for expected_id, token in enumerate(SPECIAL_TOKENS):
            actual_id = tokenizer.token_to_id(token)
            if actual_id != expected_id:
                raise RuntimeError(
                    f"Expected special token {token!r} at ID {expected_id}, got {actual_id}"
                )
    else:
        vocab, merges = _train_byte_level_bpe(texts, vocab_size=vocab_size)
        tokenizer = Tokenizer(BPE(vocab=vocab, merges=merges))
        tokenizer.pre_tokenizer = pre_tokenizer
        tokenizer.decoder = ByteLevelDecoder()
        tokenizer.add_special_tokens(
            [AddedToken(token, special=True) for token in SPECIAL_TOKENS]
        )

    result = LumenTokenizer(tokenizer)
    if save_path is not None:
        result.save(save_path)
    return result
