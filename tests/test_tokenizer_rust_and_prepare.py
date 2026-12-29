"""Tests for Rust 64K BPE trainer, lazy multimodal shard reader, and prepare pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pytest

from lumen.config import VisionConfig
from lumen.data import (
    DeterministicMultimodalLoader,
    DeterministicTextLoader,
    MultimodalExample,
    MultimodalShardReader,
    load_manifest,
    write_multimodal_shard,
)
from lumen.data.prepare import prepare_multimodal_shards, prepare_text_shards
from lumen.storage.local import LocalStorage
from lumen.tokenizer import SPECIAL_TOKENS, LumenTokenizer, train_bpe_tokenizer


def _make_sample_corpus() -> list[str]:
    base = [
        "def f(x): return x * 2  # привет λ\n",
        "class Module:\n    def forward(self, tensor): return tensor + 1\n",
        '<div class="card"><span>Hello world — café</span></div>',
        "Reasoning step by step with tools and multimodal inputs.",
    ]
    extra = [
        f"function widget_{i}(state) {{ return state.items[{i}].value * 2; }}"
        for i in range(40)
    ]
    return base * 25 + extra


def test_rust_bpe_special_token_ids_strict_order() -> None:
    corpus = _make_sample_corpus()
    tok = train_bpe_tokenizer(corpus, vocab_size=400, backend="rust")
    assert tok.vocab_size == 400
    for expected_id, token in enumerate(SPECIAL_TOKENS):
        assert tok.special_token_id(token) == expected_id


def test_rust_bpe_roundtrip_code_and_unicode() -> None:
    corpus = _make_sample_corpus()
    tok = train_bpe_tokenizer(corpus, vocab_size=400, backend="rust")
    sample = "def f(x): return x * 2  # привет λ"
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == tok.special_token_id("<|bos|>")
    assert ids[-1] == tok.special_token_id("<|eos|>")
    assert tok.decode(ids[1:-1], skip_special_tokens=False) == sample
    assert tok.decode(ids, skip_special_tokens=True) == sample


def test_rust_bpe_invalid_backend_raises() -> None:
    bad_backend = cast(Literal["rust", "python"], "invalid")
    with pytest.raises(ValueError, match="backend"):
        train_bpe_tokenizer(["hello world"], vocab_size=300, backend=bad_backend)


def test_tokenizer_save_and_from_file_roundtrip(tmp_path: Path) -> None:
    corpus = _make_sample_corpus()
    tok = train_bpe_tokenizer(corpus, vocab_size=360, backend="rust")
    nested_path = tmp_path / "nested" / "tok" / "tokenizer.json"
    tok.save(nested_path)
    assert nested_path.is_file()

    reloaded = LumenTokenizer.from_file(nested_path)
    assert reloaded.vocab_size == tok.vocab_size
    for token in SPECIAL_TOKENS:
        assert reloaded.special_token_id(token) == tok.special_token_id(token)
    sample = "<|think|>def f(x): return x * 2  # привет λ<|/think|>"
    assert reloaded.encode(sample, add_bos=True, add_eos=True) == tok.encode(
        sample, add_bos=True, add_eos=True
    )
    assert reloaded.decode(reloaded.encode(sample)) == tok.decode(tok.encode(sample))


def test_prepare_text_shards_rejects_disallowed_license_before_writing(tmp_path: Path) -> None:
    tok = train_bpe_tokenizer(_make_sample_corpus(), vocab_size=320, backend="rust")
    src = tmp_path / "data.jsonl"
    src.write_text(json.dumps({"text": "hello world"}) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out_text"

    with pytest.raises(ValueError, match="license"):
        prepare_text_shards(
            [src],
            out_dir,
            tok,
            dataset_name="nc-ds",
            license_id="cc-by-nc-4.0",
        )
    assert not out_dir.exists() or list(out_dir.iterdir()) == []


def test_prepare_multimodal_shards_rejects_disallowed_license_before_writing(
    tmp_path: Path,
) -> None:
    tok = train_bpe_tokenizer(_make_sample_corpus(), vocab_size=320, backend="rust")
    src = tmp_path / "mm.jsonl"
    src.write_text(json.dumps({"text": "caption", "images": []}) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out_mm"

    with pytest.raises(ValueError, match="license"):
        prepare_multimodal_shards(
            [src],
            out_dir,
            tok,
            dataset_name="nc-mm",
            license_id="cc-by-nc-4.0",
        )
    assert not out_dir.exists() or list(out_dir.iterdir()) == []


def test_prepare_multimodal_shards_rejects_path_traversal(tmp_path: Path) -> None:
    tok = train_bpe_tokenizer(_make_sample_corpus(), vocab_size=320, backend="rust")
    secret = tmp_path / "secret.npy"
    np.save(secret, np.zeros((32, 32, 3), dtype=np.uint8), allow_pickle=False)

    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    src = data_dir / "mm.jsonl"
    src.write_text(
        json.dumps({"text": "<|img_start|> bad", "images": ["../secret.npy"]}) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_traversal"

    with pytest.raises(ValueError, match="traversal|escapes|outside|relative"):
        prepare_multimodal_shards(
            [src],
            out_dir,
            tok,
            dataset_name="traversal-test",
            license_id="apache-2.0",
        )


def test_multimodal_shard_reader_lazy_image_loading(tmp_path: Path) -> None:
    img0 = np.full((32, 32, 3), 17, dtype=np.uint8)
    img1 = np.full((32, 32, 3), 211, dtype=np.uint8)
    examples = [
        MultimodalExample(
            token_ids=np.array([1, 2, 3], dtype=np.int32),
            images=[img0],
            loss_mask=np.array([1.0, 0.0, 1.0], dtype=np.float32),
            num_utf8_bytes=10,
        ),
        MultimodalExample(
            token_ids=np.array([4, 5], dtype=np.int32),
            images=[img1],
            loss_mask=np.array([1.0, 1.0], dtype=np.float32),
            num_utf8_bytes=8,
        ),
    ]
    spec = write_multimodal_shard(examples, tmp_path, "lazy_mm", "mit")
    shard_path = tmp_path / spec.path

    with MultimodalShardReader(shard_path) as reader:
        assert not hasattr(reader, "_images")
        assert reader.num_docs == 2

        ex0 = reader.read_example(0)
        ex1 = reader.read_example(1)
        assert len(ex0.images) == 1
        assert len(ex1.images) == 1
        np.testing.assert_array_equal(ex0.images[0], img0)
        np.testing.assert_array_equal(ex1.images[0], img1)
        np.testing.assert_array_equal(ex0.token_ids, np.array([1, 2, 3], dtype=np.int32))
        np.testing.assert_array_equal(ex1.loss_mask, np.array([1.0, 1.0], dtype=np.float32))

    # Closed reader can be safely unlinked on Windows.
    shard_path.unlink()
    assert not shard_path.exists()


def test_prepare_text_shards_end_to_end_with_loader(tmp_path: Path) -> None:
    tok = train_bpe_tokenizer(_make_sample_corpus(), vocab_size=360, backend="rust")
    jsonl_path = tmp_path / "docs.jsonl"
    records = [{"text": f"document number {i}: def f(x): return x + {i}"} for i in range(12)]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    txt_path = tmp_path / "extra.txt"
    txt_path.write_text("plain line one\n\nplain line two\n", encoding="utf-8")

    out_dir = tmp_path / "text_shards"
    remote_root = tmp_path / "remote_text"
    storage = LocalStorage(remote_root)

    manifest = prepare_text_shards(
        [jsonl_path, txt_path],
        out_dir,
        tok,
        dataset_name="e2e-text",
        license_id="MIT",
        tokens_per_shard=40,
        remote_prefix="stage1/e2e",
        storage=storage,
    )
    assert len(manifest.shards) >= 2
    assert (out_dir / "manifest.json").is_file()
    assert storage.exists("stage1/e2e/manifest.json")

    loaded = load_manifest(out_dir / "manifest.json")
    assert loaded.vocab_size == tok.vocab_size
    for spec in loaded.shards:
        assert spec.license == "mit"
        assert storage.exists(spec.path)
        assert storage.exists(spec.idx_path)

    loader = DeterministicTextLoader(
        loaded,
        storage,
        tmp_path / "text_cache",
        batch_size=2,
        seq_len=16,
    )
    batch = loader.next_batch()
    assert batch.input_ids.shape == (2, 16)
    assert batch.targets.shape == (2, 16)
    assert batch.num_utf8_bytes > 0


def test_prepare_multimodal_shards_end_to_end_with_loader(tmp_path: Path) -> None:
    tok = train_bpe_tokenizer(_make_sample_corpus(), vocab_size=360, backend="rust")
    img_start_id = tok.special_token_id("<|img_start|>")
    img_row_break_id = tok.special_token_id("<|img_row_break|>")

    data_dir = tmp_path / "mm_data"
    img_dir = data_dir / "images"
    img_dir.mkdir(parents=True)

    img_a = np.full((32, 64, 3), 120, dtype=np.uint8)
    img_b = np.full((64, 32, 3), 240, dtype=np.uint8)
    np.save(img_dir / "a.npy", img_a, allow_pickle=False)
    np.save(img_dir / "b.npy", img_b, allow_pickle=False)

    jsonl_path = data_dir / "mm.jsonl"
    rows = [
        {"text": "<|img_start|> caption alpha", "images": ["images/a.npy"]},
        {
            "text": "<|img_start|> caption beta",
            "images": ["images/b.npy"],
            "loss_mask": None,
        },
        {"text": "text only example", "images": []},
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "mm_shards"
    remote_root = tmp_path / "remote_mm"
    storage = LocalStorage(remote_root)

    manifest = prepare_multimodal_shards(
        [jsonl_path],
        out_dir,
        tok,
        dataset_name="e2e-mm",
        license_id="Apache-2.0",
        examples_per_shard=2,
        remote_prefix="stage2/e2e",
        storage=storage,
    )
    assert len(manifest.shards) == 2
    assert storage.exists("stage2/e2e/manifest.json")

    # Verify default loss_mask zeroes out <|img_start|>.
    with MultimodalShardReader(out_dir / "shard_00000.npz") as reader:
        ex0 = reader.read_example(0)
        assert ex0.loss_mask is not None
        img_positions = ex0.token_ids == img_start_id
        assert bool(np.any(img_positions))
        assert bool(np.all(ex0.loss_mask[img_positions] == 0.0))
        assert bool(np.all(ex0.loss_mask[~img_positions] == 1.0))

    loaded = load_manifest(out_dir / "manifest.json")
    loader = DeterministicMultimodalLoader(
        manifest=loaded,
        storage=storage,
        cache_dir=tmp_path / "mm_cache",
        batch_size=2,
        seq_len=24,
        img_placeholder_id=img_start_id,
        img_row_break_id=img_row_break_id,
        vision_cfg=VisionConfig(patch_size=16, merge_size=2, max_tokens=16),
        max_images_per_seq=2,
        canvas_hw=(64, 64),
    )
    batch = loader.next_batch()
    assert batch.images is not None
    assert batch.vision_slot_indices is not None
    assert batch.images.shape == (2, 2, 64, 64, 3)
    assert bool(np.any(batch.is_vision))


def test_cli_train_tokenizer_and_prepare_shards_smoke(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    corpus_file = tmp_path / "corpus.jsonl"
    corpus_lines = [json.dumps({"text": line}) for line in _make_sample_corpus()]
    corpus_file.write_text("\n".join(corpus_lines) + "\n", encoding="utf-8")

    tok_path = tmp_path / "cli_tok.json"
    res_tok = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "train_tokenizer.py"),
            "--input",
            str(corpus_file),
            "--vocab-size",
            "320",
            "--output",
            str(tok_path),
            "--backend",
            "rust",
            "--text-field",
            "text",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_tok.returncode == 0, f"train_tokenizer failed:\n{res_tok.stderr}\n{res_tok.stdout}"
    assert tok_path.is_file()

    # Stage 1 prepare CLI smoke run with local storage config.
    remote_dir = tmp_path / "cli_remote"
    storage_cfg = tmp_path / "storage.yaml"
    storage_cfg.write_text(f"backend: local\nroot: '{remote_dir.as_posix()}'\n", encoding="utf-8")

    s1_out = tmp_path / "cli_s1"
    res_s1 = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "prepare_shards.py"),
            "--stage",
            "1",
            "--input",
            str(corpus_file),
            "--tokenizer",
            str(tok_path),
            "--out-dir",
            str(s1_out),
            "--dataset-name",
            "cli-s1",
            "--license",
            "cc0-1.0",
            "--tokens-per-shard",
            "200",
            "--storage-config",
            str(storage_cfg),
            "--remote-prefix",
            "s1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_s1.returncode == 0, f"prepare_shards s1 failed:\n{res_s1.stderr}\n{res_s1.stdout}"
    assert (s1_out / "manifest.json").is_file()
    assert (remote_dir / "s1" / "manifest.json").is_file()

    # Stage 2 prepare CLI smoke run.
    mm_dir = tmp_path / "cli_mm_src"
    mm_dir.mkdir()
    np.save(mm_dir / "img.npy", np.zeros((32, 32, 3), dtype=np.uint8), allow_pickle=False)
    mm_jsonl = mm_dir / "mm.jsonl"
    mm_jsonl.write_text(
        json.dumps({"text": "<|img_start|> cli image", "images": ["img.npy"]}) + "\n",
        encoding="utf-8",
    )

    s2_out = tmp_path / "cli_s2"
    res_s2 = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "prepare_shards.py"),
            "--stage",
            "2",
            "--input",
            str(mm_jsonl),
            "--tokenizer",
            str(tok_path),
            "--out-dir",
            str(s2_out),
            "--dataset-name",
            "cli-s2",
            "--license",
            "mit",
            "--examples-per-shard",
            "2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_s2.returncode == 0, f"prepare_shards s2 failed:\n{res_s2.stderr}\n{res_s2.stdout}"
    assert (s2_out / "manifest.json").is_file()


@pytest.mark.parametrize("bad_prefix", ["../escape", "C:/bad", "/", "/leading", "   "])
def test_prepare_rejects_invalid_remote_prefix_before_writing(
    tmp_path: Path,
    bad_prefix: str,
) -> None:
    tok = train_bpe_tokenizer(_make_sample_corpus(), vocab_size=320, backend="rust")
    text_src = tmp_path / "data.jsonl"
    text_src.write_text(json.dumps({"text": "hello world"}) + "\n", encoding="utf-8")
    mm_src = tmp_path / "mm.jsonl"
    mm_src.write_text(json.dumps({"text": "hello world", "images": []}) + "\n", encoding="utf-8")

    out_text = tmp_path / "out_text_bad_prefix"
    with pytest.raises(ValueError, match="remote_path"):
        prepare_text_shards(
            [text_src],
            out_text,
            tok,
            dataset_name="bad-prefix-text",
            license_id="mit",
            remote_prefix=bad_prefix,
        )
    assert not out_text.exists()

    out_mm = tmp_path / "out_mm_bad_prefix"
    with pytest.raises(ValueError, match="remote_path"):
        prepare_multimodal_shards(
            [mm_src],
            out_mm,
            tok,
            dataset_name="bad-prefix-mm",
            license_id="mit",
            remote_prefix=bad_prefix,
        )
    assert not out_mm.exists()


@pytest.mark.parametrize("bad_img", ["/rooted.npy", "\\rooted.npy", "C:relative.npy", "C:/abs.npy"])
def test_prepare_multimodal_shards_rejects_rooted_or_drive_paths(
    tmp_path: Path,
    bad_img: str,
) -> None:
    tok = train_bpe_tokenizer(_make_sample_corpus(), vocab_size=320, backend="rust")
    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    src = data_dir / "mm.jsonl"
    src.write_text(
        json.dumps({"text": "<|img_start|> bad", "images": [bad_img]}) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_rooted"
    with pytest.raises(ValueError, match="relative"):
        prepare_multimodal_shards(
            [src],
            out_dir,
            tok,
            dataset_name="rooted-test",
            license_id="apache-2.0",
        )


def test_write_and_prepare_multimodal_reject_non_finite_and_non_numeric_images(
    tmp_path: Path,
) -> None:
    nan_img = np.full((32, 32, 3), np.nan, dtype=np.float32)
    inf_img = np.full((32, 32, 3), np.inf, dtype=np.float32)
    str_img = np.full((32, 32, 3), "x", dtype="<U1")

    for bad_arr in (nan_img, inf_img, str_img):
        ex = MultimodalExample(token_ids=np.array([1, 2], dtype=np.int32), images=[bad_arr])
        with pytest.raises(ValueError, match="finite numeric"):
            write_multimodal_shard([ex], tmp_path / "direct", "bad_mm", "mit")

    tok = train_bpe_tokenizer(_make_sample_corpus(), vocab_size=320, backend="rust")
    data_dir = tmp_path / "mm_bad_img"
    data_dir.mkdir()
    np.save(data_dir / "nan.npy", nan_img, allow_pickle=False)
    np.save(data_dir / "str.npy", str_img, allow_pickle=False)
    np.savez(data_dir / "bundle.npz", a=np.zeros((32, 32, 3), dtype=np.uint8))

    for filename in ("nan.npy", "str.npy"):
        src = data_dir / f"{filename}.jsonl"
        src.write_text(
            json.dumps({"text": "<|img_start|> bad", "images": [filename]}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="finite numeric"):
            prepare_multimodal_shards(
                [src],
                tmp_path / f"out_{filename}",
                tok,
                dataset_name="bad-img",
                license_id="mit",
            )

    npz_src = data_dir / "npz.jsonl"
    npz_src.write_text(
        json.dumps({"text": "<|img_start|> bad", "images": ["bundle.npz"]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(TypeError, match="ndarray"):
        prepare_multimodal_shards(
            [npz_src],
            tmp_path / "out_npz",
            tok,
            dataset_name="bad-npz",
            license_id="mit",
        )


def test_prepare_multimodal_rejects_non_finite_loss_mask(tmp_path: Path) -> None:
    tok = train_bpe_tokenizer(_make_sample_corpus(), vocab_size=320, backend="rust")
    text = "hello world"
    n_toks = len(tok.encode(text, add_bos=True, add_eos=True))
    bad_mask = [1.0] * n_toks
    bad_mask[0] = float("nan")
    src = tmp_path / "bad_mask.jsonl"
    src.write_text(
        json.dumps({"text": text, "images": [], "loss_mask": bad_mask}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite"):
        prepare_multimodal_shards(
            [src],
            tmp_path / "out_bad_mask",
            tok,
            dataset_name="bad-mask",
            license_id="mit",
        )


def test_write_multimodal_shard_rejects_non_finite_loss_mask(tmp_path: Path) -> None:
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        ex = MultimodalExample(
            token_ids=np.array([1, 2, 3], dtype=np.int32),
            images=[],
            loss_mask=np.array([1.0, bad_val, 1.0], dtype=np.float32),
            num_utf8_bytes=6,
        )
        with pytest.raises(ValueError, match="finite"):
            write_multimodal_shard([ex], tmp_path / "bad_mask_shard", "bad_mm", "mit")

