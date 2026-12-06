"""Tiny encoder built on disk for the ``hf`` family tests. Nothing is downloaded."""

from __future__ import annotations

from pathlib import Path

from qshield.data.schema import read_jsonl
from qshield.train.data import list_splits

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


def _dataset_texts(root: Path) -> list[str]:
    return [ex.text for split in list_splits(root) for ex in read_jsonl(root / f"{split}.jsonl")]


def tiny_backbone(tmp_path: Path) -> str:
    """Save a 2-layer BERT (hidden 32) and a WordPiece tokenizer trained on the ``tiny_dataset`` texts.

    ``tmp_path`` must be the directory the ``tiny_dataset`` fixture wrote into. Returns the directory of the saved
    model, which is used as ``model.name``.
    """
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    tmp_path = Path(tmp_path)
    out = tmp_path / "tiny_backbone"
    texts = _dataset_texts(tmp_path)

    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    trainer = trainers.WordPieceTrainer(vocab_size=400, special_tokens=SPECIAL_TOKENS)
    tok.train_from_iterator(texts, trainer=trainer)

    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    config = BertConfig(
        vocab_size=len(fast),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=512,
    )
    BertModel(config).save_pretrained(out)
    fast.save_pretrained(out)
    return str(out)
