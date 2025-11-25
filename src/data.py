from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import PreTrainedTokenizerBase
try:
    import jieba  # type: ignore
except Exception:  # pragma: no cover
    jieba = None  # type: ignore


@dataclass
class DataColumns:
    text: str = "text"
    label: str = "label"


def load_csv_splits(dataset_dir: str, columns: DataColumns = DataColumns()) -> DatasetDict:
    def read_csv(path: str) -> Dataset:
        df = pd.read_csv(path)
        if columns.text not in df.columns:
            raise ValueError(f"Missing text column: {columns.text}")
        if columns.label in df.columns:
            df[columns.label] = df[columns.label].astype("int64")
        return Dataset.from_pandas(df, preserve_index=False)

    train = read_csv(f"{dataset_dir}/train.csv")
    validation = read_csv(f"{dataset_dir}/dev.csv")
    test = read_csv(f"{dataset_dir}/test.csv")
    return DatasetDict(train=train, validation=validation, test=test)


def build_tokenize_fn(tokenizer: PreTrainedTokenizerBase, max_length: int, text_column: str) -> callable:
    def tokenize_fn(batch: Dict[str, List[str]]) -> Dict[str, List[List[int]]]:
        return tokenizer(
            batch[text_column],
            max_length=max_length,
            truncation=True,
            padding=False,
        )

    return tokenize_fn


def build_tokenize_fn_wordseg(
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    text_column: str,
    segmenter: str = "jieba",
) -> callable:
    """Tokenize with prior Chinese word segmentation.

    - Uses `jieba` by default to segment text into words.
    - Passes a list of words to the tokenizer with `is_split_into_words=True`.
    """
    if segmenter.lower() != "jieba":
        raise ValueError(f"Unsupported segmenter: {segmenter}. Only 'jieba' is supported currently.")
    if jieba is None:
        raise ImportError("jieba is required for word-level tokenization. Please `pip install jieba`.")

    def tokenize_fn(batch: Dict[str, List[str]]) -> Dict[str, List[List[int]]]:
        texts: List[str] = batch[text_column]
        # Segment each text into a list of words
        words_list: List[List[str]] = [list(jieba.cut(t, cut_all=False)) for t in texts]
        return tokenizer(
            words_list,
            is_split_into_words=True,
            max_length=max_length,
            truncation=True,
            padding=False,
        )

    return tokenize_fn





















































