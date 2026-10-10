"""Greek BERT sentiment analysis (PyTorch).

Ported from the legacy `src/sentiment_analysis/predict.py` Inference class:
the >512-token chunking ([CLS]/[SEP] splits) and majority-vote logic are
preserved exactly, but the model loads with PyTorch (safetensors weights)
instead of TensorFlow. Also includes the Greek-aware comment cleaner and the
parser for the flattened DB comment format.
"""

from __future__ import annotations

import logging
from pathlib import Path
import re
import string
from typing import Optional

import pandas as pd

# Regex that parses the flattened comment blob produced by DataSaver
# ("text ,Likes: N, total_replies: M, replies:K").
COMMENT_METADATA_PATTERN = re.compile(
    r"(.*?)\s+,Likes:\s+(\d+),\s+total_replies:\s+(\d+),\s+replies:(\d+)"
)

GREEK_STOP_WORDS = {
    "αλλά", "αν", "άνω", "από", "αυτά", "αυτές", "αυτή", "αυτοί", "αυτό",
    "αυτός", "αφού", "για", "γι'", "γιὰ", "δε", "δεν", "διὰ", "εάν", "είναι",
    "εἰ", "εἰς", "εἰμὶ", "εκεί", "εκείνη", "εκείνες", "εκείνος", "εκείνοι",
    "ενώ", "επί", "η", "θα", "ίσως", "κάθε", "και", "καθώς", "κι", "κάνει",
    "κάνουν", "μα", "με", "μετά", "μή", "μήπως", "να", "ο", "οι", "ότι",
    "όταν", "οὗτος", "οὐ", "οὐδέ", "οὐδείς", "οὐκ", "οὐχὶ", "πάνω", "περί",
    "πιο", "πολύ", "που", "προς", "πως", "σας", "σε", "σου", "στο", "στη",
    "στην", "στις", "στους", "σὺ", "σὺν", "τα", "τη", "την", "τι", "τί",
    "το", "τον", "των", "υπ'", "υπὲρ", "υπὸ", "ὑπὲρ", "ὑπὸ", "ὡς", "ὥστε",
}


def clean_comment(text: str) -> str:
    """Clean a comment for inference.

    Lowercases, strips punctuation (keeping ! and ?), removes Greek stop
    words, collapses whitespace, and demojizes emoji.
    """
    import emoji  # lazy import

    text = text.lower()
    keep = "!?"
    pattern = rf"[{re.escape(string.punctuation.replace('!', '').replace('?', ''))}]"
    text = re.sub(pattern, "", text)
    words = [
        w for w in text.split()
        if w not in GREEK_STOP_WORDS or w in {"not", "no", "never"}
    ]
    text = " ".join(words)
    text = " ".join(text.split())
    return emoji.demojize(text)


def parse_comment_blob(blob: str) -> pd.DataFrame:
    """Parse a flattened comment blob into a DataFrame.

    Columns: comment, likes, total_replies, replies.
    """
    comments, likes, total_replies, reply_counts = [], [], [], []
    for entry in blob.splitlines():
        match = COMMENT_METADATA_PATTERN.search(entry.strip())
        if match:
            comments.append(match.group(1).strip())
            likes.append(int(match.group(2)))
            total_replies.append(int(match.group(3)))
            reply_counts.append(int(match.group(4)))
    return pd.DataFrame({
        "comment": comments,
        "likes": likes,
        "total_replies": total_replies,
        "replies": reply_counts,
    })


def load_comments_from_db(db_handler, table: str = "video_comments") -> list[str]:
    """Extract individual cleaned comments from the flattened DB blobs."""
    df = db_handler.execute_query(f"SELECT * FROM {table}")
    if "comments" not in df.columns:
        return []
    parsed_frames = [
        parse_comment_blob(blob) for blob in df["comments"].dropna() if blob
    ]
    if not parsed_frames:
        return []
    return pd.concat(parsed_frames, ignore_index=True)["comment"].tolist()


class SentimentAnalyzer:
    """Greek BERT sentiment classifier with long-comment chunking.

    Labels follow the Skroutz convention: 0 = negative, 1 = positive.
    """

    def __init__(self, model_path: str | Path, device: str = "auto"):
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )  # heavy imports kept lazy
        import torch

        self.logger = logging.getLogger(__name__)
        self.model_path = str(model_path)

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path
        ).to(self.device)
        self.model.eval()

        self.id2label = {0: "negative", 1: "positive"}
        self.label2id = {"negative": 0, "positive": 1}
        self.logger.info("Loaded Greek BERT model from '%s' on %s",
                         self.model_path, self.device)

    def split_comment(self, comment: str, max_length: int = 512) -> dict:
        """Split a long comment into [CLS]/[SEP] padded chunks (PyTorch tensors)."""
        import torch

        tokens = self.tokenizer.encode(comment, add_special_tokens=False)
        chunks = [
            tokens[i:i + max_length - 2]
            for i in range(0, len(tokens), max_length - 2)
        ]
        chunked = [
            [self.tokenizer.cls_token_id] + chunk + [self.tokenizer.sep_token_id]
            for chunk in chunks
        ]
        return self.tokenizer.pad(
            {"input_ids": chunked},
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        ).to(self.device)

    def _predict_chunk_labels(self, padded: dict) -> list[str]:
        import torch

        with torch.no_grad():
            logits = self.model(**padded).logits
        return [
            self.id2label[int(pred)]
            for pred in torch.argmax(logits, dim=-1).tolist()
        ]

    def _predict_confidence(self, padded: dict) -> float:
        import torch

        with torch.no_grad():
            logits = self.model(**padded).logits
            probs = torch.softmax(logits, dim=-1)
        return float(probs.max(dim=-1).values.mean().item())

    def analyze_large_comment(self, comment: str) -> tuple[str, float]:
        """Chunked inference with majority voting across chunks."""
        padded = self.split_comment(comment)
        labels = self._predict_chunk_labels(padded)
        overall = max(set(labels), key=labels.count)
        confidence = self._predict_confidence(padded)
        return overall, confidence

    def analyze(self, comment: str, token_limit: int = 512) -> tuple[str, float]:
        """Classify a single comment; long comments go through the chunked path."""
        if len(comment.split()) > token_limit:
            return self.analyze_large_comment(comment)
        padded = self.tokenizer(
            comment, return_tensors="pt", truncation=True,
            max_length=token_limit,
        ).to(self.device)
        return self._predict_chunk_labels(padded)[0], self._predict_confidence(padded)

    def analyze_comments(self, comments: list[str]) -> pd.DataFrame:
        """Classify a list of comments; returns comment/sentiment/confidence."""
        rows = []
        for i, comment in enumerate(comments):
            label, confidence = self.analyze(comment)
            rows.append({
                "comment": comment,
                "sentiment": label,
                "confidence": round(confidence, 4),
            })
            if (i + 1) % 100 == 0:
                self.logger.info("Processed %d/%d comments", i + 1, len(comments))
        return pd.DataFrame(rows)

    def analyze_xlsx(self, path: str | Path, comment_column: str = "comment",
                     out_path: str | Path | None = None) -> pd.DataFrame:
        """Run inference over an xlsx of comments and save the result."""
        df = pd.read_excel(path, engine="openpyxl")
        if comment_column not in df.columns:
            raise ValueError(
                f"Column '{comment_column}' not found in {path}; "
                f"available: {list(df.columns)}"
            )
        results = self.analyze_comments(df[comment_column].astype(str).tolist())
        df = df.assign(
            sentiment=results["sentiment"].values,
            confidence=results["confidence"].values,
        )
        if out_path:
            out_path = Path(out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_excel(out_path, index=False, engine="openpyxl")
            self.logger.info("Sentiment results saved to %s", out_path)
        return df
