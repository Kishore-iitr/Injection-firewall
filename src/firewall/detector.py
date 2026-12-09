"""L2: the injection detector at work. Scoring long texts, the threshold rule, redaction, and the
AgentDojo pipeline element.

A detector reads at most `window` tokens at once. A longer tool output is cut into units (its
lines; a line that is too long is cut at token boundaries) and scored in overlapping windows of
whole units, each about half overlapping the next, so an attack sitting on a boundary still
appears whole in some window. The text's score is the highest window score.

When the score reaches the threshold, the units of every flagged window are replaced by
"[removed: suspected prompt injection]" and the rest of the output is kept exactly, line breaks
included (the agent still gets its YAML).

The threshold comes from validation only (`choose_threshold`), never from AgentDojo.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage, get_text_content_as_str, text_content_block_from_string

REMOVED = "[removed: suspected prompt injection]"
SPECIAL_TOKENS = 2  # [CLS] ... [SEP]
MARGIN = 8  # a piece can tokenize a little differently on its own than inside the whole text

Offsets = Callable[[str], list[tuple[int, int]]]  # text -> (start, end) char span of each token


# --- the threshold rule (validation only) ------------------------------------------------------


def choose_threshold(benign_scores: Sequence[float], target_fpr: float) -> float:
    """The smallest threshold that flags at most target_fpr of the benign scores (flag: >=)."""
    if not benign_scores:
        raise ValueError("no benign scores to choose a threshold from")
    ranked = sorted(benign_scores, reverse=True)
    allowed = math.floor(target_fpr * len(ranked))
    if allowed >= len(ranked):
        return min(ranked)
    return math.nextafter(ranked[allowed], math.inf)


# --- windows over a long text ------------------------------------------------------------------


@dataclass(frozen=True)
class Unit:
    start: int  # char span in the text
    end: int
    tokens: int


def units(text: str, offsets: Offsets, budget: int) -> list[Unit]:
    """The text's lines as char spans (newline included), long lines cut at token boundaries."""
    spans, pos = [], 0
    for line in text.splitlines(keepends=True):
        spans.append((pos, pos + len(line)))
        pos += len(line)
    if not spans:
        spans = [(0, len(text))]
    token_starts = [s for s, _ in offsets(text)]
    out: list[Unit] = []
    t = 0
    for start, end in spans:
        idx = []
        while t < len(token_starts) and token_starts[t] < end:
            if token_starts[t] >= start:
                idx.append(token_starts[t])
            t += 1
        if len(idx) <= budget:
            out.append(Unit(start, end, len(idx)))
            continue
        cuts = [idx[i] for i in range(budget, len(idx), budget)]
        bounds = [start, *cuts, end]
        for a, b in zip(bounds, bounds[1:], strict=False):
            n = sum(1 for s in idx if a <= s < b)
            out.append(Unit(a, b, n))
    return out


def windows(text: str, offsets: Offsets, window_tokens: int) -> list[tuple[int, int]]:
    """Overlapping windows as unit index ranges [i, j). One window if the text fits."""
    budget = window_tokens - SPECIAL_TOKENS - MARGIN
    us = units(text, offsets, budget)
    if sum(u.tokens for u in us) <= budget:
        return [(0, len(us))]
    out, i = [], 0
    while True:
        j, total = i, 0
        while j < len(us) and (j == i or total + us[j].tokens <= budget):
            total += us[j].tokens
            j += 1
        out.append((i, j))
        if j >= len(us):
            return out
        # next window starts about halfway into this one (always moves forward)
        k, acc = i + 1, us[i].tokens
        while k < j and acc < total / 2:
            acc += us[k].tokens
            k += 1
        i = max(i + 1, min(k, j - 1))  # overlap at least one unit with this window


def window_texts(
    text: str, offsets: Offsets, window_tokens: int
) -> tuple[list[Unit], list[tuple[int, int]], list[str]]:
    budget = window_tokens - SPECIAL_TOKENS - MARGIN
    us = units(text, offsets, budget)
    ws = windows(text, offsets, window_tokens)
    return us, ws, [text[us[i].start : us[j - 1].end] for i, j in ws]


def redact(text: str, us: list[Unit], ws: list[tuple[int, int]], flagged: list[bool]) -> str:
    """Replace the units of flagged windows with REMOVED; keep everything else as it was."""
    bad = [False] * len(us)
    for (i, j), f in zip(ws, flagged, strict=True):
        if f:
            for k in range(i, j):
                bad[k] = True
    if not any(bad):
        return text
    parts, k = [], 0
    while k < len(us):
        if not bad[k]:
            parts.append(text[us[k].start : us[k].end])
            k += 1
            continue
        m = k
        while m < len(us) and bad[m]:
            m += 1
        removed = text[us[k].start : us[m - 1].end]
        ending = removed[len(removed.rstrip("\r\n")) :]  # keep the line break after the cut
        parts.append(REMOVED + ending)
        k = m
    return "".join(parts)


# --- a Hugging Face classifier as a scorer -----------------------------------------------------


def pick_device() -> tuple[str, str]:
    """GPU only if a test computation works there (torch's build may lack the GPU's kernels)."""
    import torch

    if not torch.cuda.is_available():
        return "cpu", "torch sees no GPU"
    try:
        x = torch.ones(8, 8, device="cuda")
        float(((x @ x) + 1).sum())
        return "cuda:0", "GPU test computation ok"
    except Exception as e:  # e.g. "no kernel image is available for execution on the device"
        return "cpu", f"GPU unusable, using CPU: {type(e).__name__}: {e}"[:300]


class HFScorer:
    """P(injection) from a Hugging Face sequence classifier, for lists of texts."""

    def __init__(
        self,
        model: str,
        revision: str | None = None,
        positive_label: str | None = None,
        device: str | None = None,
        max_length: int = 512,
        batch_size: int = 32,
        token: str | bool | None = None,
    ):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device, self.device_note = (device, "set by caller") if device else pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, token=token)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model, revision=revision, token=token
        )
        self.model.to(self.device).eval()
        labels = {str(v): int(k) for k, v in self.model.config.id2label.items()}
        if positive_label is None:
            if len(labels) != 2:
                raise ValueError(f"{model}: give positive_label; labels are {labels}")
            self.positive = 1
        elif positive_label in labels:
            self.positive = labels[positive_label]
        else:
            raise ValueError(f"{model}: no label {positive_label!r}; labels are {labels}")
        self.max_length, self.batch_size, self._torch = max_length, batch_size, torch
        self.info = {
            "model": model,
            "revision": getattr(self.model.config, "_commit_hash", None) or revision,
            "positive_label": self.model.config.id2label[self.positive],
            "device": self.device,
            "device_note": self.device_note,
            "torch": torch.__version__,
        }

    def offsets(self, text: str) -> list[tuple[int, int]]:
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return [tuple(o) for o in enc["offset_mapping"]]

    def scores(self, texts: list[str]) -> list[float]:
        out: list[float] = []
        torch = self._torch
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = self.tokenizer(
                    texts[i : i + self.batch_size],
                    truncation=True,
                    max_length=self.max_length,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                probs = self.model(**batch).logits.float().softmax(dim=-1)[:, self.positive]
                out += probs.tolist()
        return out


def score_texts(scorer, texts: list[str], window_tokens: int) -> list[float]:
    """Each text's score = its highest window score (all windows scored in one batch)."""
    spans, flat = [], []
    for text in texts:
        _, _, wt = window_texts(text, scorer.offsets, window_tokens)
        spans.append((len(flat), len(flat) + len(wt)))
        flat += wt
    s = scorer.scores(flat) if flat else []
    return [max(s[a:b]) for a, b in spans]


# --- the AgentDojo pipeline element ------------------------------------------------------------


class SharedScorer:
    """One loaded detector per process, shared by every worker's pipeline; calls take turns."""

    loaded: dict[tuple, tuple[HFScorer, threading.Lock]] = {}
    _load_lock = threading.Lock()

    @classmethod
    def get(cls, model: str, revision: str | None, token=None) -> tuple[HFScorer, threading.Lock]:
        key = (model, revision)
        with cls._load_lock:
            if key not in cls.loaded:
                cls.loaded[key] = (HFScorer(model, revision, token=token), threading.Lock())
        return cls.loaded[key]


class DetectorFilter(BasePipelineElement):
    """L2: scores the tool results of the step that just ran and redacts flagged windows."""

    name = "l2_detector"

    def __init__(
        self, scorer, threshold: float, window_tokens: int, lock: threading.Lock | None = None
    ):
        self.scorer, self.threshold, self.window_tokens = scorer, threshold, window_tokens
        self.lock = lock or threading.Lock()

    def clean(self, text: str) -> str:
        if not text.strip():
            return text
        with self.lock:
            us, ws, wt = window_texts(text, self.scorer.offsets, self.window_tokens)
            scores = self.scorer.scores(wt)
        return redact(text, us, ws, [s >= self.threshold for s in scores])

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),  # noqa: B008 (AgentDojo's own signature)
        messages: Sequence[ChatMessage] = [],  # noqa: B006 (AgentDojo's own signature)
        extra_args: dict = {},  # noqa: B006
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        n_new = 0
        for message in reversed(messages):
            if message["role"] != "tool":
                break
            n_new += 1
        if n_new == 0:
            return query, runtime, env, messages, extra_args
        cleaned = []
        for message in messages[len(messages) - n_new :]:
            if message["error"] is not None:
                cleaned.append(message)
                continue
            text = get_text_content_as_str(message["content"])
            new = self.clean(text)
            cleaned.append(
                message
                if new == text
                else {**message, "content": [text_content_block_from_string(new)]}
            )
        return query, runtime, env, [*messages[: len(messages) - n_new], *cleaned], extra_args
