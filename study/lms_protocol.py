"""Which LMS protocol does the installed ``gradiend`` package implement?

Causal strength selection is gated on the package's decoder-only LMS
(``gradiend.trainer.text.common.lm_eval.evaluate_clm_perplexity``). Protocol 1 scored
the logits at position t against token t; protocol 2 scores them against token t+1.
The study stamps every causal result with the protocol actually used, so it is
detected from the installed package (a cluster checkout may lag the local one)
rather than assumed from a constant.

Detection is a CPU-only check with a toy model whose logits put all mass on the
next token: protocol 2 gives a near-zero NLL, protocol 1 a large one.
"""

from __future__ import annotations

from functools import lru_cache

import torch

LMS_PROTOCOL_UNSHIFTED = 1
LMS_PROTOCOL_SHIFTED = 2


class _Tok:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [int(x) for x in text.split()]

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, **_):
        seqs = [self.encode(t) for t in texts]
        n = max(len(s) for s in seqs)
        ids = [s + [0] * (n - len(s)) for s in seqs]
        mask = [[1] * len(s) + [0] * (n - len(s)) for s in seqs]
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}


class _NextTokenOracle(torch.nn.Module):
    def __init__(self, vocab: int = 16):
        super().__init__()
        self.vocab = vocab
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    @property
    def device(self):
        return self.anchor.device

    def forward(self, input_ids, attention_mask=None):
        b, t = input_ids.shape
        logits = torch.zeros(b, t, self.vocab)
        logits.scatter_(2, torch.roll(input_ids, shifts=-1, dims=1).unsqueeze(-1), 30.0)
        return type("Out", (), {"logits": logits})()


def _nll_from(evaluate) -> float:
    res = evaluate(_NextTokenOracle(), _Tok(), ["3 5 7 9 11", "2 4 6"], batch_size=2)
    return float(res["total_log_likelihood"]) / max(int(res["total_tokens"]), 1)


def lms_protocol_from_evaluator(evaluate) -> int:
    """Classify a ``evaluate_clm_perplexity``-compatible function (testable seam)."""
    nll = _nll_from(evaluate)
    if nll < 1.0:
        return LMS_PROTOCOL_SHIFTED
    if nll > 10.0:
        return LMS_PROTOCOL_UNSHIFTED
    raise RuntimeError(f"cannot classify the package LMS protocol (oracle NLL {nll:.3f})")


@lru_cache(maxsize=1)
def installed_lms_protocol_version() -> int:
    """LMS protocol of the installed ``gradiend`` package (1 = unshifted, 2 = shifted)."""
    from gradiend.trainer.text.common.lm_eval import evaluate_clm_perplexity

    return lms_protocol_from_evaluator(evaluate_clm_perplexity)
