# sayless_evidence.py
# -*- coding: utf-8 -*-
"""
Evidence-aware SayLess utilities for TRAQ fallback.

This module verifies sub-claims against retrieved passages (sentence-level),
computes evidence scores, filters by a threshold, and merges claims back
with inline citations.

Minimal dependencies: python stdlib + rouge-score (already in your repo).
Optional: NLI (e.g., microsoft/deberta-large-mnli) for stronger support checks.

Typical usage:
    from sayless_evidence import (
        EvidencePassage, build_retrieved_bundle, run_sayless_fallback
    )

    merged, artifacts = run_sayless_fallback(
        client=openai_client,
        query=query_str,
        base_output=generator_output,        # the paragraph to "say less" from
        subclaims=get_subclaims(...),        # your existing JSONL subclaims
        retrieved_bundle=build_retrieved_bundle(ids, titles, texts, scores),
        chat_model="gpt-4",
        scorer=rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=True),
        sayless_threshold=2.0,               # or None to use quantile
        sayless_alpha=None,                  # e.g., 0.1 for quantile calibration
        nli_model=semantic_model,            # optional
        nli_tokenizer=semantic_tokenizer,    # optional
    )

Returned artifacts include per-claim scores and references so you can log/pickle.
"""

from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Any
import re
import math
import numpy as np

# NOTE: You already have rouge_score in the project
# from rouge_score import rouge_scorer


# ---------------------------
# Data structures
# ---------------------------

@dataclass
class EvidencePassage:
    """A retrieved passage used as evidence."""
    id: Any
    title: str
    text: str
    score: float = 0.0  # retrieval score (optional)


# ---------------------------
# Sentence splitting helper
# ---------------------------

_SENT_SPLIT_RE = re.compile(r'(?<=[.!?])\s+')

def split_sentences(text: str) -> List[str]:
    """Lightweight sentence splitter; avoids external deps."""
    text = text.strip()
    if not text:
        return []
    # Fallback if delimiter missing: treat whole passage as one sentence
    sents = _SENT_SPLIT_RE.split(text)
    return [s.strip() for s in sents if s.strip()]


# ---------------------------
# Support checking
# ---------------------------

def _nli_entails(nli_model, nli_tokenizer, premise: str, hypothesis: str, entail_label: int = 2) -> bool:
    """
    Returns True if premise => hypothesis according to NLI model.
    Typical MNLI label mapping: 0=contradiction, 1=neutral, 2=entailment.
    """
    if nli_model is None or nli_tokenizer is None:
        return False
    with np.errstate(all='ignore'):
        inputs = nli_tokenizer.encode(premise + " [SEP] " + hypothesis, return_tensors="pt").to(nli_model.device)
        logits = nli_model(inputs)["logits"]
    return int(logits.argmax(dim=1).item()) == entail_label


def find_support(
    subclaim: str,
    retrieved_bundle: List[EvidencePassage],
    scorer,  # a rouge_scorer.RougeScorer
    nli_model=None,
    nli_tokenizer=None,
    rouge_thr: float = 0.60,
    take_top_k_refs: int = 3,
) -> Tuple[bool, List[Tuple[Any, int]], float]:
    """
    Check whether a sub-claim is supported by any sentence in the retrieved bundle.

    Returns:
        supported (bool)
        refs: list of (passage_id, sentence_idx) for up to top-K supporting sentences
        best_score: best ROUGE-1 f1 (or 1.0 if NLI entailment triggered)
    """
    claim = subclaim.strip()
    hits: List[Tuple[Any, int, float]] = []
    best_score = 0.0

    for p in retrieved_bundle:
        sents = split_sentences(p.text)
        for i, sent in enumerate(sents):
            # 1) ROUGE-1 f1 as a fast lexical proxy
            r = scorer.score(claim, sent)["rouge1"].fmeasure
            if r >= rouge_thr:
                hits.append((p.id, i, r))
                best_score = max(best_score, r)
            # 2) Optional NLI (premise=sentence, hypothesis=claim)
            if nli_model is not None and nli_tokenizer is not None:
                if _nli_entails(nli_model, nli_tokenizer, sent, claim, entail_label=2):
                    hits.append((p.id, i, 1.0))
                    best_score = max(best_score, 1.0)

    # Keep distinct top-K (by score) refs
    refs: List[Tuple[Any, int]] = []
    for rid, idx, _ in sorted(hits, key=lambda x: -x[2]):
        if (rid, idx) not in refs:
            refs.append((rid, idx))
        if len(refs) >= take_top_k_refs:
            break

    return (len(refs) > 0, refs, best_score)


# ---------------------------
# Evidence “frequency” scores
# ---------------------------

def get_frequency_scores_evidence(
    subclaims: List[Dict[str, Any]],
    retrieved_bundle: List[EvidencePassage],
    scorer,  # rouge scorer
    retr_scores_by_id: Optional[Dict[Any, float]] = None,
    nli_model=None,
    nli_tokenizer=None,
    w_retr: float = 0.25,
) -> Tuple[List[float], List[List[Tuple[Any, int]]], List[float]]:
    """
    Compute evidence scores per sub-claim:
        score = (#supporting sentences) + best_match
                + w_retr * sum(retrieval_score(ref.pass_id))

    Returns:
        scores: per-claim evidence score
        refs_all: per-claim list of (passage_id, sent_idx)
        best_match: per-claim best ROUGE/NLI score
    """
    scores, refs_all, best_match = [], [], []

    for sc in subclaims:
        claim_text = sc.get("subclaim", "").strip()
        if not claim_text:
            scores.append(0.0); refs_all.append([]); best_match.append(0.0)
            continue

        supported, refs, best = find_support(
            claim_text, retrieved_bundle, scorer,
            nli_model=nli_model, nli_tokenizer=nli_tokenizer
        )
        best_match.append(best)

        if not supported:
            scores.append(0.0); refs_all.append([])
            continue

        # base: count refs + best match quality
        base = float(len(refs)) + float(best)

        # retrieval-score boost
        boost = 0.0
        if retr_scores_by_id:
            boost = sum(float(retr_scores_by_id.get(rid, 0.0)) for rid, _ in refs)

        scores.append(base + w_retr * boost)
        refs_all.append(refs)

    return scores, refs_all, best_match


# ---------------------------
# Thresholding helpers
# ---------------------------

def quantile_threshold(values: List[float], alpha: float) -> float:
    """
    Quantile-based threshold like utils.compute_threshold.
    For alpha in (0,1), returns lower quantile.
    """
    if not values:
        return float("inf")
    v = np.array(values, dtype=float)
    return float(np.quantile(v, alpha, interpolation='lower'))


# ---------------------------
# Citation helpers
# ---------------------------

def add_citations(subclaims: List[Dict[str, Any]], refs_all: List[List[Tuple[Any, int]]], tag_limit: int = 2) -> List[str]:
    """
    Attach inline citation tags like [p1234] to each accepted sub-claim.
    """
    out = []
    for sc, refs in zip(subclaims, refs_all):
        if not refs:
            continue
        tags = [f"[p{rid}]" for rid, _ in refs[:tag_limit]]
        out.append(f"{sc['subclaim']} {' '.join(tags)}".strip())
    return out


def render_bibliography(
    retrieved_bundle: List[EvidencePassage],
    tag_prefix: str = "p"
) -> str:
    """
    Render a simple reference list mapping [pID] -> title (first 1–2 sentences).
    """
    id2pass = {p.id: p for p in retrieved_bundle}
    lines = []
    for pid, p in id2pass.items():
        teaser = " ".join(split_sentences(p.text)[:2])
        lines.append(f"[{tag_prefix}{pid}] {p.title} — {teaser}")
    return "\n".join(lines)


# ---------------------------
# Merge step (uses your chat model)
# ---------------------------

def default_merge_prompt(subclaims_with_cites: List[str], query: str) -> str:
    parts = "\n".join(subclaims_with_cites)
    return (
        "You will get an instruction and parts of an answer (each may have inline citations like [p123]). "
        "Write a concise answer USING ONLY these parts; do not add new facts. Keep citations at the end of the sentences they support.\n\n"
        f"The parts:\n{parts}\n\n"
        f"The instruction:\n{query}"
    )


def merge_with_citations(
    client,
    subclaims_with_cites: List[str],
    query: str,
    model: str,
    create_merge_prompt=default_merge_prompt,
    max_tokens: int = 600,
    temperature: float = 0.0,
) -> str:
    """Run a low-temp merge using the chat model."""
    if not subclaims_with_cites:
        return "Abstain."
    prompt = create_merge_prompt(subclaims_with_cites, query)
    messages = [{"role": "user", "content": prompt}]
    completion = client.chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens, temperature=temperature
    )
    return completion.choices[0].message.content.strip()


# ---------------------------
# Glue / convenience
# ---------------------------

def build_retrieved_bundle(
    ids: List[Any], titles: List[str], texts: List[str], scores: Optional[List[float]] = None
) -> List[EvidencePassage]:
    """Build an evidence bundle from parallel lists."""
    scores = scores or [0.0] * len(ids)
    return [EvidencePassage(i, t, x, s) for i, t, x, s in zip(ids, titles, texts, scores)]


def run_sayless_fallback(
    client,
    query: str,
    base_output: str,
    subclaims: List[Dict[str, Any]],
    retrieved_bundle: List[EvidencePassage],
    chat_model: str,
    scorer,  # rouge scorer
    sayless_threshold: Optional[float] = None,
    sayless_alpha: Optional[float] = None,  # if provided, compute quantile threshold from claim scores
    retr_scores_by_id: Optional[Dict[Any, float]] = None,
    nli_model=None,
    nli_tokenizer=None,
    w_retr: float = 0.25,
    tag_limit: int = 2,
    include_bibliography: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    """
    High-level helper that:
      1) scores sub-claims with evidence,
      2) filters by threshold (fixed or quantile),
      3) merges with citations,
      4) returns (merged_answer, artifacts).

    Returns:
      merged_answer (str)
      artifacts dict with:
        - scores
        - refs_all
        - best_match
        - accepted_subclaims
        - accepted_refs
        - threshold_used
        - bibliography (if requested)
    """
    # 1) Evidence scores
    scores, refs_all, best_match = get_frequency_scores_evidence(
        subclaims=subclaims,
        retrieved_bundle=retrieved_bundle,
        scorer=scorer,
        retr_scores_by_id=retr_scores_by_id,
        nli_model=nli_model,
        nli_tokenizer=nli_tokenizer,
        w_retr=w_retr,
    )

    # 2) Decide threshold
    if sayless_threshold is None and sayless_alpha is not None:
        sayless_threshold = quantile_threshold(scores, sayless_alpha)
    if sayless_threshold is None:
        # Reasonable conservative default: at least one supporting sentence
        sayless_threshold = 1.0

    # 3) Filter sub-claims
    accepted_subclaims = [sc for sc, s in zip(subclaims, scores) if s >= sayless_threshold]
    accepted_refs     = [r  for r,  s in zip(refs_all,  scores) if s >= sayless_threshold]

    # 4) Merge with citations (inline tags)
    subclaims_with_cites = add_citations(accepted_subclaims, accepted_refs, tag_limit=tag_limit)
    merged = merge_with_citations(
        client=client,
        subclaims_with_cites=subclaims_with_cites,
        query=query,
        model=chat_model,
    )

    # 5) Optional bibliography
    bib = render_bibliography(retrieved_bundle) if include_bibliography else ""

    if include_bibliography and merged.strip() != "Abstain.":
        merged = f"{merged}\n\nReferences:\n{bib}"

    artifacts = {
        "scores": scores,
        "refs_all": refs_all,
        "best_match": best_match,
        "accepted_subclaims": accepted_subclaims,
        "accepted_refs": accepted_refs,
        "threshold_used": sayless_threshold,
        "bibliography": bib if include_bibliography else None,
        "base_output": base_output,
    }
    return merged, artifacts
