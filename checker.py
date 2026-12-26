"""Deterministic grounding checker for support policy Q&A.

Given a reference document and an AI-generated answer, splits both into
claims/sentences and assigns each answer claim one of five verdicts:

    - supported:    strongly backed by a reference sentence with no conflicts
    - partial:      shares policy terms but adds unverified details or numbers
    - contradicted: conflicts with the reference on negation, numbers, or antonyms
    - unsupported:  on-topic enough to sound plausible, but absent from the policy
    - off_topic:    minimal overlap with the reference document as a whole

Optionally accepts a list of required facts and flags any that the answer
omitted or contradicted.

Uses only the Python standard library so it runs anywhere with one command.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


# ---------------------------------------------------------------------------
# Constants & linguistic tables
# ---------------------------------------------------------------------------

ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "e.g", "i.e",
    "no", "inc", "ltd", "co", "st", "ave", "u.s", "u.k",
}

CONTRACTIONS = {
    "can't": "cannot",
    "cannot": "cannot",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "won't": "will not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "shouldn't": "should not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "mustn't": "must not",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "you're": "you are",
    "you'll": "you will",
    "you've": "you have",
    "we're": "we are",
    "we'll": "we will",
    "we've": "we have",
    "they're": "they are",
    "they'll": "they will",
    "i'm": "i am",
    "i've": "i have",
    "i'd": "i would",
    "we'd": "we would",
    "you'd": "you would",
}

WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
    "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "once",
    "here", "there", "where", "why", "how", "both", "each", "few", "more",
    "most", "other", "some", "such", "own", "same", "so", "than", "too",
    "very", "of", "as", "is", "am", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "shall", "should", "can", "could", "may", "might", "must", "get",
    "got", "it", "its", "this", "that", "these", "those", "you", "your",
    "yours", "we", "our", "ours", "us", "they", "their", "them", "i", "my",
    "me", "he", "him", "his", "she", "her", "who", "whom", "which", "what",
    "just", "also", "still", "even", "really", "please", "thank", "thanks",
    "hi", "hello", "hey", "sure", "yes", "well", "ok", "okay", "any",
    "make", "made", "take", "taken", "give", "given", "let", "need",
}

# Negation tokens tracked separately (never silently discarded as stopwords).
NEGATION_CUES = {
    "not", "no", "never", "none", "nothing", "cannot", "neither", "nor",
    "without", "unlikely", "unable", "refuse", "deny", "denied",
}

CLAUSE_BREAK_TOKENS = {
    "but", "however", "unless", "except", "although", "whereas", "while",
    "though", "yet", "otherwise",
}

# Unambiguous state/eligibility antonyms safe for cross-sentence checks
# (avoids pairing unrelated noun phrases like "no restocking fee" vs "free shipping").
_RAW_STATE_ANTONYM_PAIRS: list[tuple[str, str]] = [
    ("opened", "unopened"),
    ("used", "unused"),
    ("washed", "unwashed"),
    ("worn", "unworn"),
    ("damaged", "undamaged"),
    ("refundable", "nonrefundable"),
    ("eligible", "ineligible"),
    ("available", "unavailable"),
    ("allowed", "prohibited"),
    ("allowed", "forbidden"),
]

# Broader antonym pairs checked only against the best-matching reference sentence.
_RAW_ANTONYM_PAIRS: list[tuple[str, str]] = _RAW_STATE_ANTONYM_PAIRS + [
    ("free", "paid"),
    ("free", "pay"),
    ("free", "fee"),
    ("free", "charge"),
    ("free", "cost"),
    ("accepted", "rejected"),
    ("accepted", "refused"),
    ("automatic", "manual"),
    ("included", "excluded"),
    ("covered", "excluded"),
    ("always", "never"),
    ("full", "partial"),
    ("new", "used"),
    ("domestic", "international"),
]

# Light spelling normalization for common US/UK variants.
SPELLING_MAP = {
    "canceled": "cancelled",
    "canceling": "cancelling",
    "color": "colour",
    "honour": "honor",
    "refunded": "refund",
    "businessdays": "business day",
}

# Standalone greetings/sign-offs that carry no factual policy claim.
FILLER_PATTERNS = [
    re.compile(r"^(hi|hello|hey|dear\b[^,.]*)[!.,]*$", re.IGNORECASE),
    re.compile(r"^(thanks|thank you)( for (reaching out|contacting us))?[!.,]*$", re.IGNORECASE),
    re.compile(r"^(let me know if you have any (other )?questions|happy to help|feel free to ask)[!.,]*$", re.IGNORECASE),
    re.compile(r"^(best|kind|warm)?\s*(regards|cheers|sincerely)[!.,]*$", re.IGNORECASE),
]

# Duration units normalized to a common key.
DURATION_UNITS = {
    "hour": "hour", "hours": "hour", "hr": "hour", "hrs": "hour",
    "day": "day", "days": "day",
    "business_day": "business_day",
    "week": "week", "weeks": "week",
    "month": "month", "months": "month",
    "year": "year", "years": "year",
}

CURRENCY_SYMBOLS = {"$": "usd", "€": "eur", "£": "gbp"}

CURRENCY_WORDS = {
    "dollar": "usd", "dollars": "usd", "usd": "usd",
    "euro": "eur", "euros": "eur", "eur": "eur",
    "pound": "gbp", "pounds": "gbp", "gbp": "gbp",
}

# Verdicts
SUPPORTED = "supported"
PARTIAL = "partial"
CONTRADICTED = "contradicted"
UNSUPPORTED = "unsupported"
OFF_TOPIC = "off_topic"

# Pure-word terms ignored when checking "unverified extra words" because they
# are vague discourse verbs/modifiers that don't introduce new policy facts.
SOFT_WORDS = {
    "able", "about", "across", "act", "actually", "after", "already", "amount",
    "apply", "area", "ask", "back", "base", "basic", "before", "begin", "best",
    "better", "call", "case", "change", "check", "clear", "clearly", "come",
    "common", "complete", "condition", "contact", "cover", "current", "customer",
    "detail", "different", "directly", "easily", "easy", "either", "ensure",
    "entire", "even", "every", "everything", "expect", "feel", "find", "follow",
    "fully", "general", "generally", "go", "good", "great", "help", "helpful",
    "important", "include", "info", "information", "instead", "issue", "item",
    "keep", "kind", "know", "later", "like", "likely", "look", "main", "many",
    "matter", "mean", "method", "might", "more", "most", "much", "note", "now",
    "number", "offer", "once", "open", "option", "order", "part", "past",
    "person", "place", "plan", "policy", "possible", "process", "product",
    "provide", "purchase", "put", "question", "quick", "quickly", "reach",
    "read", "receive", "refer", "regard", "related", "remain", "report",
    "request", "require", "right", "rule", "say", "see", "send", "sent",
    "service", "share", "show", "simply", "since", "soon", "standard", "start",
    "state", "step", "subject", "support", "system", "team", "tell", "term",
    "thing", "think", "time", "total", "try", "type", "use", "using", "usually",
    "want", "way", "whole", "work", "write",
}

# Policy anchor stems: if a claim uses none of these or document terms,
# it is much more likely off-topic than an unsupported policy claim.
SUPPORT_DOMAIN_TERMS = {
    "refund", "return", "ship", "deliver", "delivery", "order", "item",
    "product", "purchas", "buy", "exchang", "warranty", "guarante", "fee",
    "charge", "price", "cost", "pay", "payment", "credit", "card", "account",
    "support", "policy", "polici", "custom", "discount", "coupon", "promo",
    "cancel", "replac", "damage", "defect", "receipt", "store", "gift",
    "loyalty", "point", "member", "tier", "phone", "email", "chat", "label",
    "pickup", "courier", "track", "eligibl", "packag", "claim",
}

NUMBER_RE = r"\d+(?:\.\d+)?"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NumericFact:
    kind: str           # "money", "percent", "duration", "number"
    unit: str           # e.g. "usd", "day", "business_day", "%", ""
    low: float
    high: float
    raw: str

    def matches(self, other: NumericFact) -> bool:
        """True if this fact is compatible with ``other`` (equal or inside range)."""
        if self.kind != other.kind or self.unit != other.unit:
            return False
        # Overlap check handles exact matches (30 == 30) and ranges (5-7 vs 6).
        return self.low <= other.high and other.low <= self.high


@dataclass
class SentenceInfo:
    text: str
    stems: set[str]
    stem_counts: Counter[str]
    polarity: dict[str, bool]      # stem -> True if locally negated
    negated_prefix_stems: set[str] # stems that came from "non-X"
    facts: list[NumericFact]
    emails: set[str]
    urls: set[str]


@dataclass
class ClaimResult:
    claim: str
    verdict: str
    reason: str
    evidence: str | None
    score: float
    unmatched_terms: list[str]


@dataclass
class RequiredFactResult:
    fact: str
    status: str         # "covered", "contradicted", "missing"
    matched_claim: str | None
    reason: str


@dataclass
class GroundingReport:
    overall_verdict: str
    summary: str
    claims: list[ClaimResult]
    required_facts: list[RequiredFactResult]
    omitted_facts: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Text preprocessing & feature extraction
# ---------------------------------------------------------------------------

def _clean_markdown(text: str) -> str:
    """Remove light markdown formatting without altering factual text."""
    text = re.sub(r"^\s{0,3}#{1,6}\s+", "", text)
    text = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    return text.strip()


def _is_filler(sentence: str) -> bool:
    s = sentence.strip()
    return any(pat.match(s) for pat in FILLER_PATTERNS)


def split_claims(text: str) -> list[str]:
    """Split text into individual claim sentences, preserving bullets."""
    if not text or not text.strip():
        return []

    claims: list[str] = []
    for raw_line in text.splitlines():
        line = _clean_markdown(raw_line)
        if not line:
            continue

        # Protect decimal numbers and abbreviations before splitting on punctuation.
        protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", line)
        protected = re.sub(r"\b([A-Za-z])\.([A-Za-z])\.", r"\1<DOT>\2<DOT>", protected)

        parts = re.split(r"(?<=[.!?])\s+|;\s+", protected)
        for part in parts:
            s = part.replace("<DOT>", ".").strip()
            if not s:
                continue
            # Merge trailing lone abbreviation fragment with the previous claim.
            if claims and s.rstrip(".").lower() in ABBREVIATIONS:
                claims[-1] = f"{claims[-1]} {s}"
                continue
            if _is_filler(s):
                continue
            claims.append(s)

    return claims


def _normalize_contractions_and_numbers(text: str) -> str:
    out = text.replace("’", "'").replace("‘", "'")
    # Convert hyphenated currency/durations gently: "14-day" -> "14 day".
    out = re.sub(rf"({NUMBER_RE})-(hour|day|week|month|year|business)s?\b", r"\1 \2", out, flags=re.IGNORECASE)
    # Normalize "non-refundable" style prefixes so they stay distinguishable.
    out = re.sub(r"\bnon-([a-zA-Z]+)", r"non\1", out)
    # Expand common contractions.
    def _expand(match: re.Match[str]) -> str:
        word = match.group(0).lower()
        return CONTRACTIONS.get(word, word)

    out = re.sub(r"\b[a-zA-Z]+'[a-zA-Z]+\b", _expand, out)
    # Normalize spelled-out numbers ("thirty days" -> "30 days").
    def _num_word(match: re.Match[str]) -> str:
        return str(WORD_NUMBERS[match.group(0).lower()])

    num_pattern = r"\b(" + "|".join(WORD_NUMBERS.keys()) + r")\b"
    out = re.sub(num_pattern, _num_word, out, flags=re.IGNORECASE)
    return out


def stem_token(token: str) -> str:
    """Apply lightweight, prefix-preserving suffix stripping.

    Preserves negation prefixes (un-, non-, in-, dis-) so words like
    ``unused`` never collapse onto ``used``.
    """
    t = token.lower()
    t = SPELLING_MAP.get(t, t)

    if len(t) <= 3:
        return t

    # Keep negative-prefix stems intact; stem only the root if long enough.
    if t.startswith("non") and len(t) > 6:
        return "non" + stem_token(t[3:])

    # Common derivational suffixes (ordered longest first).
    if t.endswith("ization") and len(t) > 9:
        return t[:-7]
    if t.endswith("isation") and len(t) > 9:
        return t[:-7]
    if t.endswith("ation") and len(t) > 7:
        return t[:-5]
    if t.endswith("ition") and len(t) > 7:
        return t[:-5]
    if t.endswith("tion") and len(t) > 6:
        return t[:-3]
    if t.endswith("ment") and len(t) > 6:
        return t[:-4]
    if t.endswith("ness") and len(t) > 6:
        return t[:-4]
    if t.endswith("able") and len(t) > 6:
        return t[:-4]
    if t.endswith("ible") and len(t) > 6:
        return t[:-4]
    if t.endswith("ally") and len(t) > 6:
        return t[:-4]
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("ied") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("ing") and len(t) > 5:
        root = t[:-3]
        if len(root) > 2 and root[-1] == root[-2]:
            root = root[:-1]
        return root
    if t.endswith("ers") and len(t) > 5:
        return t[:-3]
    if t.endswith("ed") and len(t) > 4:
        root = t[:-2]
        if len(root) > 2 and root[-1] == root[-2]:
            root = root[:-1]
        # Avoid turning "used" -> "us"; keep "used" intact.
        if t in {"used", "unused"}:
            return t
        return root
    if t.endswith("es") and len(t) > 4 and t[-3] in "sxzho":
        return t[:-2]
    if t.endswith("ly") and len(t) > 5:
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss") and len(t) > 3:
        return t[:-1]

    return t


STATE_ANTONYM_PAIRS: list[tuple[str, str]] = [(stem_token(a), stem_token(b)) for a, b in _RAW_STATE_ANTONYM_PAIRS]
ANTONYM_PAIRS: list[tuple[str, str]] = [(stem_token(a), stem_token(b)) for a, b in _RAW_ANTONYM_PAIRS]


def _extract_numeric_facts(normalized: str) -> list[NumericFact]:
    """Extract currency, percentage, duration, and standalone numeric facts."""
    facts: list[NumericFact] = []
    consumed_spans: list[tuple[int, int]] = []

    def _is_consumed(start: int, end: int) -> bool:
        return any(s < end and start < e for s, e in consumed_spans)

    # 1. Currency symbols: $15, $19.99, $5-$10
    for m in re.finditer(rf"([$€£])\s*({NUMBER_RE})(?:\s*(?:-|to)\s*\$?\s*({NUMBER_RE}))?", normalized):
        sym, n1, n2 = m.group(1), float(m.group(2)), m.group(3)
        high = float(n2) if n2 else n1
        facts.append(NumericFact("money", CURRENCY_SYMBOLS[sym], min(n1, high), max(n1, high), m.group(0).strip()))
        consumed_spans.append(m.span())

    # 2. Currency words: 15 dollars
    for m in re.finditer(rf"\b({NUMBER_RE})(?:\s*(?:-|to)\s*({NUMBER_RE}))?\s+(dollars?|euros?|pounds?|usd|eur|gbp)\b", normalized, re.IGNORECASE):
        if _is_consumed(*m.span()):
            continue
        n1, n2, word = float(m.group(1)), m.group(2), m.group(3).lower()
        high = float(n2) if n2 else n1
        facts.append(NumericFact("money", CURRENCY_WORDS[word], min(n1, high), max(n1, high), m.group(0).strip()))
        consumed_spans.append(m.span())

    # 3. Percentages: 15%, 10 to 20 percent
    for m in re.finditer(rf"\b({NUMBER_RE})(?:\s*(?:-|to)\s*({NUMBER_RE}))?\s*(%|percent)\b", normalized, re.IGNORECASE):
        if _is_consumed(*m.span()):
            continue
        n1, n2 = float(m.group(1)), m.group(2)
        high = float(n2) if n2 else n1
        facts.append(NumericFact("percent", "%", min(n1, high), max(n1, high), m.group(0).strip()))
        consumed_spans.append(m.span())

    # 4. Durations: "5 to 7 business days", "30 days", "2-year"
    dur_re = rf"\b({NUMBER_RE})(?:\s*(?:-|to)\s*({NUMBER_RE}))?\s+(business\s+days?|hours?|hrs?|days?|weeks?|months?|years?)\b"
    for m in re.finditer(dur_re, normalized, re.IGNORECASE):
        if _is_consumed(*m.span()):
            continue
        n1, n2, unit_raw = float(m.group(1)), m.group(2), m.group(3).lower()
        high = float(n2) if n2 else n1
        unit_key = "business_day" if "business" in unit_raw else DURATION_UNITS.get(unit_raw, unit_raw)
        facts.append(NumericFact("duration", unit_key, min(n1, high), max(n1, high), m.group(0).strip()))
        consumed_spans.append(m.span())

    # 5. Standalone numbers (ignore years inside email/URLs if any).
    for m in re.finditer(rf"\b({NUMBER_RE})\b", normalized):
        if _is_consumed(*m.span()):
            continue
        val = float(m.group(1))
        facts.append(NumericFact("number", "", val, val, m.group(0)))

    return facts


def analyze_sentence(text: str) -> SentenceInfo:
    """Extract stems, local negation polarity, numeric facts, emails, and URLs."""
    emails = {e.lower() for e in re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)}
    urls = {u.lower().rstrip(".,;)") for u in re.findall(r"https?://\S+", text)}

    # Remove emails/URLs before word tokenization so domains don't pollute stems.
    stripped = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", " ", text)
    stripped = re.sub(r"https?://\S+", " ", stripped)

    normalized = _normalize_contractions_and_numbers(stripped)
    facts = _extract_numeric_facts(normalized)

    # Preserve punctuation markers for clause-bounded negation scope.
    raw_tokens = re.findall(r"[a-zA-Z]+|[,;:]", normalized.lower())

    stems: set[str] = set()
    stem_counts: Counter[str] = Counter()
    polarity: dict[str, bool] = {}
    negated_prefix_stems: set[str] = set()

    neg_remaining = 0
    neg_is_determiner = False
    negated_any_content = False
    for tok in raw_tokens:
        if tok in {",", ";", ":"} or tok in CLAUSE_BREAK_TOKENS:
            neg_remaining = 0
            neg_is_determiner = False
            negated_any_content = False
            continue

        if tok in NEGATION_CUES:
            # Determiner "no" scopes over the immediately following noun phrase
            # (e.g. "no restocking fee on eligible returns"), whereas "not"/"never"
            # scopes slightly wider across verb/predicate phrases.
            neg_is_determiner = tok == "no"
            neg_remaining = 2 if neg_is_determiner else 4
            negated_any_content = False
            continue

        # End negation scope at prepositions/copulas once the negated noun phrase ends.
        if (
            neg_remaining > 0
            and neg_is_determiner
            and negated_any_content
            and tok in {"is", "are", "was", "were", "be", "on", "in", "at", "for", "with", "during", "within"}
        ):
            neg_remaining = 0
            neg_is_determiner = False
            negated_any_content = False
            continue

        is_non_prefix = tok.startswith("non") and len(tok) > 6
        if tok in STOPWORDS or len(tok) <= 1:
            if neg_remaining > 0 and tok not in {"a", "an", "the", "to", "for", "of", "be", "is", "are"}:
                neg_remaining -= 1
            continue

        stem = stem_token(tok)
        stems.add(stem)
        stem_counts[stem] += 1

        negated_here = neg_remaining > 0 or is_non_prefix
        if is_non_prefix:
            negated_prefix_stems.add(stem)

        # If a stem appears negated anywhere in the clause, record it (don't overwrite True with False).
        polarity[stem] = polarity.get(stem, False) or negated_here
        if neg_remaining > 0:
            neg_remaining -= 1
            negated_any_content = True

    return SentenceInfo(
        text=text,
        stems=stems,
        stem_counts=stem_counts,
        polarity=polarity,
        negated_prefix_stems=negated_prefix_stems,
        facts=facts,
        emails=emails,
        urls=urls,
    )


# ---------------------------------------------------------------------------
# Similarity & conflict detection
# ---------------------------------------------------------------------------

def _build_idf(sentences: Iterable[SentenceInfo]) -> dict[str, float]:
    sents = list(sentences)
    n = max(len(sents), 1)
    df: Counter[str] = Counter()
    for s in sents:
        for stem in s.stems:
            df[stem] += 1
    return {stem: math.log((n + 1) / (count + 1)) + 1.0 for stem, count in df.items()}


def _score_pair(claim: SentenceInfo, ref: SentenceInfo, idf: dict[str, float]) -> tuple[float, float, int]:
    """Return (combined_score, claim_coverage, shared_count)."""
    if not claim.stems or not ref.stems:
        return 0.0, 0.0, 0

    shared = claim.stems & ref.stems
    shared_count = len(shared)
    if shared_count == 0:
        return 0.0, 0.0, 0

    default_w = 1.5
    claim_weight = sum(idf.get(s, default_w) for s in claim.stems)
    ref_weight = sum(idf.get(s, default_w) for s in ref.stems)
    shared_weight = sum(idf.get(s, default_w) for s in shared)

    claim_cov = shared_weight / claim_weight if claim_weight else 0.0
    dice = (2.0 * shared_weight) / (claim_weight + ref_weight) if (claim_weight + ref_weight) else 0.0
    combined = 0.65 * claim_cov + 0.35 * dice
    return combined, claim_cov, shared_count


def _find_numeric_conflict(claim: SentenceInfo, ref: SentenceInfo) -> str | None:
    """Detect conflicting numeric facts of the same kind and unit."""
    for cf in claim.facts:
        if cf.kind == "number":
            continue
        same_kind = [rf for rf in ref.facts if rf.kind == cf.kind and rf.unit == cf.unit]
        if same_kind and not any(cf.matches(rf) for rf in same_kind):
            expected = ", ".join(rf.raw for rf in same_kind)
            return f"Numeric mismatch: answer says '{cf.raw}', reference says '{expected}'."
    return None


def _find_unmatched_facts(claim: SentenceInfo, doc_facts: list[NumericFact], ref: SentenceInfo) -> list[str]:
    """Return claim numeric facts not found anywhere in the reference."""
    missing: list[str] = []
    pool = ref.facts + doc_facts
    for cf in claim.facts:
        if cf.kind == "number" and any(cf.low == pf.low for pf in pool):
            continue
        if not any(cf.matches(pf) for pf in pool):
            missing.append(cf.raw)
    return missing


def _find_polarity_conflict(claim: SentenceInfo, ref: SentenceInfo) -> str | None:
    """Detect local negation flips or antonym swaps against a matched sentence."""
    shared = claim.stems & ref.stems

    # 1. Direct negation flip on a shared content stem (skip ultra-generic soft verbs).
    for stem in sorted(shared):
        c_neg = claim.polarity.get(stem, False)
        r_neg = ref.polarity.get(stem, False)
        if c_neg != r_neg and (stem not in SOFT_WORDS or stem in {"offer", "cover", "include", "require"}):
            side = "negated" if c_neg else "affirmed"
            ref_side = "negated" if r_neg else "affirmed"
            return f"Polarity mismatch on '{stem}' (answer {side}, reference {ref_side})."

    # 2. "non-X" in one sentence vs affirmed "X" in the other.
    for neg_stem in sorted(claim.negated_prefix_stems):
        base = neg_stem[3:]
        if base in ref.stems and not ref.polarity.get(base, False):
            return f"Polarity mismatch: answer says '{neg_stem}', reference affirms '{base}'."
    for neg_stem in sorted(ref.negated_prefix_stems):
        base = neg_stem[3:]
        if base in claim.stems and not claim.polarity.get(base, False):
            return f"Polarity mismatch: answer affirms '{base}', reference says '{neg_stem}'."

    # 3. Direct antonym pairs across claim and reference.
    for a, b in ANTONYM_PAIRS:
        if a in claim.stems and b in ref.stems:
            if claim.polarity.get(a, False) == ref.polarity.get(b, False):
                return f"Contradictory terms: answer uses '{a}', reference uses '{b}'."
        if b in claim.stems and a in ref.stems:
            if claim.polarity.get(b, False) == ref.polarity.get(a, False):
                return f"Contradictory terms: answer uses '{b}', reference uses '{a}'."

    return None


def _evaluate_claim(
    claim_info: SentenceInfo,
    ref_infos: list[SentenceInfo],
    idf: dict[str, float],
    doc_stems: set[str],
    doc_facts: list[NumericFact],
    doc_emails: set[str],
    doc_urls: set[str],
) -> ClaimResult:
    if not claim_info.stems and not claim_info.facts:
        return ClaimResult(
            claim=claim_info.text,
            verdict=OFF_TOPIC,
            reason="No checkable factual terms found in this sentence.",
            evidence=None,
            score=0.0,
            unmatched_terms=[],
        )

    # Best-matching reference sentence.
    best_ref: SentenceInfo | None = None
    best_score = 0.0
    best_cov = 0.0
    best_shared = 0
    for ref in ref_infos:
        score, cov, shared = _score_pair(claim_info, ref, idf)
        if score > best_score:
            best_score, best_cov, best_shared = score, cov, shared
            best_ref = ref

    # Document-level overlap (helps distinguish off-topic vs unsupported vs synthesis).
    doc_shared_stems = claim_info.stems & doc_stems
    doc_cov = len(doc_shared_stems) / len(claim_info.stems) if claim_info.stems else 0.0
    domain_hits = claim_info.stems & SUPPORT_DOMAIN_TERMS

    # Raw unmatched terms relative to the entire reference document.
    unmatched_doc = sorted(s for s in claim_info.stems - doc_stems if s not in SOFT_WORDS)
    unmatched_facts = _find_unmatched_facts(claim_info, doc_facts, best_ref) if best_ref else [f.raw for f in claim_info.facts]
    unmatched_emails = sorted(claim_info.emails - doc_emails)
    unmatched_urls = sorted(claim_info.urls - doc_urls)

    # 1. Off-topic check: essentially no overlap with the document or its domain.
    if (
        len(doc_shared_stems) == 0
        and len(domain_hits) == 0
        and not claim_info.emails
        and not claim_info.urls
    ) or (doc_cov < 0.20 and len(doc_shared_stems) <= 1 and len(domain_hits) == 0):
        return ClaimResult(
            claim=claim_info.text,
            verdict=OFF_TOPIC,
            reason="Very low overlap with the reference document and its topic.",
            evidence=None,
            score=round(best_score, 3),
            unmatched_terms=unmatched_doc,
        )

    # 2. Contradiction checks against the best-matching reference sentence first,
    # then antonym conflicts against any other sentence sharing a subject noun.
    if best_ref is not None and (best_shared >= 2 or best_cov >= 0.30):
        num_conflict = _find_numeric_conflict(claim_info, best_ref)
        if num_conflict:
            return ClaimResult(
                claim=claim_info.text,
                verdict=CONTRADICTED,
                reason=num_conflict,
                evidence=best_ref.text,
                score=round(best_score, 3),
                unmatched_terms=unmatched_doc + unmatched_facts,
            )

        pol_conflict = _find_polarity_conflict(claim_info, best_ref)
        if pol_conflict:
            return ClaimResult(
                claim=claim_info.text,
                verdict=CONTRADICTED,
                reason=pol_conflict,
                evidence=best_ref.text,
                score=round(best_score, 3),
                unmatched_terms=unmatched_doc,
            )

    # Secondary scan: if best_ref didn't already strongly cover the claim, check
    # whether it contradicts a strict item/eligibility state in another sentence
    # (e.g., matching "eligible" / "refund" in sentence 1 while violating "unopened"
    # in sentence 2).
    if best_cov < 0.80:
        for ref in ref_infos:
            if ref is best_ref:
                continue
            shared = claim_info.stems & ref.stems
            if not shared:
                continue
            has_domain_subject = bool(shared & SUPPORT_DOMAIN_TERMS)
            if not has_domain_subject and len(shared) < 2:
                continue
            for neg_stem in sorted(claim_info.negated_prefix_stems):
                base = neg_stem[3:]
                if base in ref.stems and not ref.polarity.get(base, False):
                    return ClaimResult(
                        claim=claim_info.text,
                        verdict=CONTRADICTED,
                        reason=f"Polarity mismatch: answer says '{neg_stem}', reference affirms '{base}'.",
                        evidence=ref.text,
                        score=round(best_score, 3),
                        unmatched_terms=unmatched_doc,
                    )
            for neg_stem in sorted(ref.negated_prefix_stems):
                base = neg_stem[3:]
                if base in claim_info.stems and not claim_info.polarity.get(base, False):
                    return ClaimResult(
                        claim=claim_info.text,
                        verdict=CONTRADICTED,
                        reason=f"Polarity mismatch: answer affirms '{base}', reference says '{neg_stem}'.",
                        evidence=ref.text,
                        score=round(best_score, 3),
                        unmatched_terms=unmatched_doc,
                    )
            for a, b in STATE_ANTONYM_PAIRS:
                if a in claim_info.stems and b in ref.stems and claim_info.polarity.get(a, False) == ref.polarity.get(b, False):
                    return ClaimResult(
                        claim=claim_info.text,
                        verdict=CONTRADICTED,
                        reason=f"Contradictory terms: answer uses '{a}', reference uses '{b}'.",
                        evidence=ref.text,
                        score=round(best_score, 3),
                        unmatched_terms=unmatched_doc,
                    )
                if b in claim_info.stems and a in ref.stems and claim_info.polarity.get(b, False) == ref.polarity.get(a, False):
                    return ClaimResult(
                        claim=claim_info.text,
                        verdict=CONTRADICTED,
                        reason=f"Contradictory terms: answer uses '{b}', reference uses '{a}'.",
                        evidence=ref.text,
                        score=round(best_score, 3),
                        unmatched_terms=unmatched_doc,
                    )

    # Also check unmatched emails / URLs (invented contact details are risky hallucinations).
    if unmatched_emails or unmatched_urls:
        invented = unmatched_emails + unmatched_urls
        verdict = PARTIAL if best_cov >= 0.40 else UNSUPPORTED
        return ClaimResult(
            claim=claim_info.text,
            verdict=verdict,
            reason=f"Introduces contact/link not found in reference: {', '.join(invented)}.",
            evidence=best_ref.text if best_ref and best_shared >= 2 else None,
            score=round(best_score, 3),
            unmatched_terms=unmatched_doc + invented,
        )

    # 3. Supported vs Partial vs Unsupported.
    if best_ref is not None:
        # Terms in the claim absent from the best sentence (excluding soft words).
        missing_from_best = sorted(s for s in claim_info.stems - best_ref.stems if s not in SOFT_WORDS)
        no_extra_facts = not unmatched_facts

        if no_extra_facts and (
            (best_cov >= 0.72 and len(missing_from_best) <= 1)
            or (doc_cov >= 0.85 and len(unmatched_doc) == 0 and best_shared >= 2)
        ):
            return ClaimResult(
                claim=claim_info.text,
                verdict=SUPPORTED,
                reason="Closely matches the reference sentence with consistent facts and polarity.",
                evidence=best_ref.text,
                score=round(best_score, 3),
                unmatched_terms=[],
            )

        # Partial: clearly anchored in a reference sentence, but adds extra unverified info.
        if best_shared >= 2 and (best_cov >= 0.35 or doc_cov >= 0.45):
            extras = unmatched_doc + unmatched_facts
            if extras:
                reason = f"Partially matches the reference, but adds unverified details: {', '.join(extras)}."
            else:
                reason = "Partially matches the reference; wording or qualifiers combine details not directly stated together."
            return ClaimResult(
                claim=claim_info.text,
                verdict=PARTIAL,
                reason=reason,
                evidence=best_ref.text,
                score=round(best_score, 3),
                unmatched_terms=extras,
            )

    # 4. Unsupported: plausible/on-topic support claim not backed by the policy.
    extras = unmatched_doc + unmatched_facts
    detail = f" Unverified terms: {', '.join(extras[:6])}." if extras else ""
    return ClaimResult(
        claim=claim_info.text,
        verdict=UNSUPPORTED,
        reason=f"On-topic claim is not supported by the reference document.{detail}",
        evidence=best_ref.text if best_ref and best_shared >= 2 else None,
        score=round(best_score, 3),
        unmatched_terms=extras,
    )


def _check_required_facts(
    required_facts: list[str],
    answer_infos: list[SentenceInfo],
    idf: dict[str, float],
) -> tuple[list[RequiredFactResult], list[str]]:
    results: list[RequiredFactResult] = []
    omitted: list[str] = []

    answer_stems: set[str] = set().union(*(a.stems for a in answer_infos)) if answer_infos else set()
    answer_facts = [f for a in answer_infos for f in a.facts]

    for fact_text in required_facts:
        f_info = analyze_sentence(fact_text)
        best_ans: SentenceInfo | None = None
        best_score = 0.0
        best_cov = 0.0
        best_shared = 0

        for ans in answer_infos:
            score, cov, shared = _score_pair(f_info, ans, idf)
            if score > best_score:
                best_score, best_cov, best_shared = score, cov, shared
                best_ans = ans

        if best_ans is not None and (best_shared >= 2 or best_cov >= 0.35):
            num_conflict = _find_numeric_conflict(f_info, best_ans)
            if num_conflict:
                results.append(RequiredFactResult(fact_text, "contradicted", best_ans.text, num_conflict))
                omitted.append(fact_text)
                continue
            pol_conflict = _find_polarity_conflict(f_info, best_ans)
            if pol_conflict:
                results.append(RequiredFactResult(fact_text, "contradicted", best_ans.text, pol_conflict))
                omitted.append(fact_text)
                continue

        # Also check document-wide coverage across multiple answer sentences.
        meaningful_fact_stems = {s for s in f_info.stems if s not in SOFT_WORDS} or f_info.stems
        covered_stems = meaningful_fact_stems & answer_stems
        doc_cov = len(covered_stems) / len(meaningful_fact_stems) if meaningful_fact_stems else 0.0
        facts_present = all(
            any(ff.matches(af) for af in answer_facts)
            for ff in f_info.facts
            if ff.kind != "number"
        )

        if facts_present and (best_cov >= 0.62 or doc_cov >= 0.72):
            results.append(
                RequiredFactResult(
                    fact_text,
                    "covered",
                    best_ans.text if best_ans else None,
                    "Present in the answer.",
                )
            )
        else:
            results.append(
                RequiredFactResult(
                    fact_text,
                    "missing",
                    None,
                    "Required policy fact was left out of the answer.",
                )
            )
            omitted.append(fact_text)

    return results, omitted


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def check_grounding(
    reference: str,
    answer: str,
    required_facts: list[str] | None = None,
) -> GroundingReport:
    """Evaluate how well ``answer`` is grounded in ``reference``.

    Args:
        reference: Source policy document text.
        answer: AI assistant's answer to evaluate.
        required_facts: Optional list of key facts expected in the answer.

    Returns:
        A ``GroundingReport`` with per-claim verdicts, an overall verdict,
        and any omitted required facts.
    """
    ref_sentences = split_claims(reference)
    ans_claims = split_claims(answer)

    ref_infos = [analyze_sentence(s) for s in ref_sentences]
    ans_infos = [analyze_sentence(c) for c in ans_claims]

    if not ans_infos:
        req_results, omitted = (
            _check_required_facts(required_facts, [], _build_idf(ref_infos))
            if required_facts
            else ([], [])
        )
        return GroundingReport(
            overall_verdict="ungrounded",
            summary="Answer contains no factual claims to verify.",
            claims=[],
            required_facts=req_results,
            omitted_facts=omitted,
        )

    idf = _build_idf(ref_infos)
    doc_stems: set[str] = set().union(*(r.stems for r in ref_infos)) if ref_infos else set()
    doc_facts = [f for r in ref_infos for f in r.facts]
    doc_emails: set[str] = set().union(*(r.emails for r in ref_infos)) if ref_infos else set()
    doc_urls: set[str] = set().union(*(r.urls for r in ref_infos)) if ref_infos else set()

    claim_results = [
        _evaluate_claim(c_info, ref_infos, idf, doc_stems, doc_facts, doc_emails, doc_urls)
        for c_info in ans_infos
    ]

    req_results: list[RequiredFactResult] = []
    omitted: list[str] = []
    if required_facts:
        req_results, omitted = _check_required_facts(required_facts, ans_infos, idf)

    verdicts = [c.verdict for c in claim_results]
    if any(v == CONTRADICTED for v in verdicts):
        overall = "ungrounded"
    elif all(v == SUPPORTED for v in verdicts) and not omitted:
        overall = "grounded"
    elif all(v in {UNSUPPORTED, OFF_TOPIC} for v in verdicts):
        overall = "ungrounded"
    else:
        overall = "partially_grounded"

    counts = Counter(verdicts)
    parts = [f"{counts[k]} {k}" for k in (SUPPORTED, PARTIAL, CONTRADICTED, UNSUPPORTED, OFF_TOPIC) if counts[k]]
    summary = f"Overall: {overall} ({', '.join(parts)}"
    if omitted:
        summary += f"; {len(omitted)} required fact(s) omitted"
    summary += ")."

    return GroundingReport(
        overall_verdict=overall,
        summary=summary,
        claims=claim_results,
        required_facts=req_results,
        omitted_facts=omitted,
    )


# ---------------------------------------------------------------------------
# Formatting & CLI
# ---------------------------------------------------------------------------

def format_report(report: GroundingReport, title: str | None = None) -> str:
    """Render a GroundingReport as readable plain text."""
    lines: list[str] = []
    if title:
        lines.append(f"=== {title} ===")
    lines.append(report.summary)
    lines.append("")

    for idx, c in enumerate(report.claims, start=1):
        lines.append(f"  {idx}. [{c.verdict.upper()}] {c.claim}")
        lines.append(f"     Reason: {c.reason}")
        if c.evidence:
            lines.append(f"     Evidence: \"{c.evidence}\"")

    if report.required_facts:
        lines.append("")
        lines.append("  Required facts:")
        for rf in report.required_facts:
            lines.append(f"    - [{rf.status.upper()}] {rf.fact}")

    return "\n".join(lines)


def _load_cases(path: Path) -> tuple[str, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["reference"], data["cases"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check whether an AI answer is grounded in a reference document."
    )
    parser.add_argument("--ref", type=Path, help="Path to reference document text file.")
    parser.add_argument("--answer", type=Path, help="Path to AI answer text file.")
    parser.add_argument("--ref-text", help="Inline reference document text.")
    parser.add_argument("--answer-text", help="Inline AI answer text.")
    parser.add_argument(
        "--required-fact",
        action="append",
        dest="required_facts",
        help="Required fact expected in the answer (repeatable).",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=None,
        help="Path to a JSON file containing a reference doc and multiple cases.",
    )
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    # Default mode: run bundled examples.json when no explicit input is provided.
    default_cases = Path(__file__).with_name("examples.json")
    if args.cases or (not args.ref and not args.ref_text and not args.answer and not args.answer_text):
        cases_path = args.cases or default_cases
        if not cases_path.exists():
            parser.error(f"Cases file not found: {cases_path}")
        reference, cases = _load_cases(cases_path)
        if args.json:
            payload = []
            for case in cases:
                rep = check_grounding(reference, case["answer"], case.get("required_facts"))
                payload.append({"id": case["id"], "label": case["label"], "report": rep.to_dict()})
            print(json.dumps(payload, indent=2))
        else:
            for case in cases:
                rep = check_grounding(reference, case["answer"], case.get("required_facts"))
                print(format_report(rep, title=f"{case['id']}: {case['label']}"))
                print()
        return 0

    reference = args.ref_text if args.ref_text is not None else (args.ref.read_text(encoding="utf-8") if args.ref else None)
    answer = args.answer_text if args.answer_text is not None else (args.answer.read_text(encoding="utf-8") if args.answer else None)
    if reference is None or answer is None:
        parser.error("Provide both reference (--ref or --ref-text) and answer (--answer or --answer-text), or use --cases.")

    report = check_grounding(reference, answer, args.required_facts)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
