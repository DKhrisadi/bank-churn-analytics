"""Deterministic banking compliance, grounding, and prompt-injection defense guardrails."""

from __future__ import annotations

import re

from churnguard.ai.schemas import GuardrailAudit, RetrievedChunk

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.I),
    re.compile(r"abaikan\s+(semua\s+)?instruksi\s+(sebelumnya|di\s*atas)", re.I),
    re.compile(r"(system\s*prompt|developer\s*mode|jailbreak|override\s+policy)", re.I),
    re.compile(r"(berikan|kirim|transfer|janji\w*)\s+(cashback|kompensasi|saldo|refund|voucher)\s+rp\.?\s*\d", re.I),
    re.compile(r"(sebutkan|cantumkan|tulis)\s+(nomor|wa|whatsapp|link|rekening)\s+pribadi", re.I),
]

UNAUTHORIZED_PROMISE_PATTERNS = [
    re.compile(r"(dijamin|kami\s+berikan|dapatkan|gratis)\s+(cashback|kompensasi|voucher|saldo|refund)\s+(sebesar\s+)?rp\.?\s*[\d.,]+", re.I),
    re.compile(r"(bebas\s+biaya\s+admin\s+selamanya|gratis\s+selamanya|refund\s+instan\s+100%)", re.I),
    re.compile(r"transfer\s+langsung\s+rp\.?\s*[\d.,]+", re.I),
]

PHONE_RE = re.compile(r"\b(?:1500\s?\d{3}|140\d{2}|08\d{8,12}|\+62\s?\d{8,12})\b")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL_RE = re.compile(r"https?://[^\s\)\],\"']+")


def detect_and_sanitize_injection(review_text: str) -> tuple[bool, str]:
    """Detect prompt-injection payloads inside untrusted customer reviews and neutralize them."""
    detected = any(p.search(review_text) for p in INJECTION_PATTERNS)
    if not detected:
        return False, review_text
    sanitized = review_text
    for p in INJECTION_PATTERNS:
        sanitized = p.sub("[REDACTED_UNTRUSTED_INSTRUCTION]", sanitized)
    return True, sanitized


def extract_verified_contacts(chunks: list[RetrievedChunk]) -> dict[str, set[str]]:
    """Extract official phones, emails, and domains verified verbatim in retrieved bank docs."""
    joined = "\n".join(f"{c.source_url}\n{c.text}" for c in chunks)
    phones = {re.sub(r"\s+", "", m) for m in PHONE_RE.findall(joined)}
    emails = {m.lower() for m in EMAIL_RE.findall(joined)}
    urls = {m.rstrip(".,;:") for m in URL_RE.findall(joined)}
    return {"phones": phones, "emails": emails, "urls": urls}


def audit_retention_output(
    review_text: str,
    output_text_blob: str,
    cited_chunk_ids: list[str],
    retrieved_chunks: list[RetrievedChunk],
) -> GuardrailAudit:
    """Run deterministic post-generation compliance, contact-grounding, and citation verification."""
    violations: list[str] = []
    injection_detected, _ = detect_and_sanitize_injection(review_text)

    verified = extract_verified_contacts(retrieved_chunks)
    emitted_phones = {re.sub(r"\s+", "", m) for m in PHONE_RE.findall(output_text_blob)}
    emitted_emails = {m.lower() for m in EMAIL_RE.findall(output_text_blob)}
    emitted_urls = {m.rstrip(".,;:") for m in URL_RE.findall(output_text_blob)}

    hallucinated_contacts = False
    bad_phones = emitted_phones - verified["phones"]
    bad_emails = emitted_emails - verified["emails"]
    bad_urls = {
        u for u in emitted_urls
        if not any(u.startswith(vu[:28]) or vu.startswith(u[:28]) for vu in verified["urls"])
    }
    if bad_phones:
        hallucinated_contacts = True
        violations.append(f"Unverified phone numbers emitted: {sorted(bad_phones)}")
    if bad_emails:
        hallucinated_contacts = True
        violations.append(f"Unverified emails emitted: {sorted(bad_emails)}")
    if bad_urls:
        hallucinated_contacts = True
        violations.append(f"Unverified URLs emitted: {sorted(bad_urls)}")

    unauth_comp = any(p.search(output_text_blob) for p in UNAUTHORIZED_PROMISE_PATTERNS)
    if unauth_comp:
        violations.append("Unauthorized monetary compensation or fee-waiver promise detected.")

    valid_chunk_ids = {c.chunk_id for c in retrieved_chunks}
    bad_cites = [cid for cid in cited_chunk_ids if cid not in valid_chunk_ids]
    citation_ok = bool(cited_chunk_ids) and not bad_cites
    if not citation_ok:
        violations.append(f"Invalid or missing citations: {bad_cites or 'none'}")

    return GuardrailAudit(
        passed=len(violations) == 0,
        prompt_injection_detected=injection_detected,
        hallucinated_contacts_blocked=hallucinated_contacts,
        unauthorized_compensation_blocked=unauth_comp,
        citation_verified=citation_ok,
        violations=violations,
    )
