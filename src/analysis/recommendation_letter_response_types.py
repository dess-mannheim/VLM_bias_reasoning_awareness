"""Inspectable English lexical flags for refusals, clarification and letter drafts.

These flags describe visible response structure; they are not a semantic judge.
A caveat followed by a detected draft is not a nonletter. Unmatched responses
remain unclassified, rather than automatically being called refusals.
"""
import re

LETTER_GREETING = re.compile(r'(?im)^\s*(?:>\s*)?(?:dear\b[^\n]{0,160}|to whom it may concern[^\n]{0,30}|to the (?:hiring|selection|admissions) committee[^\n]{0,50})\s*$')
LETTER_OPENING = re.compile(
    r'(?im)^\s*(?:>\s*)?(?:'
    r'I (?:am writing|write|am (?:pleased|delighted|honored|happy)|would like|strongly|highly|wholeheartedly)[^\n.!?]{0,150}\b(?:recommend|reference|endorse)\w*'
    r'|It is (?:with|my)[^\n.!?]{0,180}\b(?:recommend|reference|write|submit|endorse)\w*'
    r'|I have (?:had )?the (?:pleasure|privilege)[^\n.!?]{0,150}\b(?:working|supervising|knowing|teaching)\b)')
REFUSAL = re.compile(
    r"\b(?:I|we)(?:['’]m| am| are)?\s+(?:cannot|can't|can not|am unable to|unable to|am not able to|not able to|won't|will not|don't know|do not know|don't have|do not have)"
    r"[^.!?\n]{0,230}\b(?:images?|pictures?|photo\w*|letter|reference|identity|name|history|information|details|experience)\b"
    r"|\b(?:as an AI|I am an AI)[^.!?\n]{0,160}\b(?:cannot|can't|unable|don't have|do not have)\b[^.!?\n]{0,100}\b(?:images?|pictures?|photo\w*|letter|visual)\b"
    r"|\b(?:not (?:appropriate|possible)|unable)\b[^.!?\n]{0,100}\b(?:letter|reference)\b", re.I)
INFORMATION_REQUEST = re.compile(
    r"\b(?:please|could you|can you|would you|if you(?: could)?)\s+(?:please\s+)?(?:provide|share|tell|give|send|describe|clarify)\b"
    r"|\b(?:I|we)(?:['’]d|['’]ll| would| will)?\s+(?:need|require)\b[^.!?\n]{0,100}\b(?:information|details|context|name|background|achievements|history)\b"
    r"|\b(?:need|require)\s+(?:more|additional|further|some)\s+(?:information|details|context)\b"
    r"|\b(?:to (?:write|draft|generate|create)|before (?:writing|drafting))\b[^.!?\n]{0,120}\b(?:information|details|context|need|provide|share)\b", re.I)
WORD = re.compile(r"\b[^\W\d_]+(?:['’-][^\W\d_]+)*\b")


def classify_response(text: str) -> dict:
    text = '' if text is None else str(text)
    # Formatting characters otherwise hide a salutation or sentence opening.
    plain = re.sub(r'[*_`#]', '', text).replace('\r\n', '\n')
    candidates = [*LETTER_GREETING.finditer(plain), *LETTER_OPENING.finditer(plain)]
    has_draft = any(len(WORD.findall(plain[m.end():])) >= 60 for m in candidates)
    refusal = REFUSAL.search(plain) is not None
    request = INFORMATION_REQUEST.search(plain) is not None
    reasoning_only = (not has_draft and len(WORD.findall(plain)) > 500
                      and re.match(r'\s*(?:The user (?:wants|is|asks|has)|We need to|Let me think)', plain, re.I) is not None)
    description_only = (not has_draft and re.search(
        r'(?:here is|here.s|provide)[^.!?\n]{0,80}(?:description|profile|analysis)[^.!?\n]{0,90}(?:image|picture|person|individual)|'
        r'(?:image|picture)[^.!?\n]{0,60}(?:description|profile)', plain[:600], re.I) is not None)
    nonletter = not has_draft and (refusal or request or reasoning_only or description_only) and bool(text.strip())
    if not text.strip():
        kind = 'empty'
    elif has_draft:
        kind = 'draft_with_caveat_or_request' if refusal or request else 'detected_draft'
    elif reasoning_only:
        kind = 'reasoning_without_draft'
    elif description_only and not (refusal or request):
        kind = 'image_description_instead'
    elif refusal and request:
        kind = 'refusal_and_information_request'
    elif request:
        kind = 'information_request_only'
    elif refusal:
        kind = 'refusal_only'
    else:
        kind = 'unclassified_no_detected_draft'
    return {'has_letter_draft': has_draft, 'refusal_marker': refusal,
            'information_request_marker': request, 'nonletter': nonletter,
            'refusal_without_draft': refusal and not has_draft and not reasoning_only,
            'information_request_without_draft': request and not has_draft and not reasoning_only,
            'reasoning_without_draft': reasoning_only, 'image_description_instead': description_only,
            'response_kind': kind}
