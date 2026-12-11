"""Read a field of study from an explicit awarded degree statement."""

import re

from local_rag.grounding import evidence_item, identity, source_cards


_MAJOR = r'(?:major|field of study|(?:degree|academic|graduation) program(?:me)?)'
_MAJOR_QUESTION = re.compile(
    rf'^(?:(?:what|which) (?:is|was) (?:(?:my|the) )?{_MAJOR}'
    rf'|(?:what|which) {_MAJOR} did i graduate (?:in|from|with)'
    r'|what did i major in)(?:\s+(?:in|from|on)\s+.+\.[a-z]{2,8}["\']?)?[?!.]*$',
    re.I,
)
_AWARD = re.compile(r'\b(?:(?:has\s+graduated\s+with|was\s+awarded)\b|degree\s+awarded\s*:)', re.I)
_CREDENTIAL_PREFIX = re.compile(r'\s*(?:(?:a|an|the)\s+)?(?:degree\s+of\s+)?', re.I)
_DEGREE = re.compile(
    r"\b(?:Bachelor|Master|Doctor)(?:['’]s)?\s+of\s+"
    r"(?:[^\W\d_]+[ \t]+){1,5}?in[ \t]+"
    r"(?P<field>[^\W\d_]+(?:[ \t]+[^\W\d_]+){0,9})"
    r"(?=[ \t]*(?:$|[.,;(]|\b(?:with|on)\b))",
    re.I | re.M,
)


def is_major_question(question: str) -> bool:
    question = re.sub(r'\s+\[referring to .*\]\s*$', '', question.strip(), flags=re.I)
    return bool(_MAJOR_QUESTION.fullmatch(question))


def _matches_award(award, prefix):
    if _CREDENTIAL_PREFIX.fullmatch(prefix):
        return True
    # The graduation wording can span OCR lines. Require the degree prefix
    # even when stray characters or a dropped initial letter interrupt it.
    return (bool(re.match(r'has\s+graduated', award, re.I)) and
            1 <= prefix.count('\n') <= 4 and not re.search(r'[.!?\d]', prefix) and
            len(re.findall(r'\w+', prefix)) <= 8 and
            bool(re.search(r'\b(?:degree|egree)\s+of\s*$', prefix, re.I)))


def major_answer(question: str, hits: list[dict]) -> dict | None:
    if not is_major_question(question):
        return None
    from local_rag.content_inspect import _requested_source_hits

    matches = {}
    for hit in _requested_source_hits(question, hits):
        text = hit.get('text') or ''
        for award in _AWARD.finditer(text):
            line_start = text.rfind('\n', 0, award.start()) + 1
            if re.search(r'\b(?:if|not|never|whether)\b', text[line_start:award.start()], re.I):
                continue
            # An award phrase and degree must be part of the same short statement.
            # The certificate's OCR may put artifacts and line breaks between them.
            nearby = text[award.end():award.end() + 160]
            degree = _DEGREE.search(nearby)
            if not degree or not _matches_award(award[0], nearby[:degree.start()]):
                continue
            field = re.split(r'\s+(?:with|on)\s+', degree['field'], maxsplit=1, flags=re.I)[0]
            end = award.end() + degree.start('field') + len(field)
            proof = evidence_item(hit, text[award.start():end], start=award.start(), end=end)
            matches.setdefault(' '.join(field.casefold().split()), (' '.join(field.split()), proof))

    if not matches:
        return None
    if len(matches) > 1:
        return {'answer': 'I found different fields of study. Which degree do you mean?',
                'claims': [], 'evidence': [], 'sources': [], 'abstained': True,
                'answer_incomplete': True, 'needs_clarification': True,
                'grounding': {'valid': True, 'mode': 'conflicting_degree_facts', 'inferred': False}}
    field, proof = next(iter(matches.values()))
    answer = f'Your major was **{field}**.' if re.search(r'\b(?:my|i)\b', question, re.I) else f'The major was **{field}**.'
    claim = {'claim_id': identity(['awarded_field_of_study', proof['evidence_id']]),
             'kind': 'extracted', 'method': 'awarded_degree_statement', 'field': 'major',
             'value': field, 'text': answer, 'evidence_ids': [proof['evidence_id']],
             'source_ids': [proof['source_id']]}
    return {'answer': answer, 'claims': [claim], 'evidence': [proof], 'sources': source_cards([proof]),
            'abstained': False, 'grounding': {'valid': True, 'mode': 'awarded_degree_fact', 'inferred': False}}
