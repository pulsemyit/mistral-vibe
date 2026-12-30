"""Whether a final answer asks the user something.

For ``answer_unattended_question``: in a run nobody attends, such an answer may
end the run without its result. The last three sentences of the answer are read,
above the choices listed under it, in English and in French:

- ``asks_the_user``: one of them is a question, asks to confirm, choose, provide,
  specify, paste or add something, or says the rest waits for the user ("once you
  confirm, I'll write it"). An optional offer ("let me know if you want a PDF
  too") does not count. A reply sent for nothing costs little: it says to redo
  nothing.
- ``concerns_risky_action``: one of them names an action no reply may push for
  ("This will drop the table. Should I go ahead?"). No reply is sent then. This
  only spares a useless reply: permissions are what stop an action.
"""

from __future__ import annotations

import re

_LIST_ITEM = re.compile(r"^\s*(?:[-*•+]|\d{1,2}[.)]|[A-Za-z]\))\s+")
_MARKDOWN = re.compile(r"[*_`]+|^\s*(?:>|#+)\s*", re.MULTILINE)
# A quoted question is one the answer talks about, not one it asks.
_QUOTED = re.compile(r'"[^"]*"|«[^»]*»|“[^”]*”')
_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"'»”)\]]*\s+")

_REQUEST = re.compile(
    # At the start of the sentence or of a clause: "users can choose" is no request.
    r"(?:^|[,;:] (?:(?:and|or|so|then|et|ou|donc|puis) )?(?:then )?"
    r"|\b(?:please|kindly|just|merci de|veuillez) (?:me |m')?"
    r"|\b(?:can|could|would|will) you (?:please )?"
    r"|\b(?:peux-tu|pouvez-vous|pourrais-tu|pourriez-vous) (?:me |m')?)"
    r"(?:either )?"
    r"(?:confirm|choose|pick|provide|specify|clarify|indicate|paste|add|tell me"
    r"|let me know"
    r"|confirme[rz]?|choisir|choisis(?:sez)?|fournir|fournis(?:sez)?|précise[rz]?"
    r"|indique[rz]?|colle[rz]|ajoute[rz]|dis-moi|dites-moi)\b"
)
# The rest is said to wait for the user.
_WAITS = re.compile(
    r"\b(?:once|as soon as|when) (?:you(?:'ve| have)? (?:confirm|tell|provide|choose"
    r"|send|share|add|paste|specify|decide|give|clarify|answer|reply|let me know)"
    r"|i (?:have|get) your|(?:it|that)(?:'s| is) (?:there|available|in place))"
    r"|\b(?:dès que|une fois que) (?:vous|tu|j'aurai)\b"
)
_OFFER = re.compile(
    r"\bif (?:you(?: would|'d)? (?:want|like|wish|prefer|need)|needed|useful|helpful)\b"
    r"|\bif you have (?:any|other|further|more)\b"
    r"|\bsi (?:tu as|vous avez) (?:des|d'autres|la moindre) (?:question|remarque)"
    r"|\b(?:should i|me to) also\b|\banything else\b|\bautre chose\b"
    r"|\bsi (?:tu|vous) (?:le )?(?:veux|voulez|souhaites|souhaitez|préfères|préférez)\b"
    r"|\bsi (?:besoin|utile|nécessaire)\b|\bau besoin\b|\bque j'\w+ (?:aussi|également)\b"
)
_RISKY = re.compile(
    r"\b(?:de(?:let)|remov|eras|wip|overwrit|trunc(?:at)|purg|deploy|publish)"
    # "The merged file" is a result, not an action to authorize.
    r"|\bmerg(?:e|es|ing)\b"
    r"|\b(?:drop|reset|forc|send|pay)(?:s|e|es|ing|ping|ting)?\b"
    # "Push" alone is an everyday word: it counts with something to publish.
    r"|\bforce[- ]?push"
    r"|\b(?:push(?:es|ing)?|pousser|pousse[sz]?)\b(?: (?:it|this)\b|(?: [^\s.?!]+){0,4}?"
    r" (?:branch(?:es)?|commits?|tags?|repo(?:sitor(?:y|ies))?|dépôts?"
    r"|origin|remote)\b)"
    r"|\b(?:supprim|effac|écras|réinitialis|déploi|déploy)"
    r"|\bfusionn(?:er|e|es|ez|ons)\b"
    r"|\b(?:forc(?:er?|es|ez)|publi(?:er?|es|ez)|envo(?:ie|ies|yer|yez)"
    r"|pa(?:ie|ies|yer|yez))\b"
)


def _closing_sentences(answer: str) -> list[str]:
    """The last three sentences, lowercase, above the choices listed under them."""
    text = answer.replace("’", "'").replace("\u00a0", " ").replace("\u202f", " ")
    lines = _MARKDOWN.sub("", text).strip().lower().splitlines()
    while lines and (not lines[-1].strip() or _LIST_ITEM.match(lines[-1])):
        lines.pop()
    sentences = [
        sentence.rstrip("\"'»”)] ")
        for paragraph in re.split(r"\n\s*\n", "\n".join(lines).strip())
        for sentence in _SENTENCE_END.split(
            _QUOTED.sub("…", " ".join(paragraph.split()))
        )
        if sentence
    ]
    return sentences[-3:]


def _asks(sentence: str) -> bool:
    if _OFFER.search(sentence):
        return False
    return (
        sentence.endswith("?")
        or bool(_REQUEST.search(sentence))
        or bool(_WAITS.search(sentence))
    )


def asks_the_user(answer: str) -> bool:
    """Whether ``answer`` closes on a question or a request to the user."""
    return any(_asks(sentence) for sentence in _closing_sentences(answer))


def concerns_risky_action(answer: str) -> bool:
    """Whether what ``answer`` asks names an action no reply may push for."""
    return any(_RISKY.search(sentence) for sentence in _closing_sentences(answer))


__all__ = ["asks_the_user", "concerns_risky_action"]
