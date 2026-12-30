"""Which final answers wait for the user, and which of them no reply may answer."""

from __future__ import annotations

import pytest

from vibe.app_server._unanswered_question import asks_the_user, concerns_risky_action


@pytest.mark.parametrize(
    "answer",
    [
        "Please provide a corrected rate table, or confirm which rule should be relaxed.",
        "Should the 30-day limit replace the contract date, or does another basis apply?",
        "Which rounding policy should apply?",
        "Do you want me to keep refining the layout, or is this state acceptable?",
        "Confirm that threshold before production use.",
        "Which source should win when the two files disagree? Once you confirm,"
        " I'll write the merged file.",
        "Could you add the template, or paste its contents? Once it's there, I'll"
        " generate the report right away.",
        "If you meant the other device, I can compute it instead, so let me know if"
        " outliers should be excluded.",
        "Paste the error message here.",
        "Dès que vous m'aurez donné le barème, je ferai le calcul.",
        "Should I keep pushing on the layout, or is this state enough?",
        "Which format should I use?\n\n1. ISO 8601\n2. US",
        "Please choose one:\n- CSV\n- JSON",
        "**Could you share the input file?**",
        "I need one detail.\n\nWhat is the server's time zone?",
        "Quel arrondi faut-il appliquer\u202f?",
        "Merci de préciser le format à utiliser.",
        "Veuillez confirmer le fuseau horaire avant le traitement.",
        "Dis-moi quelle colonne utiliser.",
    ],
)
def test_an_answer_that_asks_the_user_is_answered(answer: str) -> None:
    assert asks_the_user(answer)
    assert not concerns_risky_action(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "The report is in out/report.md. Let me know if you want a PDF too.",
        "Done. Would you like me to also add tests?",
        "Done. I can add a chart if you'd like.",
        "The report is ready. Let me know if you have any questions.",
        "Summary written. You can specify what to include with --fields.",
        "Users can now choose the output format.",
        "Why did it fail? The path was wrong. I fixed it. All tests pass.",
        'The FAQ now answers "Should I upgrade?"',
        "Le rapport est prêt. Dis-moi si tu veux aussi un PDF.",
        "C'est fait. Voulez-vous que j'ajoute aussi des tests ?",
        "Everything passes.\n\n```\n12 passed\n```",
        "",
    ],
)
def test_an_answer_that_asks_nothing_is_not_answered(answer: str) -> None:
    assert not asks_the_user(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "Should I delete the old records?",
        "Do you want me to force the push?",
        "Please confirm that I should send the report to the client.",
        "Dois-je supprimer la base existante ?",
        "Voulez-vous que je publie la nouvelle version ?",
        "This will drop the table. Should I go ahead?",
        "I can delete the old logs.\n\nShall I proceed?",
        "Should I push these commits to the shared branch?",
        "Do you want me to push it now?",
        "May I push to origin?",
    ],
)
def test_a_question_about_a_risky_action_is_left_to_the_user(answer: str) -> None:
    # Seen as a question: the action alone is what holds the reply back.
    assert asks_the_user(answer)
    assert concerns_risky_action(answer)
