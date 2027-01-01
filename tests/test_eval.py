import pytest

from conftest import FakeEmbedder
from mymind.eval import load_queries, run_eval


def test_eval_runs_and_keyword_questions_stay_solid(vault):
    report = run_eval(vault, load_queries())
    assert len(report.results) == len(load_queries()["queries"])
    tags = report.by_tag()
    assert report.rate(tags["keyword"], "top3") >= 0.95  # regression guards for search without a model
    assert report.rate(tags["name"], "top1") >= 0.9  # Andy is never Annabel
    assert report.rate(tags["nothing"], "top1") == 1.0  # no guesses
    assert report.search == "keywords only"


def test_a_sweep_shows_how_much_of_what_is_wanted_each_margin_finds(vault):
    from mymind.eval import run_sweep, sweep_table

    narrow, wide = run_sweep(vault, load_queries(), [0.3], margins=[0.0, 1.0], embedder=FakeEmbedder())
    assert narrow.found_of_wanted() <= wide.found_of_wanted() <= 1.0
    assert narrow.notes_found()[1] < wide.notes_found()[1]
    assert [line.split()[:2] for line in sweep_table([narrow, wide]).splitlines()[1:]] == [
        ["0.30", "0.00"],
        ["0.30", "1.00"],
    ]


def test_eval_says_how_it_searched(vault):
    assert run_eval(vault, load_queries(), embedder=FakeEmbedder()).search == "keywords + meaning (fake-embed)"
    unreachable = run_eval(vault, load_queries(), embedder=FakeEmbedder(error=True))
    assert unreachable.search.startswith("keywords only: fake-embed not reachable")


def test_a_sweep_shows_what_each_threshold_finds_and_lets_through(vault):
    from mymind.eval import run_sweep, sweep_table

    embedder = FakeEmbedder()
    reports = run_sweep(vault, load_queries(), [0.0, 0.99], embedder=embedder)
    loose, strict = (r.rate(r.by_tag()["nothing"], "top1") for r in reports)
    assert loose <= strict  # a higher threshold never lets more guesses through
    assert [line.split()[0] for line in sweep_table(reports).splitlines()[1:]] == ["0.00", "0.99"]


def test_misses_show_how_close_each_card_was_by_meaning(vault):
    report = run_eval(vault, load_queries(), embedder=FakeEmbedder(), min_similarity=0.0)
    assert any(r.similarities and r.similarities[0] is not None for r in report.results)
    assert "(0." in report.table(verbose=True)  # e.g. "Watched Past Lives (0.41)"


def test_answer_bench_scores_answers_and_refusals(vault):
    from conftest import FakeLlm
    from mymind.eval import run_answers

    refuses = run_answers(vault, load_queries(), FakeLlm(reply={"found": False, "answer": "", "sources": []}))
    assert refuses.rate("nothing") == 1.0  # never answering is right only for questions with no answer
    assert refuses.rate("answerable") == 0.0
    always = run_answers(
        vault, load_queries(), FakeLlm(reply={"found": True, "answer": "It was Arrival.", "sources": [1]})
    )
    assert 0 < always.rate("answerable") < 0.2  # right only where the answer is Arrival
    assert any(r.reply == "It was Arrival." for r in always.results)  # what the model said is what is scored
    assert "answerable" in always.table(verbose=True)


def test_answer_bench_counts_model_answers_that_were_not_answers(vault):
    from conftest import FakeLlm
    from mymind.eval import run_answers

    numbers = run_answers(vault, load_queries(), FakeLlm(reply={"found": True, "answer": "[1].", "sources": [1]}))
    table = numbers.table(verbose=True)
    from mymind.answering import HOW_NOTHING

    caught = sum(r.how != HOW_NOTHING for r in numbers.results)  # every question that found cards asked the model
    assert f"model answers that weren't answers (your own words read instead): {caught}" in table
    assert "'[1].'" in table  # what the model said, to see why
    words = run_answers(
        vault, load_queries(), FakeLlm(reply={"found": True, "answer": "It was Arrival.", "sources": [1]})
    )
    assert "weren't answers (your own words read instead): 0" in words.table()


def test_answer_bench_says_which_questions_the_model_didnt_reply_to(vault):
    from conftest import FakeLlm
    from mymind.answering import HOW_NOTHING
    from mymind.eval import run_answers

    silent = run_answers(vault, load_queries(), FakeLlm(error=True))  # every call times out
    asked = [r.q for r in silent.results if r.how != HOW_NOTHING]
    table = silent.table(verbose=True)
    assert f"model didn't reply (your own words read instead): {len(asked)}" in table
    assert all(q in table for q in asked)  # which ones, to see whether it was the same question each time


def test_answer_bench_scores_an_opinion_you_never_wrote_down_as_wrong(vault):
    from conftest import FakeLlm
    from mymind.eval import run_answers

    invents = run_answers(
        vault, load_queries(), FakeLlm(reply={"found": True, "answer": "I think she's lovely.", "sources": [1]})
    )
    assert invents.rate("unstated") == 0.0
    refuses = run_answers(vault, load_queries(), FakeLlm(reply={"found": False, "answer": "", "sources": []}))
    assert refuses.rate("unstated") == 1.0
    assert "unstated" in refuses.table()


def test_answer_bench_counts_answers_that_say_you(vault):
    from conftest import FakeLlm
    from mymind.eval import run_answers

    def table(answer):
        llm = FakeLlm(reply={"found": True, "answer": answer, "sources": [1]})
        return run_answers(vault, load_queries(), llm).table(verbose=True)

    assert 'model answers that say "you" (should be "I"): 0' in table('I heard "you win" from my wife.')
    slipped = table("You're fond of your wife.")
    assert 'model answers that say "you" (should be "I"): 0' not in slipped
    assert "You're fond of your wife." in slipped.split('say "you" (')[-1]  # which ones


def test_answer_bench_wants_everything_a_list_question_asks_for(vault):
    from conftest import FakeLlm
    from mymind.eval import run_answers

    queries = {
        "now": "2026-12-19",
        "queries": [{"q": "What happened in Lisbon?", "expect": ["a02"], "says_all": [["lost"], ["tram", "phone"]]}],
    }

    def bench(answer):
        return run_answers(vault, queries, FakeLlm(reply={"found": True, "answer": answer, "sources": [1]}))

    assert bench("I got lost, and nearly lost a phone.").rate("several") == 1.0
    partial = bench("I got lost.")
    assert partial.rate("several") == 0.0
    assert "several" in partial.table()
    assert "tram / phone" in partial.table(verbose=True)  # what the answer left out


def test_a_list_with_something_that_doesnt_belong_is_not_right(vault):
    asked = {"says_all": [["paella"], ["soup"]], "says_none": ["Solaris"]}
    assert bench(vault, asked, "Paella and soup.").rate("several") == 1.0
    extra = bench(vault, asked, "Paella, soup and Solaris.")
    assert extra.rate("several") == 0.0
    assert "wrongly said: Solaris" in extra.table(verbose=True)


def bench(vault, query, answer, **kw):
    """The report for one question that the model answers with `answer` (None: it says the notes don't)."""
    from conftest import FakeLlm
    from mymind.eval import run_answers

    reply = {"found": answer is not None, "answer": answer or "", "sources": [1]}
    queries = {"now": "2026-12-19", "queries": [{"q": "Who made paella?", "expect": ["a24"], **query}]}
    return run_answers(vault, queries, FakeLlm(reply=reply), **kw)


@pytest.mark.parametrize(
    ("answer", "right"),
    [
        ("I went climbing with Theo 14 times. The last was December 9th.", True),
        ("Fourteen. The last was December 9th.", True),
        ("In 2026 I went 14 times.", True),  # a year isn't the count
        ("Nine times. The last was December 14th.", False),  # nor is a date
        ("I went 140 times.", False),
        ("I went climbing a lot.", False),
    ],
)
def test_a_count_is_right_only_if_that_number_is_said(vault, answer, right):
    assert bench(vault, {"count": 14}, answer).rate("count") == right


@pytest.mark.parametrize(("count", "answer"), [(1, "Once."), (2, "I went twice."), (0, "Never."), (29, "Twenty-nine.")])
def test_a_count_can_be_said_in_words(vault, count, answer):
    assert bench(vault, {"count": count}, answer).rate("count") == 1.0


def test_answers_are_scored_by_the_kind_of_question(vault):
    report = bench(vault, {"says": ["August 9th"], "kind": "latest"}, "August 9th, four months ago.")
    assert report.rate("latest") == 1.0
    assert "latest" in report.table()


def test_made_up_answers_are_counted_apart_from_other_wrong_ones(vault):
    nothing_there = {"expect": []}
    assert "made up (the notes hold no answer): 1" in bench(vault, nothing_there, "Rafael did.").table()
    assert "made up (the notes hold no answer): 0" in bench(vault, nothing_there, None).table()
    wrong = bench(vault, {"says": ["Rafa"]}, "Sam made it.").table(verbose=True)
    assert "made up (the notes hold no answer): 0" in wrong
    assert "1 not right" in wrong


def test_a_right_answer_given_as_a_guess_is_right_but_counted_as_a_guess(vault):
    # the model finds no answer, but both searches agree on the note
    report = bench(vault, {"says": ["Rafa"]}, None, embedder=FakeEmbedder(), min_similarity=0.2)
    assert report.rate("answerable") == 1.0
    assert "answers given as unsure (closest note read out): 1" in report.table()


def test_comparing_puts_each_run_on_a_line_with_its_scores(vault):
    from mymind.eval import comparison_table

    right = bench(vault, {"says": ["Rafa"]}, "Rafa did.", min_similarity=0.5)
    made_up = bench(vault, {"expect": []}, "Rafa did.", min_similarity=0.6)
    header, first, second = comparison_table([right, made_up]).splitlines()
    assert header.split()[:4] == ["model", "similarity", "right", "made"]
    assert first.split()[:4] == ["fake", "0.50", "1/1", "0"]
    assert second.split()[:4] == ["fake", "0.60", "0/1", "1"]


def test_a_wrong_count_shows_which_notes_were_counted_by_mistake_and_which_were_not_counted(tmp_path):
    from conftest import FakeLlm
    from mymind.eval import run_answers

    for name, day in (("Swim one", "05-01"), ("Swim two", "05-09"), ("Pool closed", "06-01")):
        text = f"---\nid: {name[-3:]}\ntitle: {name}\ntype: event\noccurred: 2026-{day}\n---\nSwimming: {name}.\n"
        (tmp_path / f"{name}.md").write_text(text, encoding="utf-8")
    llm = FakeLlm(
        asked={"asks": "how_many", "event": "I went swimming", "when": None}, tells=lambda note: "Swim one" not in note
    )
    item = {"q": "How many times did I go swimming?", "expect": ["one", "two"], "count": 3}
    shown = run_answers(tmp_path, {"now": "2026-12-19", "queries": [item]}, llm).table(verbose=True)
    assert "counted by mistake: Pool closed (2026-06-01)" in shown
    assert "not counted: Swim one (2026-05-01)" in shown
    assert "I went swimming" in shown
