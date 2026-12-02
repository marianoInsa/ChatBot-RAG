from evals.models import load_golden_set


def test_golden_set_tiene_30_casos_y_distribucion_correcta():
    golden = load_golden_set()

    assert len(golden.cases) == 30
    assert sum(case.answerable for case in golden.cases) == 25
    assert sum(not case.answerable for case in golden.cases) == 5


def test_golden_set_ids_y_preguntas_unicas():
    golden = load_golden_set()

    ids = [case.id for case in golden.cases]
    questions = [case.question for case in golden.cases]

    assert len(ids) == len(set(ids))
    assert len(questions) == len(set(questions))


def test_casos_respondibles_tienen_fuente_esperada():
    golden = load_golden_set()

    for case in golden.cases:
        if case.answerable:
            assert case.expected_sources, case.id


def test_casos_fuera_de_alcance_no_tienen_fuentes():
    golden = load_golden_set()

    for case in golden.cases:
        if not case.answerable:
            assert case.category == "fuera_de_alcance"
            assert case.expected_sources == []
