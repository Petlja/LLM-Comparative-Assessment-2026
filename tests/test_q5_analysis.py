import copy
import hashlib
import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

Q5_P1_RECORDS = [
    {
        "q5": "A je jasan, B nije.", "q5_r": "Qwen3-14B-ft je jasan, Qwen3-14B nije.",
        "ranking": {"q1": {"best": "Qwen3-14B-ft", "worst": "Qwen3-14B"}},
        "A": "Qwen3-14B-ft", "B": "Qwen3-14B", "C": "gpt-5.2", "label": "p01",
    },
    {
        "q5": "-", "q5_r": "-", "ranking": None,
        "A": "gpt-5.2", "B": "Qwen3-32B", "C": "Llama-3.3-70B", "label": "p02",
    },
]


def _fake_openai(monkeypatch, respond) -> list[dict]:
    requests = []

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **request):
            requests.append(request)
            content = json.dumps({"claims": respond(request["messages"][1]["content"])})
            message = SimpleNamespace(content=content, refusal=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)
    return requests


def _notebook_cell(marker: str) -> str:
    notebook_path = Path(__file__).parents[1] / "suvrey-analisys" / "q5-analysis.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    return next(
        "".join(cell["source"]) for cell in notebook["cells"]
        if cell["cell_type"] == "code" and marker in "".join(cell["source"])
    )


def _run_classification(q5_notebook: dict, tmp_path: Path) -> dict:
    source = _notebook_cell("OpenAI(")
    p1_path = tmp_path / "responces-q5-p1.json"
    p1_path.write_text(json.dumps(Q5_P1_RECORDS, ensure_ascii=False), encoding="utf-8")
    exec(
        compile(source, "q5-analysis.ipynb:classification", "exec"),
        {**q5_notebook, "project_root": tmp_path, "output_path": p1_path},
    )
    return json.loads((tmp_path / "responces-q5-p2.json").read_text(encoding="utf-8"))


def _run_matrix(
    q5_notebook: dict, tmp_path: Path,
    responses: list[dict] | None = None, compared_models: list[str] | None = None,
) -> dict:
    (tmp_path / "responces-q5-p2.json").write_text(json.dumps({
        "characteristics": q5_notebook["CHARACTERISTICS"],
        "responces": responses or [
            {"characteristics": {
                "clarity": {"gpt-5.2": 1, "Qwen3-14B": -1}, "examples": {"gpt-5.2": 0},
            }},
            {"characteristics": {"clarity": {"gpt-5.2": 1}}},
            {"characteristics": {"clarity": {"gpt-5.2": -1}}},
            {"characteristics": {}},
        ],
    }), encoding="utf-8")
    namespace = {**q5_notebook, "input_path": tmp_path / "responces-q5.json"}
    # Replace the notebook's current settings so the tests do not depend on them.
    source = re.sub(
        r"(?m)^compared_models = .*$", f"compared_models = {compared_models!r}",
        _notebook_cell("characteristic_matrix ="),
    )
    source = re.sub(r"(?m)^table_language = .*$", 'table_language = "en"', source)
    assert f"compared_models = {compared_models!r}" in source and 'table_language = "en"' in source
    exec(compile(source, "q5-analysis.ipynb:matrix", "exec"), namespace)
    return namespace


@pytest.fixture
def q5_notebook() -> dict:
    path = Path(__file__).parents[1] / "suvrey-analisys" / "q5-analysis.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if source.startswith((
            "project_root =", "with input_path.open", "import pandas", "import textwrap",
            "import matplotlib", "from IPython",
        )) or "OpenAI(" in source:
            continue
        exec(compile(source, "q5-analysis.ipynb", "exec"), namespace)
    return namespace


def test_transform_preserves_source_and_normalizes_all_model_names(q5_notebook) -> None:
    names = q5_notebook["MODEL_NAMES"]
    for full_name, short_name in names.items():
        record = {
            "q5": f"LLM A; B; C; {full_name}.",
            "A": full_name, "B": "Qwen/Qwen3-14B-ft", "C": "gpt-5.2",
            "ranking": {"q5": {"best": full_name, "worst": "Qwen/Qwen3-14B-ft"}},
            "label": "test-participant",
        }
        before = copy.deepcopy(record)
        actual = q5_notebook["transform_record"](record)
        assert list(actual)[:2] == ["q5", "q5_r"]
        assert actual == {
            **record,
            "A": short_name, "B": "Qwen3-14B-ft",
            "ranking": {"q5": {"best": short_name, "worst": "Qwen3-14B-ft"}},
            "q5_r": f"{short_name}; Qwen3-14B-ft; gpt-5.2; {short_name}.",
        }
        assert record == before
        assert q5_notebook["transform_record"](actual) == actual


@pytest.mark.parametrize(("text", "expected"), [
    ("LLMA, LLMB, LLMC.", "Qwen3-14B, Qwen3-14B-ft, gpt-5.2."),
    ("ЛЛМ А, Б и Ц.", "Qwen3-14B, Qwen3-14B-ft и gpt-5.2."),
    ("LLМ A, LLM c, LLM-u B.", "Qwen3-14B, gpt-5.2, Qwen3-14B-ft."),
    ("LLB C, LMM B, LLN A.", "gpt-5.2, Qwen3-14B-ft, Qwen3-14B."),
    ("C# i C++, 5°C; a + b; С обзиром; П.С.; LLM-a.",
     "C# i C++, 5°C; a + b; С обзиром; П.С.; LLM-a."),
])
def test_model_references_and_nonreferences(q5_notebook, text: str, expected: str) -> None:
    models = {"A": "Qwen3-14B", "B": "Qwen3-14B-ft", "C": "gpt-5.2"}
    assert q5_notebook["resolve_q5"](text, models) == expected


def test_reviewed_spans_are_bound_to_text_and_use_current_models(q5_notebook) -> None:
    text = "A i pitanja. Први одговор. LLB."
    ordinal_start = text.index("Први")
    typo_start = text.index("LLB")
    q5_notebook["TEXT_REVIEWS"][hashlib.sha256(text.encode()).hexdigest()] = {
        "keep": [[0, 1]],
        "add": [[ordinal_start, ordinal_start + 4, "A"]],
        "replace": [[typo_start, typo_start + 3, "B"]],
    }
    models = {"A": "gpt-5.2", "B": "Qwen3-32B", "C": "Llama-3.3-70B"}
    assert q5_notebook["resolve_q5"](text, models) == (
        "A i pitanja. Први (gpt-5.2) одговор. Qwen3-32B."
    )
    models["A"], models["B"] = models["B"], models["A"]
    assert q5_notebook["resolve_q5"](text, models) == (
        "A i pitanja. Први (Qwen3-32B) одговор. gpt-5.2."
    )
    with pytest.raises(ValueError, match="comments changed"):
        q5_notebook["validate_reviewed_corpus"]([{"q5": text + " Changed."}])


@pytest.mark.parametrize("ranking", [None, {}, {"q1": {"best": None, "worst": ""}}])
def test_missing_rankings_are_preserved(q5_notebook, ranking) -> None:
    record = {
        "q5": "No preference.", "A": "Qwen/Qwen3-14B",
        "B": "Qwen/Qwen3-32B", "C": "gpt-5.2", "ranking": ranking,
    }
    actual = q5_notebook["transform_record"](record)
    assert actual["ranking"] == ranking
    assert actual["q5_r"] == record["q5"]


@pytest.mark.parametrize(("ranking_model", "message"), [
    ("unknown-model", "Unknown model"),
    ("Qwen/Qwen3-32B", "not among"),
])
def test_invalid_ranking_models_fail_explicitly(q5_notebook, ranking_model, message) -> None:
    record = {
        "q5": "LLM A", "A": "Qwen/Qwen3-14B",
        "B": "Qwen/Qwen3-14B-ft", "C": "gpt-5.2",
        "ranking": {"q1": {"best": ranking_model}},
    }
    with pytest.raises(ValueError, match=message):
        q5_notebook["transform_record"](record)


def test_classification_sends_blinded_comments_and_codes_claims(
    q5_notebook, tmp_path: Path, monkeypatch,
) -> None:
    claims = [
        {"model": "A", "characteristic": "clarity", "polarity": "positive"},
        {"model": "B", "characteristic": "clarity", "polarity": "negative"},
        {"model": "B", "characteristic": "examples", "polarity": "positive"},
        {"model": "B", "characteristic": "examples", "polarity": "negative"},
    ]
    requests = _fake_openai(monkeypatch, lambda comment: claims if "[A]" in comment else [])
    p2 = _run_classification(q5_notebook, tmp_path)

    assert list(p2) == ["characteristics", "responces"]
    assert p2["characteristics"] == q5_notebook["CHARACTERISTICS"]
    assert p2["responces"] == [
        {**Q5_P1_RECORDS[0], "characteristics": {
            "clarity": {"Qwen3-14B-ft": 1, "Qwen3-14B": -1},
            "examples": {"Qwen3-14B": 0},
        }},
        {**Q5_P1_RECORDS[1], "characteristics": {}},
    ]
    assert sorted(request["messages"][1]["content"] for request in requests) == [
        "-", "[A] je jasan, [B] nije.",
    ]
    sent = json.dumps(requests, ensure_ascii=False)
    assert not any(value in sent for value in ("p01", "p02", "Qwen3", "gpt-5.2", "Llama"))
    cache_path = tmp_path / "eval" / "output" / "q5-characteristics-cache.json"
    assert "jasan" not in cache_path.read_text(encoding="utf-8")

    requests.clear()
    assert _run_classification(q5_notebook, tmp_path) == p2
    assert requests == []


def test_failed_classification_keeps_completed_results_for_rerun(
    q5_notebook, tmp_path: Path, monkeypatch,
) -> None:
    other_completed = threading.Event()

    def respond(comment: str) -> list[dict]:
        if comment != "-":
            other_completed.set()
            return []
        other_completed.wait(timeout=5)
        return [{"model": "D", "characteristic": "clarity", "polarity": "positive"}]

    _fake_openai(monkeypatch, respond)
    with pytest.raises(ValueError, match="Unexpected classification claim"):
        _run_classification(q5_notebook, tmp_path)
    assert not (tmp_path / "responces-q5-p2.json").exists()

    requests = _fake_openai(monkeypatch, lambda comment: [])
    _run_classification(q5_notebook, tmp_path)
    assert [request["messages"][1]["content"] for request in requests] == ["-"]


def test_characteristic_matrix_counts_pro_cons_and_net_share_per_model(
    q5_notebook, tmp_path: Path,
) -> None:
    matrix = _run_matrix(q5_notebook, tmp_path)["characteristic_matrix"]

    assert matrix.shape == (14, 15)
    assert list(matrix.columns[:4]) == [
        ("Qwen3-14B", "pro"), ("Qwen3-14B", "cons"), ("Qwen3-14B", "diff (pp)"),
        ("Qwen3-14B-ft", "pro"),
    ]
    assert list(matrix.columns.get_level_values("model").unique()) == [
        "Qwen3-14B", "Qwen3-14B-ft", "Qwen3-32B", "Llama-3.3-70B", "gpt-5.2",
    ]
    assert matrix.loc["Clarity of explanation", "gpt-5.2"].tolist() == [2, 1, 33]
    assert matrix.loc["Clarity of explanation", "Qwen3-14B"].tolist() == [0, 1, -100]
    assert matrix.loc["Quality of examples", "gpt-5.2"].tolist() == [1, 1, 0]
    assert matrix["Qwen3-32B", "diff (pp)"].isna().all()
    assert matrix.drop(columns="diff (pp)", level="assessment").to_numpy().sum() == 6


def test_matrix_can_be_restricted_to_triplets_with_all_compared_models(
    q5_notebook, tmp_path: Path,
) -> None:
    responses = [
        {
            "A": "Qwen3-14B", "B": "Qwen3-14B-ft", "C": "gpt-5.2",
            "characteristics": {
                "clarity": {"Qwen3-14B": -1, "Qwen3-14B-ft": 1, "gpt-5.2": 1},
            },
        },
        {
            "A": "Qwen3-14B", "B": "Qwen3-32B", "C": "gpt-5.2",
            "characteristics": {"clarity": {"Qwen3-14B": 1}},
        },
    ]
    compared = ["Qwen3-14B-ft", "Qwen3-14B"]
    matrix = _run_matrix(q5_notebook, tmp_path, responses, compared)["characteristic_matrix"]

    assert list(matrix.columns.get_level_values("model").unique()) == ["Qwen3-14B", "Qwen3-14B-ft"]
    assert matrix.loc["Clarity of explanation"].tolist() == [0, 1, -100, 1, 0, 100]
    with pytest.raises(ValueError, match="Unknown model"):
        _run_matrix(q5_notebook, tmp_path, responses, ["Qwen3-14B", "Qwen3-14"])


def test_change_chart_compares_second_model_with_first(q5_notebook, tmp_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = _notebook_cell("change_axis =")
    namespace = _run_matrix(q5_notebook, tmp_path)
    exec(compile(source, "q5-analysis.ipynb:change", "exec"), namespace)
    assert "change_axis" not in namespace

    triplet = {"A": "Qwen3-14B", "B": "Qwen3-14B-ft", "C": "gpt-5.2"}
    responses = [
        {**triplet, "characteristics": {"clarity": {"Qwen3-14B": -1, "Qwen3-14B-ft": 1}}},
        {**triplet, "characteristics": {
            "clarity": {"Qwen3-14B-ft": -1},
            "examples": {"Qwen3-14B": 1, "Qwen3-14B-ft": -1},
        }},
    ]
    namespace = _run_matrix(q5_notebook, tmp_path, responses, ["Qwen3-14B", "Qwen3-14B-ft"])
    exec(compile(source, "q5-analysis.ipynb:change", "exec"), namespace)
    axis = namespace["change_axis"]
    try:
        assert [label.get_text() for label in axis.get_yticklabels()][:2] == [
            "Clarity of explanation", "Quality of examples",
        ]
        assert [bar.get_width() for bar in axis.patches[:3]] == [100, -200, 0]
        texts = [text.get_text() for text in axis.texts]
        assert texts[:3] == ["+100", "−200", "–"]
        assert "n 1 → 2" in texts and "n 0 → 0" in texts
        assert "Qwen3-14B-ft relative to Qwen3-14B" in axis.get_xlabel()
    finally:
        plt.close(axis.figure)


@pytest.mark.parametrize(("criterion", "base_case", "tuned_case"), [
    ("q6", [1, 0, 100, 0, 1, -100], [0, 1, -100, 2, 0, 100]),
    ("q1", [0, 1, -100, 1, 0, 100], [1, 0, 100, 0, 1, -100]),
])
def test_split_separates_comments_by_which_model_is_ranked_higher(
    q5_notebook, tmp_path: Path, criterion: str, base_case: list[int], tuned_case: list[int],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base, tuned, other = "Qwen3-14B", "Qwen3-14B-ft", "gpt-5.2"
    triplet = {"A": base, "B": tuned, "C": other}
    responses = [
        {
            **triplet,
            "ranking": {"q6": {"best": base, "worst": other}, "q1": {"best": tuned, "worst": base}},
            "characteristics": {"clarity": {base: 1, tuned: -1}},
        },
        {
            **triplet,
            "ranking": {"q6": {"best": other, "worst": base}, "q1": {"best": base, "worst": tuned}},
            "characteristics": {"clarity": {base: -1, tuned: 1}},
        },
        {**triplet, "ranking": {"q6": {"best": tuned}}, "characteristics": {"clarity": {tuned: 1}}},
        {**triplet, "ranking": {"q6": {"best": other}}, "characteristics": {"clarity": {base: 1}}},
        {**triplet, "ranking": None, "characteristics": {"clarity": {base: 1}}},
    ]
    namespace = _run_matrix(q5_notebook, tmp_path, responses, [base, tuned])
    exec(compile(_notebook_cell("change_axis ="), "q5-analysis.ipynb:change", "exec"), namespace)
    source = re.sub(
        r"(?m)^split_criterion = .*$", f'split_criterion = "{criterion}"',
        _notebook_cell("split_matrix ="),
    )
    exec(compile(source, "q5-analysis.ipynb:split", "exec"), namespace)
    try:
        matrix = namespace["split_matrix"]
        cases = list(matrix.columns.get_level_values("case").unique())
        assert cases == ["Qwen3-14B ranked higher", "Qwen3-14B-ft ranked higher"]
        assert matrix.loc["Clarity of explanation", cases[0]].tolist() == base_case
        assert matrix.loc["Clarity of explanation", cases[1]].tolist() == tuned_case
        left, right = namespace["split_axes"]
        assert left.get_title().startswith(f"{cases[0]} ({criterion}, ")
        assert left.get_xlim() == right.get_xlim()
    finally:
        plt.close("all")


def test_diff_chart_plots_one_series_per_model(q5_notebook, tmp_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    namespace = _run_matrix(q5_notebook, tmp_path)
    exec(compile(_notebook_cell("diff_axis ="), "q5-analysis.ipynb:chart", "exec"), namespace)
    axis = namespace["diff_axis"]
    try:
        assert [series.get_label() for series in axis.containers] == [
            "Qwen3-14B", "Qwen3-14B-ft", "Qwen3-32B", "Llama-3.3-70B", "gpt-5.2",
        ]
        characteristics = [label.get_text().replace("\n", " ") for label in axis.get_xticklabels()]
        assert characteristics == list(namespace["characteristic_matrix"].index)
        heights = dict(zip(characteristics, (bar.get_height() for bar in axis.containers[-1])))
        assert heights["Clarity of explanation"] == 33
        assert heights["Quality of examples"] == 0
    finally:
        plt.close(axis.figure)


def test_heatmap_shows_difference_and_count_in_each_cell(q5_notebook, tmp_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    namespace = _run_matrix(q5_notebook, tmp_path)
    exec(compile(_notebook_cell("heatmap_axis ="), "q5-analysis.ipynb:heatmap", "exec"), namespace)
    axis = namespace["heatmap_axis"]
    try:
        assert axis.images[0].get_array().shape == (14, 5)
        cells = {}
        for text in axis.texts:
            column, row = text.get_position()
            cells.setdefault((round(row), round(column)), []).append(text.get_text())
        rows = [label.get_text() for label in axis.get_yticklabels()]
        columns = [label.get_text() for label in axis.get_xticklabels()]
        clarity, examples = rows.index("Clarity of explanation"), rows.index("Quality of examples")
        assert cells[clarity, columns.index("gpt-5.2")] == ["+33", "n=3"]
        assert cells[clarity, columns.index("Qwen3-14B")] == ["−100", "n=1"]
        assert cells[examples, columns.index("gpt-5.2")] == ["0", "n=2"]
        assert cells[clarity, columns.index("Qwen3-32B")] == ["–", "n=0"]
    finally:
        plt.close(axis.figure)
