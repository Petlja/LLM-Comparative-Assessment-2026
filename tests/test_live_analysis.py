import ast
import json
import re
from datetime import datetime
from io import StringIO
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from urllib.request import Request

import pandas as pd
import pytest


@pytest.mark.parametrize("ranking", [
    {"q1": {"best": "model-a", "worst": "model-c"},
     "q2": {"best": "model-b", "worst": "model-a"}},
    {"q1": {"best": "model-b"}},
    None,
])
def test_q5_export_includes_matching_rankings(tmp_path: Path, ranking) -> None:
    notebook_path = Path(__file__).parents[1] / "suvrey-analisys" / "live-analisys.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = next(
        "".join(cell["source"]) for cell in notebook["cells"]
        if cell["cell_type"] == "code" and "q5_responses.append(" in "".join(cell["source"])
    )
    prefixes = ["TC-001__0__group-01", "TC-002__0__group-01"]
    survey_path = tmp_path / "survey.json"
    survey_path.write_text(json.dumps({"pages": [{"elements": [
        {
            "type": "matrixdropdown", "name": f"{prefix}__ranking",
            "columns": [{"choices": [
                {"text": f"LLM {letter}", "value": f"model-{letter.lower()}"}
                for letter in "ABC"
            ]}],
        }
        for prefix in prefixes
    ]}]}), encoding="utf-8")
    other_ranking = {"q1": {"best": "model-c", "worst": "model-b"}}
    answers = {
        f"{prefixes[0]}__q5": "First comment",
        f"{prefixes[1]}__q5": "Second comment",
        f"{prefixes[1]}__ranking": other_ranking,
    }
    if ranking is not None:
        answers[f"{prefixes[0]}__ranking"] = ranking
    exec(compile(source, "live-analisys.ipynb:q5-export", "exec"), {
        "survey_responce": SimpleNamespace(SURVEY_PATH=survey_path, RESPONSE_DIR=tmp_path),
        "responses": [
            {"label": "p01", "answers": answers},
            {"label": "p02", "answers": {
                f"{prefixes[0]}__q5": "Another participant",
                f"{prefixes[0]}__ranking": other_ranking,
            }},
            {"label": "p03", "answers": {
                f"{prefixes[0]}__q5": "  ",
                f"{prefixes[0]}__ranking": other_ranking,
            }},
        ],
    })
    exported = json.loads((tmp_path / "responces-q5.json").read_text(encoding="utf-8"))
    models = {"A": "model-a", "B": "model-b", "C": "model-c"}
    assert exported == [
        {"q5": "First comment", "ranking": ranking, **models, "label": "p01"},
        {"q5": "Second comment", "ranking": other_ranking, **models, "label": "p01"},
        {"q5": "Another participant", "ranking": other_ranking, **models, "label": "p02"},
    ]


@pytest.mark.parametrize("filename", [
    "api-data-responses.json", "api-data-participants.json", "api-data-participant-questions.json",
])
@pytest.mark.parametrize("contents", [None, "{invalid"])
def test_cached_data_errors_do_not_fetch(
    tmp_path: Path, monkeypatch, filename: str, contents: str | None,
) -> None:
    helpers = run_path(
        str(Path(__file__).parents[1] / "suvrey-analisys" / "survey_responce.py")
    )
    load = helpers["load_cached_api"]

    def unexpected_fetch(*args, **kwargs):
        pytest.fail("Reading cached data must not access the API.")

    monkeypatch.setitem(load.__globals__, "fetch_api", unexpected_fetch)
    if contents is not None:
        (tmp_path / filename).write_text(contents, encoding="utf-8")
    endpoint = next(
        endpoint for endpoint, name in helpers["API_CACHE_FILES"].items()
        if name == filename
    )
    if contents is None:
        with pytest.raises(FileNotFoundError, match="fetch_live_data"):
            load(endpoint, tmp_path)
    else:
        with pytest.raises(json.JSONDecodeError):
            load(endpoint, tmp_path)


def test_failed_refresh_keeps_previous_cache(tmp_path: Path, monkeypatch) -> None:
    helpers = run_path(
        str(Path(__file__).parents[1] / "suvrey-analisys" / "survey_responce.py")
    )
    for filename in helpers["API_CACHE_FILES"].values():
        (tmp_path / filename).write_text("[]", encoding="utf-8")

    def fetch_api(path: str) -> list[dict]:
        if path == "/api/participant-questions":
            raise TimeoutError("Question timestamps unavailable")
        return [{"token": "new", "answers": {}}]

    monkeypatch.setitem(helpers["fetch_live_data"].__globals__, "fetch_api", fetch_api)
    with pytest.raises(TimeoutError, match="Question timestamps unavailable"):
        helpers["fetch_live_data"](tmp_path)
    for filename in helpers["API_CACHE_FILES"].values():
        assert (tmp_path / filename).read_text(encoding="utf-8") == "[]"
    snapshot, = tmp_path.glob("responce-*.json")
    assert json.loads(snapshot.read_text(encoding="utf-8")) == [{"token": "new", "answers": {}}]


def test_notebook_recalculates_from_disk_without_config_or_api(
    tmp_path: Path, monkeypatch,
) -> None:
    analysis_dir = Path(__file__).parents[1] / "suvrey-analisys"
    helpers = run_path(str(analysis_dir / "survey_responce.py"))
    notebook = json.loads((analysis_dir / "live-analisys.ipynb").read_text(encoding="utf-8"))
    question = "TC-002__0__group-01__ranking"
    survey_path = tmp_path / "survey.json"
    survey_path.write_text(json.dumps({"pages": [{"elements": [{
        "type": "matrixdropdown", "name": question,
        "rows": [{"value": "q1", "text": "Accuracy"}],
    }]}]}), encoding="utf-8")
    payloads = {
        "/api/responses": [{
            "token": "one", "label": "p99", "status": "draft", "last_page": 1,
            "submitted_at": "2026-10-09T12:00:00",
            "answers": {question: {"q1": {"best": "a", "worst": "c"}}},
        }],
        "/api/participants/": [{"token": "one", "label": "p99", "variables": {"group": 1}}],
        "/api/participant-questions": [{
            "token": "one", "question_name": question,
            "first_answered_at": "2026-10-09T12:00:00",
        }],
    }
    for endpoint, filename in helpers["API_CACHE_FILES"].items():
        (tmp_path / filename).write_text(json.dumps(payloads[endpoint]), encoding="utf-8")

    def unexpected_network(*args, **kwargs):
        pytest.fail("Offline recalculation must not load API settings or make requests.")

    helper_globals = helpers["prepare_live_responses"].__globals__
    monkeypatch.setitem(helper_globals, "urlopen", unexpected_network)
    monkeypatch.setitem(helper_globals, "load_survey_config", unexpected_network)
    monkeypatch.setitem(helper_globals, "RESPONSE_DIR", tmp_path)
    monkeypatch.setitem(helper_globals, "SURVEY_PATH", survey_path)
    namespace = {
        **helpers, "pd": pd, "Markdown": str, "display": lambda value: None,
    }
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        source = re.sub(r"(?m)^refresh_data = .*", "refresh_data = False", source)
        code = compile(source, "live-analisys.ipynb", "exec")
        assert "fetch_api(" not in source
        if "fetch_live_data()" in source:
            assert source.startswith("refresh_data =")
        if source.startswith(("refresh_data =", "n_cases_min =", "timeline_participant =")) or (
            cell.get("id") == "participant-activity"
        ):
            exec(code, namespace)

    assert namespace["responses"] == payloads["/api/responses"]
    assert namespace["participants"] == payloads["/api/participants/"]
    assert namespace["question_timeline"]["question_name"].tolist() == [question]
    assert namespace["participant_activity"]["participant"].tolist() == ["p99"]
    assert not list(tmp_path.glob("responce-*.json"))


@pytest.mark.parametrize("min_completed_cases", [-1, 0, 2, 3, 4])
@pytest.mark.parametrize("initial_responses", [
    [],
    [{"token": "one", "label": "p01", "answers": {"q1": "Odgovor čćš"}},
     {"token": "test", "label": "test01", "answers": {"q1": "synthetic"}}],
])
def test_refresh_archives_and_caches_data_for_offline_recalculation(
    tmp_path: Path, monkeypatch, initial_responses: list[dict],
    min_completed_cases: int,
) -> None:
    notebook_path = Path(__file__).parents[1] / "suvrey-analisys" / "live-analisys.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = next(
        "".join(cell["source"]) for cell in notebook["cells"]
        if "".join(cell["source"]).startswith("n_cases_min =")
    )
    refresh_source = next(
        "".join(cell["source"]) for cell in notebook["cells"]
        if "".join(cell["source"]).startswith("refresh_data =")
    )
    refresh_source = re.sub(
        r"(?m)^refresh_data = .*", "refresh_data = False", refresh_source,
    )
    source = re.sub(
        r"(?m)^min_completed_cases = .*",
        f"min_completed_cases = {min_completed_cases}",
        source,
    )
    analysis_dir = tmp_path / "suvrey-analisys"
    analysis_dir.mkdir()
    (analysis_dir / "live-analisys-config.json").write_text(
        json.dumps({"base_url": "http://localhost", "admin_token": "test-token"}),
        encoding="utf-8",
    )
    monkeypatch.chdir(analysis_dir)
    raw_responses = initial_responses
    participants = [{"token": "excluded", "label": "test-participant"}]
    questions = [{"token": "one", "question_name": "q1", "first_answered_at": "2026-10-09T12:00:00"}]
    calls = []
    limited_responses = []
    completed_cases = {"p01": 2, "p02": 3}
    summarized_responses = []

    class FixedDatetime:
        @staticmethod
        def now() -> datetime:
            return datetime(2026, 10, 9, 13, 3)

    helper_namespace = run_path(
        str(Path(__file__).parents[1] / "suvrey-analisys" / "survey_responce.py")
    )
    prepare_live_responses = helper_namespace["prepare_live_responses"]
    helper_globals = prepare_live_responses.__globals__

    def urlopen(request: Request, timeout: int) -> StringIO:
        assert timeout == 30
        calls.append(request.full_url)
        data = {
            "http://localhost/api/responses": raw_responses,
            "http://localhost/api/participants/": participants,
            "http://localhost/api/participant-questions": questions,
        }[request.full_url]
        return StringIO(json.dumps(data))

    def limit_response_cases(responses, survey_path, n_cases, *, min_cases):
        assert min_cases == 1
        assert n_cases == 99
        limited_responses.append(responses)
        return []

    def summarize_participants(responses, participant_data, survey_path):
        assert participant_data == participants
        assert responses == [
            response for response in raw_responses
            if response["label"].startswith("p")
        ]
        assert len(summarized_responses) == len(limited_responses)
        summarized_responses.append(responses)
        return [
            {"completed_cases": completed_cases[response["label"]]}
            for response in responses
        ]

    monkeypatch.setitem(helper_globals, "datetime", FixedDatetime)
    monkeypatch.setitem(helper_globals, "urlopen", urlopen)
    monkeypatch.setitem(helper_globals, "limit_response_cases", limit_response_cases)
    monkeypatch.setitem(helper_globals, "summarize_participants", summarize_participants)
    monkeypatch.setitem(helper_globals, "CONFIG_PATH", analysis_dir / "live-analisys-config.json")
    monkeypatch.setitem(helper_globals, "SURVEY_PATH", "../eval/output/survey.json")
    monkeypatch.setitem(helper_globals, "CASES_PATH", "../eval/test-cases.yml")
    monkeypatch.setitem(helper_globals, "RESPONSE_DIR", Path("..") / "eval" / "final-assesment")

    namespace = {
        "prepare_live_responses": prepare_live_responses,
        "fetch_live_data": helper_namespace["fetch_live_data"],
    }
    exec(compile(refresh_source, "live-analisys.ipynb:refresh", "exec"), namespace)
    assert calls == []
    if min_completed_cases < 0:
        with pytest.raises(ValueError, match="min_completed_cases must be non-negative"):
            exec(compile(source, "live-analisys.ipynb:fetch", "exec"), namespace)
        assert calls == []
        return

    for data in [initial_responses, [{"token": "two", "label": "p02", "answers": {"q2": "updated"}}]]:
        raw_responses = data
        exec(compile(
            refresh_source.replace("refresh_data = False", "refresh_data = True"),
            "live-analisys.ipynb:refresh", "exec",
        ), namespace)
        output_dir = tmp_path / "eval" / "final-assesment"
        snapshots = list(output_dir.glob("responce-*.json"))
        assert len(snapshots) == 1
        assert snapshots[0].name == "responce-26-10-09-13-03.json"
        assert json.loads(snapshots[0].read_text(encoding="utf-8")) == data
        assert json.loads((output_dir / "api-data-responses.json").read_text(encoding="utf-8")) == data
        assert json.loads((output_dir / "api-data-participants.json").read_text(encoding="utf-8")) == participants
        assert helper_namespace["load_cached_api"]("/api/participant-questions") == questions
        saved_files = {
            path.name: (path.read_bytes(), path.stat().st_mtime_ns)
            for path in output_dir.iterdir()
        }
        calls_before_analysis = list(calls)
        for _ in range(2):
            exec(compile(source, "live-analisys.ipynb:cached-analysis", "exec"), namespace)
        assert calls == calls_before_analysis
        assert {
            path.name: (path.read_bytes(), path.stat().st_mtime_ns)
            for path in output_dir.iterdir()
        } == saved_files
        assert namespace["responses"] == []
        assert namespace["participants"] == participants
        assert limited_responses[-1] == [
            response for response in data if response["label"].startswith("p")
            and completed_cases[response["label"]] >= min_completed_cases
        ]
    assert calls == [
        "http://localhost/api/responses", "http://localhost/api/participants/",
        "http://localhost/api/participant-questions",
    ] * 2
    assert len(summarized_responses) == (4 if min_completed_cases > 0 else 0)


def test_prepare_live_responses_filters_answers_by_course(
    tmp_path: Path, monkeypatch,
) -> None:
    helper_namespace = run_path(
        str(Path(__file__).parents[1] / "suvrey-analisys" / "survey_responce.py")
    )
    prepare_live_responses = helper_namespace["prepare_live_responses"]
    monkeypatch.setitem(
        prepare_live_responses.__globals__,
        "limit_response_cases",
        lambda responses, survey_path, n_cases, *, min_cases: responses,
    )
    cases_path = tmp_path / "test-cases.yml"
    cases_path.write_text(
        "- case_key: TC-001\n  course_key: course-a\n"
        "- case_key: TC-002\n  course_key: course-b\n",
        encoding="utf-8",
    )
    raw_responses = [{
        "token": "one",
        "label": "p01",
        "answers": {
            "TC-001__0__group-01__ranking": {"q1": "a"},
            "TC-002__0__group-01__ranking": {"q1": "b"},
        },
    }]

    def load_cached_api(path: str, response_dir: Path) -> list[dict]:
        return raw_responses if path == "/api/responses" else []

    monkeypatch.setitem(prepare_live_responses.__globals__, "load_cached_api", load_cached_api)
    responses, _ = prepare_live_responses(
        "survey.json", cases_path, tmp_path / "snapshots",
        n_cases_min=1, n_cases_max=99, min_completed_cases=0,
        course_keys=["course-a"],
    )

    assert responses == [{
        "token": "one",
        "label": "p01",
        "answers": {"TC-001__0__group-01__ranking": {"q1": "a"}},
    }]


@pytest.mark.parametrize("course_keys", [None, []])
def test_prepare_live_responses_empty_course_filter_keeps_all_answers(
    tmp_path: Path, monkeypatch, course_keys: list[str] | None,
) -> None:
    helper_namespace = run_path(
        str(Path(__file__).parents[1] / "suvrey-analisys" / "survey_responce.py")
    )
    prepare_live_responses = helper_namespace["prepare_live_responses"]
    monkeypatch.setitem(
        prepare_live_responses.__globals__,
        "limit_response_cases",
        lambda responses, survey_path, n_cases, *, min_cases: responses,
    )
    raw_responses = [{
        "token": "one",
        "label": "p01",
        "answers": {"TC-001__0__group-01__ranking": {"q1": "a"}},
    }]

    def load_cached_api(path: str, response_dir: Path) -> list[dict]:
        return raw_responses if path == "/api/responses" else []

    monkeypatch.setitem(prepare_live_responses.__globals__, "load_cached_api", load_cached_api)
    responses, _ = prepare_live_responses(
        "survey.json", tmp_path / "missing.yml",
        tmp_path / "snapshots", n_cases_min=1, n_cases_max=99,
        min_completed_cases=0, course_keys=course_keys,
    )

    assert responses == raw_responses


@pytest.mark.parametrize("has_response", [False, True])
@pytest.mark.parametrize("min_completed_cases", [0, 1])
def test_prepare_live_responses_includes_not_started_participants(
    tmp_path: Path, monkeypatch, has_response: bool, min_completed_cases: int,
) -> None:
    helpers = run_path(
        str(Path(__file__).parents[1] / "suvrey-analisys" / "survey_responce.py")
    )
    prepare = helpers["prepare_live_responses"]
    question = "TC-001__0__group-01__ranking"
    survey_path = tmp_path / "survey.json"
    survey_path.write_text(json.dumps({"pages": [{"elements": [{
        "type": "matrixdropdown", "name": question,
        "rows": [{"value": "q1", "text": "Accuracy"}],
    }]}]}), encoding="utf-8")
    cases_path = tmp_path / "cases.yml"
    cases_path.write_text(
        "- case_key: TC-001\n  course_key: course-a\n", encoding="utf-8",
    )
    participants = [
        {"token": "started", "label": "p01", "variables": {"group": 1}},
        {"token": "waiting", "label": "p01", "variables": {"group": 2}},
        {"token": "suffix", "label": "p02-extra"},
        {"token": "excluded", "label": "test01"},
        {"token": "short", "label": "p1"},
        {"token": "unlabelled", "label": None},
    ]
    raw_responses = [{
        "token": "started", "label": "p01", "status": "completed",
        "last_page": 1, "submitted_at": "2026-10-13T12:00:00",
        "answers": {question: {"q1": {"best": "a", "worst": "c"}}},
    }] if has_response else []
    monkeypatch.setitem(
        prepare.__globals__, "load_cached_api",
        lambda path, response_dir: raw_responses if path == "/api/responses" else participants,
    )

    responses, returned_participants = prepare(
        survey_path, cases_path, tmp_path / "snapshots",
        n_cases_min=1, n_cases_max=1, min_completed_cases=min_completed_cases,
        course_keys=["course-a"],
    )

    expected = list(raw_responses)
    if min_completed_cases == 0:
        expected.extend({
            "token": participant["token"], "label": participant["label"],
            "status": "not-started", "last_page": None, "submitted_at": None,
            "answers": {},
        } for participant in participants[:3]
          if not has_response or participant["token"] != "started")
    assert responses == expected
    assert returned_participants == participants
    assert not (tmp_path / "snapshots").exists()
    summaries = helpers["summarize_participants"](responses, participants, survey_path)
    for response, summary in zip(responses, summaries):
        if response["status"] == "not-started":
            assert summary == {
                "participant": response["label"],
                "group": next(
                    participant.get("variables", {}).get("group")
                    for participant in participants
                    if participant["token"] == response["token"]
                ),
                "status": "not-started", "last_page": None, "saved_at": None,
                "completed_cases": 0, "incomplete_cases": 0, "complete_rankings": 0,
            }


@pytest.mark.parametrize("empty", [False, True])
def test_participant_table_displays_missing_values_as_blanks(empty: bool) -> None:
    notebook_path = Path(__file__).parents[1] / "suvrey-analisys" / "live-analisys.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = next(
        "".join(cell["source"]) for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        and "".join(cell["source"]).startswith("participant_stats =")
    )
    summaries = [] if empty else [
        {
            "participant": "p02", "group": None, "status": "not-started",
            "saved_at": None, "last_page": None, "completed_cases": 0,
            "incomplete_cases": 0, "complete_rankings": 0,
        },
        {
            "participant": "p01", "group": 1, "status": "draft",
            "saved_at": "2026-10-13T12:00:00", "last_page": 0,
            "completed_cases": 1, "incomplete_cases": 0, "complete_rankings": 6,
        },
    ]
    namespace = {
        "pd": pd, "responses": [], "participants": [],
        "summarize_participants": lambda responses, participants: summaries,
        "display": lambda value: None, "Markdown": str,
    }
    tree = ast.parse(source)
    result = tree.body.pop()
    assert isinstance(result, ast.Expr)
    exec(compile(tree, "live-analisys.ipynb:participants", "exec"), namespace)
    table = eval(
        compile(ast.Expression(result.value), "live-analisys.ipynb:participants", "eval"),
        namespace,
    )

    assert not table.isna().any().any()
    for rendered in (table.to_html(), table.to_string()):
        assert "NaN" not in rendered
        assert "<NA>" not in rendered
        assert "&lt;NA&gt;" not in rendered
    if empty:
        assert table.empty
    else:
        assert table["participant"].tolist() == ["p01", "p02"]
        assert table["saved_at"].tolist() == ["2026-10-13 14:00", ""]
        assert table["last_page"].tolist() == [0, ""]
        assert table["group"].tolist() == [1, ""]
        assert table["completed_cases"].tolist() == [1, 0]
        assert pd.isna(namespace["participant_stats"].iloc[0]["last_page"])


@pytest.mark.parametrize(
    "n_cases_min,n_cases_max,course_keys,expected",
    [
        (1, 99, None, {1: 3, 2: 2}),
        (1, 99, [], {1: 3, 2: 2}),
        (2, 3, None, {1: 2, 2: 1}),
        (2, 3, ["course-a"], {1: 2, 2: 0}),
        (1, 99, ["course-b"], {1: 1, 2: 1}),
        (1, 0, None, {1: 0, 2: 0}),
        (4, 99, None, {1: 0, 2: 0}),
    ],
)
def test_selected_case_counts_use_group_order_and_course_filters(
    tmp_path: Path, n_cases_min: int, n_cases_max: int,
    course_keys: list[str] | None, expected: dict[int, int],
) -> None:
    helpers = run_path(
        str(Path(__file__).parents[1] / "suvrey-analisys" / "survey_responce.py")
    )
    survey_path = tmp_path / "survey.json"
    survey_path.write_text(json.dumps({"pages": [
        {
            "visibleIf": f"{{group}} = {group}",
            "elements": [
                {
                    "type": "matrixdropdown",
                    "name": f"TC-{case:03}__0__group-{group:02}__ranking",
                    "rows": [{"value": "q1"}],
                },
                {"type": "comment", "name": f"comment-{case}-{group}"},
            ],
        }
        for case, group in [(1, 1), (2, 2), (2, 1), (3, 1), (1, 2)]
    ]}), encoding="utf-8")
    cases_path = tmp_path / "test-cases.yml"
    cases_path.write_text(
        "- case_key: TC-001\n  course_key: course-b\n"
        "- case_key: TC-002\n  course_key: course-a\n"
        "- case_key: TC-003\n  course_key: course-a\n",
        encoding="utf-8",
    )

    counts = helpers["selected_case_counts_by_group"](
        survey_path, cases_path, n_cases_min=n_cases_min,
        n_cases_max=n_cases_max, course_keys=course_keys,
    )

    assert counts == expected
    with pytest.raises(ValueError, match="Unknown course keys"):
        helpers["selected_case_counts_by_group"](
            survey_path, cases_path, n_cases_min=1,
            n_cases_max=99, course_keys=["unknown"],
        )


@pytest.mark.parametrize("empty", [False, True])
def test_group_table_counts_completion_independently_of_submission(empty: bool) -> None:
    notebook_path = Path(__file__).parents[1] / "suvrey-analisys" / "live-analisys.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    group_index = next(
        index for index, cell in enumerate(notebook["cells"])
        if cell["cell_type"] == "code"
        and "".join(cell["source"]).startswith("selected_cases_by_group =")
    )
    assert "Responses by group" in "".join(notebook["cells"][group_index - 1]["source"])
    assert "".join(notebook["cells"][group_index - 2]["source"]).startswith(
        "participant_stats ="
    )
    source = "".join(notebook["cells"][group_index]["source"])
    rows = [] if empty else [
        ("p01", 1, "submitted", 3, 18),
        ("p02", 1, "draft", 3, 18),
        ("p03", 1, "submitted", 1, 6),
        ("p04", 1, "draft", 0, 1),
        ("p05", 1, "not-started", 0, 0),
        ("p06", 2, "draft", 1, 6),
        ("p07", 10, "submitted", 0, 0),
        ("p08", None, "submitted", 3, 18),
    ]
    participant_stats = pd.DataFrame(rows, columns=[
        "participant", "group", "status", "completed_cases", "complete_rankings",
    ]).astype({"group": "Int64"})
    before = participant_stats.copy(deep=True)

    def selected_case_counts_by_group(**kwargs) -> dict[int, int]:
        assert kwargs == {
            "n_cases_min": 2, "n_cases_max": 4, "course_keys": ["course-a"],
        }
        return {1: 3, 2: 1, 10: 0}

    namespace = {
        "participant_stats": participant_stats,
        "selected_case_counts_by_group": selected_case_counts_by_group,
        "n_cases_min": 2, "n_cases_max": 4, "course_keys": ["course-a"],
    }
    tree = ast.parse(source)
    result = tree.body.pop()
    assert isinstance(result, ast.Expr)
    exec(compile(tree, "live-analisys.ipynb:groups", "exec"), namespace)
    table = eval(
        compile(ast.Expression(result.value), "live-analisys.ipynb:groups", "eval"),
        namespace,
    )

    pd.testing.assert_frame_equal(participant_stats, before)
    assert list(table.columns) == [
        "group", "participants", "no_cases_completed", "at_least_one_case_completed",
        "all_cases_completed", "submitted", "drafts", "not_started",
        "completed_cases", "complete_rankings",
    ]
    assert not table.isna().any().any()
    if empty:
        assert table.empty
    else:
        assert table.values.tolist() == [
            [1, 5, 2, 3, 2, 2, 2, 1, 7, 43],
            [2, 1, 0, 1, 1, 0, 1, 0, 1, 6],
            [10, 1, 1, 0, 0, 1, 0, 0, 0, 0],
            ["", 1, 0, 1, 0, 1, 0, 0, 3, 18],
        ]


@pytest.fixture
def timeline_cell() -> str:
    notebook_path = (
        Path(__file__).parents[1] / "suvrey-analisys" / "live-analisys.ipynb"
    )
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cell = next(
        cell for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        and "".join(cell["source"]).startswith("timeline_participant =")
    )
    assert cell["cell_type"] == "code"
    return "".join(cell["source"])


@pytest.fixture
def activity_cell() -> str:
    notebook_path = Path(__file__).parents[1] / "suvrey-analisys" / "live-analisys.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    return "".join(next(
        cell["source"] for cell in notebook["cells"]
        if cell.get("id") == "participant-activity"
    ))


def run_activity(
    cell: str, questions: list[dict], participants: list[dict],
    responses: list[dict] | None = None,
) -> dict:
    calls = []
    displayed = []

    def load_cached_api(path: str) -> list[dict]:
        calls.append(path)
        return questions

    namespace = {
        "pd": pd, "participants": participants, "load_cached_api": load_cached_api,
        "responses": participants if responses is None else responses,
        "display": displayed.append,
    }
    exec(compile(cell, "live-analisys.ipynb:activity", "exec"), namespace)
    assert calls == ["/api/participant-questions"]
    namespace["displayed"] = displayed
    return namespace


def test_activity_ranking_gap_thresholds_and_participant_isolation(activity_cell: str) -> None:
    timestamps = [
        "2026-10-06T08:00:00",
        "2026-10-06T08:00:00",
        "2026-10-06T08:19:59",
        "2026-10-06T08:39:59",
        "2026-10-06T11:39:58",
        "2026-10-06T14:39:58",
        "2026-10-07T14:39:58",
    ]
    questions = [
        {
            "token": "one", "question_name": f"TC-{i + 1:03}__0__group-01__ranking",
            "first_answered_at": timestamp,
        }
        for i, timestamp in enumerate(timestamps)
    ]
    questions += [
        {"token": "one", "question_name": "TC-002__comment", "first_answered_at": "2026-10-06T08:10:00"},
        {"token": "two", "question_name": "TC-002__ranking", "first_answered_at": "2026-10-06T08:05:00"},
        {"token": "test", "question_name": "TC-002__ranking", "first_answered_at": "invalid"},
    ]
    namespace = run_activity(activity_cell, questions[::-1], [
        {"token": "two", "label": "p02"},
        {"token": "one", "label": "p01"},
        {"token": "test", "label": "test01"},
    ])
    result = namespace["participant_activity"].set_index("participant")
    assert result.index.tolist() == ["p01", "p02"]
    one = result.loc["p01"]
    assert one["ranking_records"] == 7
    assert one["active_gaps"] == 2
    assert "active_minutes" not in result.columns
    assert "active_minutes" not in namespace["displayed"][-1].columns
    assert one["avg_active_gap_minutes"] == pytest.approx(1199 / 120)
    assert one["breaks_20m_to_under_3h"] == 2
    assert one["breaks_3h_or_more"] == 2
    assert one["active_days_excluding_TC001"] == 2
    assert result.loc["p02", "ranking_records"] == 1
    assert result.loc["p02", "active_gaps"] == 0
    assert pd.isna(result.loc["p02", "avg_active_gap_minutes"])
    assert namespace["displayed"][-1].loc[1, "avg_active_gap_minutes"] == ""


def test_activity_days_use_local_dates_and_any_question_except_tc001(activity_cell: str) -> None:
    questions = [
        {"token": "one", "question_name": "TC-001__ranking", "first_answered_at": "2026-10-05T10:00:00"},
        {"token": "one", "question_name": "TC-001__comment", "first_answered_at": "2026-10-06T21:55:00"},
        {"token": "one", "question_name": "TC-002__ranking", "first_answered_at": "2026-10-06T21:59:00"},
        {"token": "one", "question_name": "TC-003__ranking", "first_answered_at": "2026-10-06T22:01:00"},
        {"token": "one", "question_name": "TC-004__comment", "first_answered_at": "2026-10-08T10:00:00"},
        {"token": "two", "question_name": "TC-001__ranking", "first_answered_at": "2026-10-05T10:00:00"},
    ]
    namespace = run_activity(activity_cell, questions, [
        {"token": "one", "label": "p01"}, {"token": "two", "label": "p02"},
    ])
    result = namespace["participant_activity"].set_index("participant")
    assert result.loc["p01", "active_days_excluding_TC001"] == 2
    assert result.loc["p01", "avg_active_gap_minutes"] == 2
    assert result.loc["p01", "breaks_3h_or_more"] == 1
    assert result.loc["p02", "active_days_excluding_TC001"] == 0


@pytest.mark.parametrize("retained_tokens", [[], ["one"], ["one", "two"]])
def test_activity_only_includes_filtered_responses(
    activity_cell: str, retained_tokens: list[str], capsys,
) -> None:
    participants = [
        {"token": "one", "label": "p01"},
        {"token": "two", "label": "p02"},
    ]
    questions = [
        {
            "token": token, "question_name": "TC-002__ranking",
            "first_answered_at": "2026-10-06T08:00:00" if token in retained_tokens else "invalid",
        }
        for token in ["one", "two", "unregistered"]
    ]
    namespace = run_activity(
        activity_cell, questions, participants,
        responses=[{"token": token} for token in retained_tokens + ["unregistered"]],
    )
    assert namespace["participant_activity"]["participant"].tolist() == [
        participant["label"] for participant in participants
        if participant["token"] in retained_tokens
    ]
    assert capsys.readouterr().out == (
        f"Totals: participants={len(retained_tokens)} | ranking_records={len(retained_tokens)} | "
        "active_gaps=0 | avg_active_gap_minutes= | breaks_20m_to_under_3h=0 | "
        f"breaks_3h_or_more=0 | active_participant_days_excluding_TC001={len(retained_tokens)}\n"
    )


@pytest.mark.parametrize("participants", [
    [], [{"token": "one", "label": "p01"}],
])
def test_activity_handles_no_question_records(activity_cell: str, participants: list[dict], capsys) -> None:
    namespace = run_activity(activity_cell, [], participants)
    assert capsys.readouterr().out == (
        f"Totals: participants={len(participants)} | ranking_records=0 | active_gaps=0 | "
        "avg_active_gap_minutes= | breaks_20m_to_under_3h=0 | breaks_3h_or_more=0 | "
        "active_participant_days_excluding_TC001=0\n"
    )
    result = namespace["participant_activity"]
    assert len(result) == len(participants)
    if participants:
        assert "active_minutes" not in result.columns
        assert result.loc[0, "active_days_excluding_TC001"] == 0
        assert result.loc[0, "ranking_records"] == 0
        assert result.loc[0, "breaks_20m_to_under_3h"] == 0
        assert result.loc[0, "breaks_3h_or_more"] == 0
        assert pd.isna(result.loc[0, "avg_active_gap_minutes"])


def test_activity_prints_weighted_totals_before_table(activity_cell: str, capsys) -> None:
    questions = [
        {
            "token": token, "question_name": f"TC-{i + 2:03}__ranking",
            "first_answered_at": f"2026-10-06T{time}:00",
        }
        for token, times in [
            ("one", ["08:00", "08:02", "08:06", "08:26", "11:26"]),
            ("two", ["08:00", "08:12"]),
            ("three", ["08:00"]),
        ]
        for i, time in enumerate(times)
    ]
    output_before_table = []

    def display(table):
        output_before_table.append(capsys.readouterr().out)
        assert len(table) == 3

    exec(compile(activity_cell, "live-analisys.ipynb:activity", "exec"), {
        "pd": pd,
        "responses": [{"token": token} for token in ["one", "two", "three"]],
        "participants": [
            {"token": token, "label": f"p{i:02}"}
            for i, token in enumerate(["one", "two", "three"], start=1)
        ],
        "load_cached_api": lambda path: questions,
        "display": display,
    })
    assert output_before_table == [
        "Totals: participants=3 | ranking_records=8 | active_gaps=3 | "
        "avg_active_gap_minutes=6.00 | breaks_20m_to_under_3h=1 | breaks_3h_or_more=1 | "
        "active_participant_days_excluding_TC001=3\n"
    ]


@pytest.mark.parametrize("timestamps", [
    ["2026-10-05T23:00:00+02:00", "2026-10-06T03:59:59+02:00", "2026-10-06T04:00:00+02:00"],
    ["2026-03-28T23:00:00+01:00", "2026-03-29T03:59:59+02:00", "2026-03-29T04:00:00+02:00"],
    ["2026-10-24T23:00:00+02:00", "2026-10-25T03:59:59+01:00", "2026-10-25T04:00:00+01:00"],
])
@pytest.mark.parametrize("include_boundary", [False, True])
def test_activity_days_start_at_four_local_time(
    activity_cell: str, timestamps: list[str], include_boundary: bool,
) -> None:
    questions = [
        {
            "token": "one", "question_name": f"TC-{i + 2:03}__ranking",
            "first_answered_at": timestamp,
        }
        for i, timestamp in enumerate(timestamps if include_boundary else timestamps[:2])
    ]
    namespace = run_activity(activity_cell, questions, [{"token": "one", "label": "p01"}])
    assert namespace["participant_activity"].loc[0, "active_days_excluding_TC001"] == (
        2 if include_boundary else 1
    )


@pytest.mark.parametrize("timestamp", ["invalid", None, ""])
def test_activity_rejects_invalid_or_missing_timestamps(activity_cell: str, timestamp: str | None) -> None:
    with pytest.raises(ValueError):
        run_activity(activity_cell, [{
            "token": "one", "question_name": "TC-002__ranking",
            "first_answered_at": timestamp,
        }], [{"token": "one", "label": "p01"}])


def run_timeline(cell: str, questions: list[dict], participants: list[dict]) -> dict:
    calls = []
    displayed = []

    def load_cached_api(path: str) -> list[dict]:
        calls.append(path)
        return questions

    namespace = {
        "pd": pd,
        "participants": participants,
        "load_cached_api": load_cached_api,
        "Markdown": str,
        "display": displayed.append,
    }
    exec(compile(cell, "live-analisys.ipynb:timeline", "exec"), namespace)
    assert calls == ["/api/participant-questions"]
    namespace["displayed"] = displayed
    return namespace


def test_timeline_filters_participant_and_sorts_timestamps(timeline_cell: str) -> None:
    participants = [
        {"token": "selected", "label": "p20"},
        {"token": "excluded", "label": "p21"},
    ]
    questions = [
        {"token": "selected", "question_name": "later", "first_answered_at": "2026-10-06T12:00:00"},
        {"token": "excluded", "question_name": "other", "first_answered_at": "2026-10-06T09:00:00"},
        {"token": "selected", "question_name": "earlier", "first_answered_at": "2026-10-06T10:00:00.123000"},
        {"token": "selected", "question_name": "same_time", "first_answered_at": "2026-10-06T10:00:00.123000"},
    ]

    namespace = run_timeline(timeline_cell, questions, participants)
    timeline = namespace["question_timeline"]

    assert namespace["timeline_participant"] == "p20"
    assert list(timeline.columns) == ["question_name", "first_answered_at"]
    assert timeline["question_name"].tolist() == ["earlier", "same_time", "later"]
    assert str(timeline["first_answered_at"].dt.tz) == "UTC"
    assert isinstance(namespace["displayed"][-1], pd.DataFrame)
    assert namespace["displayed"][-1]["first_answered_at"].tolist() == [
        "2026-10-06 12:00",
        "2026-10-06 12:00",
        "2026-10-06 14:00",
    ]


def test_timeline_reports_no_records(timeline_cell: str) -> None:
    namespace = run_timeline(
        timeline_cell, [], [{"token": "selected", "label": "p20"}],
    )

    assert namespace["question_timeline"].empty
    assert namespace["displayed"][-1] == "No question timestamps recorded for this participant."


@pytest.mark.parametrize("participants", [
    [],
    [{"token": "a", "label": "p20"}, {"token": "b", "label": "p20"}],
])
def test_timeline_rejects_missing_or_ambiguous_participant(
    timeline_cell: str, participants: list[dict],
) -> None:
    with pytest.raises(ValueError, match="Expected one participant labelled 'p20'"):
        run_timeline(timeline_cell, [], participants)


def test_timeline_rejects_invalid_timestamp(timeline_cell: str) -> None:
    with pytest.raises(ValueError):
        run_timeline(
            timeline_cell,
            [{"token": "selected", "question_name": "ranking", "first_answered_at": "invalid"}],
            [{"token": "selected", "label": "p07"}],
        )


def test_extract_observations_uses_shared_paths_by_default(tmp_path: Path) -> None:
    helper_namespace = run_path(
        str(Path(__file__).parents[1] / "suvrey-analisys" / "survey_responce.py")
    )
    extract_observations = helper_namespace["extract_observations_by_case_type"]
    helper_globals = extract_observations.__globals__
    survey_path = tmp_path / "survey.json"
    survey_path.write_text(json.dumps({"pages": [{"elements": [{
        "type": "matrixdropdown",
        "name": "TC-001__0__group-01__ranking",
        "columns": [{"choices": [{"value": model} for model in ("a", "b", "c")]}],
        "rows": [{"value": "q1", "text": "Accuracy"}],
    }]}]}), encoding="utf-8")
    cases_path = tmp_path / "test-cases.yml"
    cases_path.write_text("- case_key: TC-001\n  inclusive: true\n", encoding="utf-8")
    helper_globals["SURVEY_PATH"] = survey_path
    helper_globals["CASES_PATH"] = cases_path
    responses = [{"answers": {
        "TC-001__0__group-01__ranking": {
            "q1": {"best": "a", "worst": "c"},
        },
    }}]

    observations = extract_observations(responses, skip_incomplete=True)

    assert observations["total"]["Accuracy"][0].triplet == ("a", "b", "c")
    assert observations["inclusive"]["Accuracy"][0].case_key == "TC-001"
    assert observations["general"] == {}


@pytest.mark.parametrize("rank_method", ["rank_borda", "rank_plackett_luce"])
@pytest.mark.parametrize("case_keys", [[], ["TC-001"], ["TC-004"], ["TC-001", "TC-004"]])
def test_ranking_datasets_include_case_type_columns(
    tmp_path: Path, monkeypatch, rank_method: str, case_keys: list[str],
) -> None:
    analysis_dir = Path(__file__).parents[1] / "suvrey-analisys"
    monkeypatch.syspath_prepend(str(analysis_dir))
    monkeypatch.chdir(analysis_dir)
    import survey_responce

    notebook = json.loads((analysis_dir / "live-analisys.ipynb").read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][8]["source"])
    source = source.replace("rank_method = rank_borda", f"rank_method = {rank_method}")
    survey_path = tmp_path / "survey.json"
    survey_path.write_text(json.dumps({"pages": [
        {"elements": [{
            "type": "matrixdropdown",
            "name": f"{case_key}__0__group-01__ranking",
            "columns": [{"choices": [{"value": model} for model in models]}],
            "rows": [{"value": "q1", "text": "Accuracy"}],
        }]}
        for case_key, models in [
            ("TC-001", ["a", "b", "c"]),
            ("TC-004", ["d", "b", "a"]),
        ]
    ]}), encoding="utf-8")
    responses = [{"answers": {
        f"{case_key}__0__group-01__ranking": {
            "q1": {"best": "a" if case_key == "TC-001" else "d", "worst": "c" if case_key == "TC-001" else "a"},
        }
        for case_key in case_keys
    }}]
    displayed = []
    namespace = {
        "pd": pd, "responses": responses, "survey_path": survey_path,
        "CASES_PATH": survey_responce.CASES_PATH,
        "rank_borda": survey_responce.rank_borda,
        "rank_plackett_luce": survey_responce.rank_plackett_luce,
        "rank_by_category": survey_responce.rank_by_category,
        "rank_overall": survey_responce.rank_overall,
        "Markdown": str, "display": displayed.append,
    }
    exec(compile(source, "live-analisys.ipynb:rankings", "exec"), namespace)

    comparison_source = (
        'comparison_models = ("a", "b")\n'
        + "".join(notebook["cells"][-1]["source"]).split("\n", 1)[1]
    )
    comparison_namespace = {**namespace, "display": lambda output: None}
    exec(compile(comparison_source, "live-analisys.ipynb:head-to-head", "exec"), comparison_namespace)
    assert comparison_namespace["overall_head_to_head"].to_dict("list") == {
        "wins_total": [int("TC-001" in case_keys), int("TC-004" in case_keys)],
        "wins_inclusive": [int("TC-001" in case_keys), 0],
        "wins_general": [0, int("TC-004" in case_keys)],
    }

    overall = namespace["overall_rankings"]
    assert overall.index.name == "rank_total"
    assert list(overall.columns) == [
        "model", "score_total", "answer_count_total",
        "rank_inclusive", "score_inclusive", "answer_count_inclusive",
        "rank_general", "score_general", "answer_count_general",
    ]
    if not case_keys:
        assert overall.empty
        assert namespace["rankings_by_category"] == {}
        assert displayed[-1] == "No complete rankings yet."
        return
    rendered_tables = [output.data for output in displayed if hasattr(output, "data")]
    assert len(rendered_tables) == 2
    for html in rendered_tables:
        assert html.count("<table ") == 3
        assert html.index("<h4>Total</h4>") < html.index("<h4>Inclusive</h4>") < html.index("<h4>General</h4>")
        assert "display: flex" in html
        assert "overflow-x: auto" in html
        assert "&lt;NA&gt;" not in html
        assert "rank_total" not in html
        assert "score_inclusive" not in html
    for dataset in (overall, namespace["rankings_by_category"]["Accuracy"]):
        assert dataset["answer_count_total"].equals(
            dataset["answer_count_inclusive"] + dataset["answer_count_general"]
        )
        for kind, case_key, winner in [("inclusive", "TC-001", "a"), ("general", "TC-004", "d")]:
            if case_key in case_keys:
                assert dataset.loc[dataset[f"rank_{kind}"] == 1, "model"].tolist() == [winner]
            else:
                assert dataset[f"rank_{kind}"].isna().all()
                assert dataset[f"score_{kind}"].isna().all()
                assert (dataset[f"answer_count_{kind}"] == 0).all()


@pytest.fixture
def head_to_head_cell() -> str:
    notebook_path = Path(__file__).parents[1] / "suvrey-analisys" / "live-analisys.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    ranking_source = next(
        "".join(cell["source"]) for cell in notebook["cells"]
        if "def chart_text(" in "".join(cell["source"])
    )
    helpers = ast.parse(ranking_source)
    helpers.body = [
        node for node in helpers.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("chart_text", "category_label", "model_color")
        or isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id in ("CHART_TEXT", "CATEGORY_ENGLISH", "MODEL_COLORS")
            for target in node.targets
        )
    ]
    return (
        'from hashlib import sha256\nimport matplotlib.pyplot as plt\nlanguage = "en"\n'
        + ast.unparse(helpers) + "\n"
        'comparison_models = ("Qwen/Qwen3-14B", "Qwen/Qwen3-32B")\n'
        + next(
            "".join(cell["source"]) for cell in notebook["cells"]
            if "def head_to_head_dataset(" in "".join(cell["source"])
        ).split("\n", 1)[1]
    )


def run_head_to_head(cell: str, inclusive: dict, general: dict) -> dict:
    import matplotlib

    matplotlib.use("Agg")

    categories = dict.fromkeys([*inclusive, *general])
    total = {
        category: inclusive.get(category, []) + general.get(category, [])
        for category in categories
    }
    displayed = []
    namespace = {
        "pd": pd, "Markdown": str, "display": displayed.append,
        "triplets_by_case_type": {
            "total": total, "inclusive": inclusive, "general": general,
        },
    }
    exec(compile(cell, "live-analisys.ipynb:head-to-head", "exec"), namespace)
    namespace["displayed"] = displayed
    return namespace


@pytest.mark.parametrize("contents, message", [
    ("case_key,score\nTC-001,90\n", "case_key and verdict columns"),
    ("case_key,verdict\n", "no case verdicts"),
    ("case_key,verdict\n,base\n", "Missing case_key"),
    ("case_key,verdict\nTC-001,\n", "Invalid judge verdict"),
    ("case_key,verdict\nTC-001\n", "Invalid judge verdict"),
    ("case_key,verdict\nTC-001,unknown\n", "Invalid judge verdict"),
    ("case_key,verdict\nTC-001,base\nTC-001,ft\n", "Duplicate judge verdict"),
])
def test_load_judge_case_verdicts_rejects_invalid_data(
    tmp_path: Path, contents: str, message: str,
) -> None:
    helpers = run_path(
        str(Path(__file__).parents[1] / "suvrey-analisys" / "survey_responce.py")
    )
    csv_path = tmp_path / "judge.csv"
    csv_path.write_text(contents, encoding="utf-8-sig")
    with pytest.raises(ValueError, match=message):
        helpers["load_judge_case_verdicts"](csv_path)


def test_load_judge_case_verdicts_uses_final_verdict_only(tmp_path: Path) -> None:
    helpers = run_path(
        str(Path(__file__).parents[1] / "suvrey-analisys" / "survey_responce.py")
    )
    csv_path = tmp_path / "judge.csv"
    csv_path.write_text(
        "case_key,verdict,score_gap_ft_minus_base,base_first_verdict\n"
        "TC-001,base,50,ft\nTC-002,ft,-40,base\nTC-003,tie,20,ft\n",
        encoding="utf-8-sig",
    )
    assert helpers["load_judge_case_verdicts"](csv_path) == {
        "TC-001": "base", "TC-002": "ft", "TC-003": "tie",
    }


@pytest.fixture
def judge_report(tmp_path: Path, monkeypatch, head_to_head_cell: str):
    analysis_dir = Path(__file__).parents[1] / "suvrey-analisys"
    monkeypatch.syspath_prepend(str(analysis_dir))
    import survey_responce

    csv_dir = tmp_path / "eval" / "output"
    csv_dir.mkdir(parents=True)
    (csv_dir / "judge-eval_gpt-5.4-v2_qwen3-14b-vs-ft.csv").write_text(
        "case_key,verdict\nTC-001,base\nTC-002,ft\nTC-003,tie\nTC-004,base\n",
        encoding="utf-8-sig",
    )
    notebook = json.loads((analysis_dir / "live-analisys.ipynb").read_text(encoding="utf-8"))
    source = next(
        "".join(cell["source"]) for cell in notebook["cells"]
        if "judge_csv_path =" in "".join(cell["source"])
    )

    def run(rows: dict, language: str = "en") -> dict:
        namespace = run_head_to_head(head_to_head_cell, {}, {})
        namespace.update({
            "comparison_models": None,
            "ANALYSIS_DIR": tmp_path / "suvrey-analisys",
            "observations_by_category": {
                category: [
                    survey_responce.RankingObservation(case_key, group, category, triplet)
                    for case_key, group, triplet in observations
                ]
                for category, observations in rows.items()
            },
            "language": language,
        })
        namespace["displayed"].clear()
        exec(compile(source, "live-analisys.ipynb:judge-verdict", "exec"), namespace)
        return namespace

    return run


@pytest.mark.parametrize("language", ["en", "sr"])
def test_judge_report_groups_human_wins_by_case_and_final_verdict(
    judge_report, language: str,
) -> None:
    base, ft = "Qwen/Qwen3-14B", "Qwen/Qwen3-14B-ft"
    namespace = judge_report({
        "Accuracy": [
            ("TC-001", 1, ("other", base, ft)),
            ("TC-001", 2, (ft, "other", base)),
            ("TC-002", 1, (ft, base, "other")),
            ("TC-003", 1, ("other", ft, base)),
            ("TC-004", 1, (base, "other", "third")),
        ],
        "Clarity": [("TC-001", 1, (base, ft, "other"))],
    }, language)

    assert namespace["judge_head_to_head_by_category"]["Accuracy"].to_dict("list") == {
        "wins_base": [1, 1], "wins_ft": [0, 1], "wins_tie": [0, 1],
    }
    assert namespace["judge_overall_head_to_head"].to_dict("list") == {
        "wins_base": [2, 1], "wins_ft": [0, 1], "wins_tie": [0, 1],
    }
    assert namespace["judge_subset_summary"].to_dict("list") == {
        "classified_cases": [2, 1, 1],
        "cases_with_filtered_rankings": [2, 1, 1],
        "cases_with_direct_comparisons": [1, 1, 1],
    }
    assert namespace["judge_cases"].to_dict("list") == {
        "case_key": ["TC-001", "TC-002", "TC-003", "TC-004"],
        "verdict": ["base", "ft", "tie", "base"],
    }
    figures = [item for item in namespace["displayed"] if hasattr(item, "savefig")]
    assert len(figures) == 3
    for figure in figures:
        assert len(figure.axes) == 3
        for verdict, axis in zip(("base", "ft", "tie"), figure.axes):
            assert axis.get_title().startswith(namespace["chart_text"](verdict))
    assert len(figures[-1].axes[0].patches) == 2


@pytest.mark.parametrize("rows", [
    {},
    {"Accuracy": [("TC-001", 1, ("Qwen/Qwen3-14B", "other", "third"))]},
])
def test_judge_report_handles_empty_subsets_and_no_direct_comparisons(
    judge_report, rows: dict,
) -> None:
    namespace = judge_report(rows)
    assert namespace["judge_overall_head_to_head"].to_dict("list") == {
        "wins_base": [0, 0], "wins_ft": [0, 0], "wins_tie": [0, 0],
    }
    assert namespace["judge_subset_summary"]["cases_with_direct_comparisons"].tolist() == [0, 0, 0]
    assert namespace["displayed"][-1] == "No complete rankings directly comparing the selected models yet."
    figures = [item for item in namespace["displayed"] if hasattr(item, "savefig")]
    assert all(
        axis.texts[0].get_text() == "No direct comparisons"
        for figure in figures for axis in figure.axes
    )


def test_judge_report_keeps_current_case_filter(judge_report) -> None:
    namespace = judge_report({
        "Accuracy": [("TC-002", 1, ("Qwen/Qwen3-14B", "Qwen/Qwen3-14B-ft", "other"))],
    })
    assert namespace["judge_subset_summary"]["cases_with_filtered_rankings"].tolist() == [0, 1, 0]
    assert namespace["judge_overall_head_to_head"].to_dict("list") == {
        "wins_base": [0, 0], "wins_ft": [1, 0], "wins_tie": [0, 0],
    }


def test_judge_report_rejects_unclassified_filtered_cases(judge_report) -> None:
    with pytest.raises(ValueError, match="No judge verdict for filtered cases: TC-999"):
        judge_report({
            "Accuracy": [("TC-999", 1, ("Qwen/Qwen3-14B", "Qwen/Qwen3-14B-ft", "other"))],
        })


def test_head_to_head_counts_relative_order_and_excludes_indirect_comparisons(
    head_to_head_cell: str,
) -> None:
    from itertools import permutations

    model_a, model_b = "Qwen/Qwen3-14B", "Qwen/Qwen3-32B"
    direct = list(permutations([model_a, model_b, "other"]))
    namespace = run_head_to_head(
        head_to_head_cell,
        {"Accuracy": direct[:3] + [
            (model_a, "other", "third"),
            ("other", model_b, "third"),
            ("other", "third", "fourth"),
        ]},
        {"Accuracy": direct[3:], "Clarity": [("other", model_b, model_a)]},
    )

    accuracy = namespace["head_to_head_by_category"]["Accuracy"]
    assert accuracy.index.tolist() == [model_a, model_b]
    assert accuracy.to_dict("list") == {
        "wins_total": [3, 3], "wins_inclusive": [2, 1], "wins_general": [1, 2],
    }
    clarity = namespace["head_to_head_by_category"]["Clarity"]
    assert clarity.to_dict("list") == {
        "wins_total": [0, 1], "wins_inclusive": [0, 0], "wins_general": [0, 1],
    }
    overall = namespace["overall_head_to_head"]
    assert overall.to_dict("list") == {
        "wins_total": [3, 4], "wins_inclusive": [2, 1], "wins_general": [1, 3],
    }
    assert overall["wins_total"].equals(overall["wins_inclusive"] + overall["wins_general"])
    assert namespace["displayed"][::2] == ["### Accuracy", "### Clarity", "### Overall"]
    for dataset, output in zip(
        [accuracy, clarity, overall], namespace["displayed"][1::2],
    ):
        from matplotlib.colors import to_rgba

        assert len(output.axes) == 3
        colors = {model_a: to_rgba("#A68BD4"), model_b: to_rgba("#6436B5")}
        for case_type, axis in zip(
            ("total", "inclusive", "general"), output.axes,
        ):
            wins = dataset[f"wins_{case_type}"].sort_values(
                ascending=False, kind="stable",
            )
            label = "All" if case_type == "total" else case_type.title()
            assert axis.get_title() == f"{label} ({wins.sum()} comparisons)"
            if wins.sum() == 0:
                assert not axis.patches
                assert [text.get_text() for text in axis.texts] == ["No direct comparisons"]
                continue
            assert [text.get_text() for text in axis.get_legend().get_texts()] == [
                f"{model}: {count} wins" for model, count in wins.items()
            ]
            for wedge, (model, count) in zip(axis.patches, wins.items()):
                assert wedge.theta2 - wedge.theta1 == pytest.approx(
                    360 * count / wins.sum(), abs=0.001,
                )
                assert wedge.get_facecolor() == colors[model]
            assert [text.get_text() for text in axis.texts if text.get_text()] == [
                f"{100 * count / wins.sum():.1f}%" for count in wins if count > 0
            ]

    assert not namespace["plt"].get_fignums()

    reversed_models = namespace["head_to_head_dataset"](
        {"total": direct, "inclusive": [], "general": direct},
        (model_b, model_a),
    )
    assert reversed_models.index.tolist() == [model_b, model_a]
    assert reversed_models["wins_total"].tolist() == [3, 3]
    with pytest.raises(ValueError, match="two distinct models"):
        namespace["head_to_head_dataset"](
            {"total": [], "inclusive": [], "general": []}, (model_a, model_a),
        )


@pytest.mark.parametrize("inclusive", [
    {},
    {"Accuracy": [("Qwen/Qwen3-14B", "other", "third")]},
])
def test_head_to_head_reports_no_direct_comparisons(
    head_to_head_cell: str, inclusive: dict,
) -> None:
    namespace = run_head_to_head(head_to_head_cell, inclusive, {})

    assert namespace["overall_head_to_head"].to_dict("list") == {
        "wins_total": [0, 0], "wins_inclusive": [0, 0], "wins_general": [0, 0],
    }
    assert namespace["displayed"][-1] == (
        "No complete rankings directly comparing the selected models yet."
    )
    for figure in namespace["displayed"][1:-1:2]:
        assert len(figure.axes) == 3
        for axis in figure.axes:
            assert not axis.patches
            assert [text.get_text() for text in axis.texts] == ["No direct comparisons"]


@pytest.mark.parametrize("language", ["en", "sr", "fr", ""])
def test_chart_language_setting_validates_before_loading_cache(language: str) -> None:
    notebook_path = Path(__file__).parents[1] / "suvrey-analisys" / "live-analisys.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = re.sub(
        r'(?m)^language = .*', f"language = {language!r}",
        next(
            "".join(cell["source"]) for cell in notebook["cells"]
            if "".join(cell["source"]).startswith("n_cases_min =")
        ),
    )
    calls = []

    def prepare(**kwargs):
        calls.append(kwargs)
        return [], []

    namespace = {"prepare_live_responses": prepare}
    if language not in ("en", "sr"):
        with pytest.raises(ValueError, match='language must be "en" or "sr"'):
            exec(compile(source, "live-analisys.ipynb:settings", "exec"), namespace)
        assert calls == []
    else:
        exec(compile(source, "live-analisys.ipynb:settings", "exec"), namespace)
        assert namespace["language"] == language
        assert len(calls) == 1
        assert "language" not in calls[0]


@pytest.fixture
def localized_charts(monkeypatch, tmp_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    analysis_dir = Path(__file__).parents[1] / "suvrey-analisys"
    monkeypatch.syspath_prepend(str(analysis_dir))
    import survey_responce
    from llm_assessment_2026.survey import RANKING_CATEGORIES

    monkeypatch.setattr(survey_responce, "ANALYSIS_DIR", tmp_path / "suvrey-analisys")
    notebook = json.loads((analysis_dir / "live-analisys.ipynb").read_text(encoding="utf-8"))
    ranking_source = next(
        "".join(cell["source"]) for cell in notebook["cells"]
        if "def draw_ranking_charts(" in "".join(cell["source"])
    )
    head_to_head_source = next(
        "".join(cell["source"]) for cell in notebook["cells"]
        if "def head_to_head_dataset(" in "".join(cell["source"])
    )
    head_to_head_source = head_to_head_source.replace(
        'comparison_models = None # ("Qwen/Qwen3-14B", "Qwen/Qwen3-14B-ft")',
        'comparison_models = ("Qwen/Qwen3-14B", "Qwen/Qwen3-14B-ft")',
    )

    def run(language: str, *, empty: bool = False):
        observations = {
            category: [survey_responce.RankingObservation(
                "TC-001", 1, category_id,
                ("Qwen/Qwen3-14B", "Qwen/Qwen3-14B-ft", "gpt-5.2"),
            )]
            for category_id, category in RANKING_CATEGORIES
        } if not empty else {}
        monkeypatch.setattr(
            survey_responce, "extract_observations_by_case_type",
            lambda responses, *, skip_incomplete: {
                "total": observations, "inclusive": observations, "general": {},
            },
        )
        displayed = []
        namespace = {
            "language": language, "pd": pd, "responses": [],
            "rank_observations": survey_responce.rank_observations,
            "rank_by_category": survey_responce.rank_by_category,
            "rank_overall": survey_responce.rank_overall,
            "Markdown": str, "display": displayed.append,
        }
        exec(compile(ranking_source, "live-analisys.ipynb:rankings", "exec"), namespace)
        exec(compile(head_to_head_source, "live-analisys.ipynb:head-to-head", "exec"), namespace)
        namespace["displayed"] = displayed
        return namespace

    return run


@pytest.mark.parametrize("language", ["en", "sr"])
def test_localized_ranking_and_head_to_head_charts(
    localized_charts, language: str, tmp_path: Path,
) -> None:
    from llm_assessment_2026.survey import RANKING_CATEGORIES

    namespace = localized_charts(language)
    text = namespace["chart_text"]
    category_label = namespace["category_label"]
    source_categories = [category for _, category in RANKING_CATEGORIES]
    expected_categories = [
        "Accuracy of the information provided",
        "Alignment with the course material",
        "Suitability for the student's knowledge level and abilities",
        "Correct use of subject-specific terminology",
        "Clarity and naturalness of the Serbian language",
        "Which response would you prefer to use in practice, with possible revisions?",
    ] if language == "en" else source_categories
    assert [category_label(category) for category in source_categories] == expected_categories
    assert category_label("Custom criterion") == "Custom criterion"
    assert list(namespace["rankings_by_category"]) == source_categories

    displayed = namespace["displayed"]
    ranking_figure = displayed[0]
    assert [axis.get_title(loc="left").replace("\n", " ") for axis in ranking_figure.axes] == [
        *expected_categories, "Overall" if language == "en" else "Ukupno",
    ]
    groups = ["All", "Inclusive", "General"] if language == "en" else ["Svi", "Inkluzivni", "Opšti"]
    no_rankings = "No complete rankings yet." if language == "en" else "Još nema potpunih rangiranja."
    assert text("no_rankings") == no_rankings
    for axis in ranking_figure.axes:
        labels = [label.get_text() for label in axis.texts]
        assert all(group in labels for group in groups)
        assert no_rankings in labels
        assert any(label.endswith("%") for label in labels)
    assert displayed[1::2] == [
        f"### {category}" for category in [*expected_categories, text("overall")]
    ]
    for figure in displayed[2::2]:
        for case_type, group, axis in zip(("total", "inclusive", "general"), groups, figure.axes):
            count = 0 if case_type == "general" else (6 if figure is displayed[-1] else 1)
            comparisons = f"{count} comparisons" if language == "en" else f"Broj poređenja: {count}"
            assert axis.get_title() == f"{group} ({comparisons})"
            if count:
                suffix = f"{count} wins" if language == "en" else f"broj pobeda: {count}"
                assert axis.get_legend().get_texts()[0].get_text() == f"Qwen/Qwen3-14B: {suffix}"
            else:
                assert [label.get_text() for label in axis.texts] == [text("no_comparisons")]
    assert namespace["overall_head_to_head"].to_dict("list") == {
        "wins_total": [6, 0], "wins_inclusive": [6, 0], "wins_general": [0, 0],
    }

    zero_scores = namespace["overall_rankings"].copy()
    for case_type in ("total", "inclusive", "general"):
        zero_scores[f"score_{case_type}"] = 0
    namespace["display_ranking_charts"](zero_scores)
    assert text("no_scores") in [
        label.get_text() for label in displayed[-1].axes[0].texts
    ]
    image_path = tmp_path / f"charts-{language}.png"
    ranking_figure.savefig(image_path)
    assert namespace["plt"].imread(image_path).size > 0
    assert not namespace["plt"].get_fignums()


def test_language_switch_preserves_ranking_values(localized_charts) -> None:
    english = localized_charts("en")
    serbian = localized_charts("sr")
    pd.testing.assert_frame_equal(english["overall_rankings"], serbian["overall_rankings"])
    pd.testing.assert_frame_equal(
        english["overall_head_to_head"], serbian["overall_head_to_head"],
    )
    english["language"] = "sr"
    english["display_category_ranking_charts"](
        english["rankings_by_category"], english["overall_rankings"],
    )
    assert english["displayed"][-1].axes[-1].get_title(loc="left") == "Ukupno"


@pytest.mark.parametrize("language", ["en", "sr"])
def test_localized_empty_charts(localized_charts, language: str) -> None:
    namespace = localized_charts(language, empty=True)
    assert not namespace["CHART_OUTPUT_DIR"].exists()
    text = namespace["chart_text"]
    assert namespace["displayed"][0] == text("no_rankings")
    assert namespace["displayed"][-1] == text("no_model_rankings")
    for axis in namespace["displayed"][-2].axes:
        assert [label.get_text() for label in axis.texts] == [text("no_comparisons")]
        assert not axis.patches


@pytest.mark.parametrize("language", ["en", "sr"])
def test_ranking_svg_exports_all_seven_blocks(localized_charts, language: str, monkeypatch) -> None:
    import matplotlib as mpl
    from xml.etree import ElementTree

    monkeypatch.setitem(mpl.rcParams, "svg.fonttype", "none")
    namespace = localized_charts(language)
    output_dir = namespace["CHART_OUTPUT_DIR"]
    assert output_dir.parts[-2:] == ("eval", "analisys")
    short_names = (
        "accuracy", "course-alignment", "student-suitability", "terminology",
        "serbian-language", "practical-use", "overall",
    )
    assert {path.name for path in output_dir.iterdir()} == {
        f"ranking_{name}_{language}.svg" for name in short_names
    }
    figure = namespace["displayed"][0]
    assert figure.get_size_inches().tolist() == [8.5, 16]
    svg_group_positions = []
    svg_plot_bounds = []
    svg_title_baselines = []
    for short_name, axis in zip(short_names, figure.axes):
        path = output_dir / f"ranking_{short_name}_{language}.svg"
        root = ElementTree.parse(path).getroot()
        assert root.tag == "{http://www.w3.org/2000/svg}svg"
        assert root.attrib["width"] == "306pt"
        assert root.attrib["height"] == "288pt"
        svg_labels = {
            node.text: node for node in root.iter("{http://www.w3.org/2000/svg}text")
        }
        plot_clip = root.find(
            ".//{http://www.w3.org/2000/svg}clipPath/{http://www.w3.org/2000/svg}rect",
        )
        assert plot_clip is not None
        svg_plot_bounds.append(plot_clip.attrib)
        last_title_line = axis.get_title(loc="left").splitlines()[-1]
        title_label = svg_labels[last_title_line]
        if "y" in title_label.attrib:
            svg_title_baselines.append(float(title_label.attrib["y"]))
        else:
            translation = re.fullmatch(r"translate\(\S+ (\S+)\)", title_label.attrib["transform"])
            assert translation is not None
            svg_title_baselines.append(float(translation.group(1)))
        svg_group_positions.append([
            (
                svg_labels[namespace["chart_text"](case_type)].get("x"),
                svg_labels[namespace["chart_text"](case_type)].get("y"),
            )
            for case_type in ("total", "inclusive", "general")
        ])
        assert axis.get_title(loc="left")
        assert axis._left_title.get_fontsize() == 12
        group_labels = {
            namespace["chart_text"](key)
            for key in ("total", "inclusive", "general", "no_rankings", "no_scores")
        }
        for label in axis.texts:
            assert label.get_fontsize() == (
                11 if label.get_text() in group_labels else 10
            )
        assert [
            node.get("id") for node in root.iter()
            if node.get("id", "").startswith("axes_")
        ] == ["axes_1"]
        svg = path.read_text(encoding="utf-8")
        for title_line in axis.get_title(loc="left").splitlines():
            assert title_line in svg
        for case_type in ("total", "inclusive", "general"):
            assert namespace["chart_text"](case_type) in svg
        assert "Qwen3-14B" in svg
        assert "font-size: 12px" in svg
        assert "font-size: 11px" in svg
        assert "font-size: 10px" in svg
    assert len(figure.axes) == 7
    assert all(positions == svg_group_positions[0] for positions in svg_group_positions)
    assert all(bounds == svg_plot_bounds[0] for bounds in svg_plot_bounds)
    assert all(baseline == svg_title_baselines[0] for baseline in svg_title_baselines)
    assert len(namespace["displayed"]) == 15
    assert not namespace["plt"].get_fignums()


def test_ranking_svg_exports_keep_both_languages_and_overwrite(localized_charts) -> None:
    english = localized_charts("en")
    english_path = english["CHART_OUTPUT_DIR"] / "ranking_accuracy_en.svg"
    english_svg = english_path.read_bytes()
    serbian = localized_charts("sr")
    assert len(list(serbian["CHART_OUTPUT_DIR"].glob("*.svg"))) == 14
    assert english_path.read_bytes() == english_svg
    english_path.write_text("stale export", encoding="utf-8")
    english["display_category_ranking_charts"](
        english["rankings_by_category"], english["overall_rankings"],
    )
    assert "<svg " in english_path.read_text(encoding="utf-8")
    assert len(list(english["CHART_OUTPUT_DIR"].glob("*.svg"))) == 14


@pytest.mark.parametrize("preferred_font", ["Aptos", "Not Installed SVG Preferred Font"])
def test_first_cell_configures_svg_text_and_font_fallbacks(
    monkeypatch, caplog, preferred_font: str,
) -> None:
    import logging
    import matplotlib as mpl
    from xml.etree import ElementTree

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    analysis_dir = Path(__file__).parents[1] / "suvrey-analisys"
    monkeypatch.syspath_prepend(str(analysis_dir))
    notebook = json.loads((analysis_dir / "live-analisys.ipynb").read_text(encoding="utf-8"))
    source = "".join(next(
        cell["source"] for cell in notebook["cells"] if cell["cell_type"] == "code"
    ))
    source = source.replace('"Aptos"', repr(preferred_font))
    caplog.set_level(logging.WARNING, logger="matplotlib.font_manager")
    with mpl.rc_context():
        exec(compile(source, "live-analisys.ipynb:imports", "exec"), {})
        assert mpl.rcParams["svg.fonttype"] == "none"
        assert mpl.rcParams["font.family"] == ["sans-serif"]
        assert mpl.rcParams["font.sans-serif"] == [
            preferred_font, "Calibri", "Arial", "DejaVu Sans",
        ]
        figure = plt.figure()
        try:
            figure.text(0.1, 0.5, "SVG font test")
            output = StringIO()
            figure.savefig(output, format="svg")
        finally:
            plt.close(figure)
        root = ElementTree.fromstring(output.getvalue())
        label = root.find(".//{http://www.w3.org/2000/svg}text")
        assert label is not None
        assert label.text == "SVG font test"
        style = label.attrib["style"]
        assert (
            style.index(preferred_font) < style.index("Calibri")
            < style.index("Arial") < style.index("DejaVu Sans") < style.index("sans-serif")
        )
    assert not [
        record for record in caplog.records
        if record.name == "matplotlib.font_manager" and record.levelno >= logging.WARNING
    ]
