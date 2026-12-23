# LLM Comparative Assessment 2026

Working repository for the 2026 round of comparative assessment of LLM responses to
educational prompts.

It holds the material specific to this round — test case definitions, generated
answers, judge results, and the survey definition together with its collected
responses and analysis. Surveys are normally tailored to a particular assessment, so
the survey definition used here is maintained in this repository rather than in the
shared tooling.

Reusable tooling is kept separately in the `AI-Assistant-LLM-Compare` repository,
which provides the general-purpose `plcmp` CLI. This repository adds the `llmcmp`
CLI for validation, survey generation, and survey testing that are specific to the
2026 assessment design.

## How this repo relates to AI-Assistant-LLM-Compare

| Repository | Role |
| --- | --- |
| `AI-Assistant-LLM-Compare` | Reusable tooling: CLI, prompts, judging, survey generation |
| `LLM-Comparative-Assessment-2026` (this repo) | Test cases, survey definition, responses, and results for the 2026 assessment round |

The shared package is consumed as an editable dependency from the sibling checkout
`../AI-Assistant-LLM-Compare`. This repository is itself a Python package under
[`src/llm_assessment_2026`](src/llm_assessment_2026).

## Assessment tools

| Tool | Purpose | Owner |
| --- | --- | --- |
| `llmcmp check_cases` | Validate this round's YAML cases and reject duplicate case keys | This repository |
| `plcmp prepare` | Fetch lesson context and create cases with system messages | Shared tooling |
| `plcmp inference` | Generate model responses and their HTML/JSON metadata | Shared tooling |
| `plcmp judge_compare` | Compare two sets of responses with a third model as judge | Shared tooling |
| `plcmp human_eval` | Create a blind pairwise annotation file and side-by-side viewer | Shared tooling |
| `plcmp calibrate` | Compare the fine-tuning pointwise scorer with blind human preference | Shared tooling |
| `llmcmp survey` | Build this round's balanced three-model SurveyJS survey | This repository |
| `survey-preview` | Serve a generated survey in a temporary local Simple Survey instance | Simple Survey dependency |
| `llmcmp test_survey` | Submit synthetic responses through Chromium and verify the API result | This repository |
| `suvrey-analisys/*.py` | Calculate Plackett-Luce, Borda, case- and case-group-stratified Borda rankings, and response-size summaries | This repository |

The shared CLI also has a generic `plcmp survey` command. Do not use it for the 2026
round: `llmcmp survey` implements this assessment's triplet assignment, presentation,
and six-criterion ranking design.

## Setup

Requirements:

- Python 3.13 (the package currently requires `>=3.13,<3.14`).
- [`uv`](https://docs.astral.sh/uv/) for dependency and environment management.
- A sibling checkout of `AI-Assistant-LLM-Compare` at
  `../AI-Assistant-LLM-Compare`.
- Access to the configured PLCT AI context and model providers.

Synchronize the project environment from this repository:

```bash
uv sync
```

Run every project command through `uv run`; no separate virtual-environment
activation is required.

### Configuration

| Environment variable | Used by | Default / requirement |
| --- | --- | --- |
| `OPENAI_API_KEY` | OpenAI inference, judging, and calibration | Required when the selected model/scorer uses OpenAI |
| `VLLM_URL` | Local or self-hosted model inference | `http://localhost:8000/v1` |
| `PLCT_AI_CTX_URL` | Lesson-context retrieval during `prepare` | Hosted PLCT AI context URL from the shared package |
| `AI_ASSISTANT_FINE_TUNING_PATH` | `plcmp calibrate` | Sibling `../AI-Assistant-Fine-Tuning` checkout |
| `SIMPLE_SURVEY_ADMIN_TOKEN` | `llmcmp test_survey` | Required; printed when `survey-preview` starts |

For example, in PowerShell, read secrets interactively so their values are not part
of the command history:

```powershell
$env:OPENAI_API_KEY = Read-Host "OpenAI API key"
$env:VLLM_URL = "http://localhost:8000/v1"
```

## End-to-end workflow

### 1. Validate the cases

[`eval/test-cases.yml`](eval/test-cases.yml) is the source definition for this
assessment round. Validate its schema and case-key uniqueness before generating
anything:

```bash
uv run llmcmp check_cases -c eval/test-cases.yml
```

The current file contains 55 cases across 7 courses.

### 2. Prepare lesson context

Enrich each case with the lesson-derived system message:

```bash
uv run plcmp prepare -c eval/test-cases.yml
```

This writes `eval/output/test-cases-sysmsg.json`. Re-run preparation when a case,
lesson source, or context-generation behavior changes.

### 3. Generate model responses

Run inference once for every model included in the comparison. Pass the prepared
file explicitly so the data dependency is visible:

```bash
uv run plcmp inference -c eval/output/test-cases-sysmsg.json -m Qwen/Qwen3-14B
uv run plcmp inference -c eval/output/test-cases-sysmsg.json -m Qwen/Qwen3-14B-ft
uv run plcmp inference -c eval/output/test-cases-sysmsg.json -m Qwen/Qwen3-32B
uv run plcmp inference -c eval/output/test-cases-sysmsg.json -m gpt-5.2
uv run plcmp inference -c eval/output/test-cases-sysmsg.json -m nvidia/Llama-3.3-70B-Instruct-FP8
```

`Qwen/Qwen3-14B-ft` is the `tasks-bestof` LoRA adapter from
[AI-Assistant-Fine-Tuning](https://github.com/Petlja/AI-Assistant-Fine-Tuning)
on top of `Qwen/Qwen3-14B`, served by vLLM under that name:

```bash
vllm serve Qwen/Qwen3-14B --enable-lora \
  --lora-modules Qwen/Qwen3-14B-ft=./finetune-output/tasks-bestof \
  --max-loras 1 --max-lora-rank 16 --max-model-len 40960 --reasoning-parser qwen3
```

PLCT-Server's model registry has no entry for `Qwen/Qwen3-14B-ft`. Add one with
provider `VLLM` before running inference.

For each case, model, and take, inference writes a response triplet beside the
prepared file:

- `<case>_<take>_<model>.txt`: raw model response.
- `<case>_<take>_<model>.html`: rendered response used by viewers and surveys.
- `<case>_<take>_<model>.json`: model, prompt, activity, take, and temperature metadata.

Model names are made filesystem-safe in these names. Use `--take N` and
`--temperature VALUE` to generate repeated samples. The survey uses take 1 only;
additional takes support pairwise stability, judge, and calibration experiments.

### 4. Run automated judge comparison (optional)

Compare two already-generated response sets with a third model:

```bash
uv run plcmp judge_compare -c eval/output/test-cases-sysmsg.json --model-a Qwen/Qwen3-14B --model-b Qwen/Qwen3-32B --judge-model gpt-5.2
```

The judge evaluates every pair twice with the A/B order swapped. A disagreement
after restoring canonical order is reported as `Inconsistent`, exposing position
bias instead of silently converting it to a tie. The command writes per-case HTML
and JSON, a text summary, and `judge_results_*.yml` under `eval/output/`.

Use `--model-a-take` and `--model-b-take` to compare repeated samples. Use
`--cases-b` when the two sides were prepared with different system messages and the
experiment is testing prompt/context changes rather than models.

### 5. Collect blind pairwise human preferences (optional)

For judge-versus-human alignment, generate a blind annotation set from the same two
response collections:

```bash
uv run plcmp human_eval -c eval/output/test-cases-sysmsg.json --model-a Qwen/Qwen3-14B --model-b Qwen/Qwen3-32B --model-a-take 1 --model-b-take 1
```

The command writes a pair-specific directory under `eval/output/human_eval/` with:

- `human_feedback.yml`: blind `A`, `B`, or `Tie` fields for annotators.
- `index.html`: self-contained side-by-side reading aid.
- `assignment.yml`: answer key mapping displayed sides to models; do not give it to annotators.

The side assignment is deterministic for a given `--seed`. Re-running preserves
existing annotations; `--force` intentionally discards them.

To check whether the pointwise scorer used by the fine-tuning pipeline agrees with
human preference on the same pair, run:

```bash
uv run plcmp calibrate -c eval/output/test-cases-sysmsg.json --model-a Qwen/Qwen3-14B --model-b Qwen/Qwen3-32B --model-a-take 1 --model-b-take 1 --scorer v1-baseline --tie-band 5
```

Calibration requires the sibling `AI-Assistant-Fine-Tuning` repository, or an
explicit `AI_ASSISTANT_FINE_TUNING_PATH`. It adds scorer results, improved answers,
and a disk cache under `eval/output/calibrate/`. It does not calculate agreement;
compare `eval_answers.yml` with the completed `human_feedback.yml` separately.

### 6. Generate the 2026 triplet survey

After all take-1 inference files are present, generate the SurveyJS definition:

```bash
uv run llmcmp survey --survey-file eval/output/survey.json
```

The generator requires the same complete model set for every case and at least
three models. It ignores inference takes greater than 1 and rejects incomplete or
duplicate response sets.

For $n$ models, it constructs all $\binom{n}{3}$ model triplets and creates one
participant group per triplet. The triplet is rotated across cases, and model column
positions are deterministically counterbalanced. Five models therefore produce 10
groups. Each visible page presents three responses and asks for the best and worst
model under six criteria; the remaining model receives the middle rank.

Configure every Simple Survey participant with a numeric `group` variable in the
generated range. For example:

```json
{
  "variables": {
    "group": 1
  }
}
```

SurveyJS uses this variable to show only that participant's assigned pages. Missing,
string-valued, or out-of-range groups do not select the intended page set.

### 7. Preview and test participant flows

Start a temporary Simple Survey instance in one terminal:

```bash
uv run survey-preview eval/output/survey.json
```

The default URL is `http://127.0.0.1:5000`; use `--port` if it is occupied. The
launcher prints participant information and an admin token.

Install Chromium once, then exercise the survey from another PowerShell terminal:

```powershell
uv run playwright install chromium
$env:SIMPLE_SURVEY_ADMIN_TOKEN = Read-Host "Simple Survey admin token"
uv run llmcmp test_survey --seed 42
```

By default, `test_survey` fetches participants from the API, ignores participants
without a `group`, and tests the first participant for every distinct group. Pass
`--group 1` to create, test, and delete one temporary participant instead. Useful
diagnostic options include `--headed`, `--base-url`, `--timeout`, `--output-file`,
and `--responses-output-file`.

The synthetic heuristic ranks the longest rendered response best and the shortest
worst, using the seed only for exact length ties and comments. Chromium submits the
answers, and the command then fetches `/api/responses` to verify each tested
participant. It writes:

- `eval/output/survey-test.json`: generated answers, response sizes, and verification metadata.
- `eval/output/survey-test-responces.json`: literal API response, including participant tokens.

The `responces` spelling is retained because it is the command's current default.
Treat that file as sensitive. Synthetic responses validate the delivery and analysis
pipeline only; never include them in human assessment results.

For real data collection, deploy or import the generated survey into the managed
Simple Survey instance, create participants across all generated groups, and retain
the participant-to-group assignment with the response export.

### 8. Analyze collected responses

Analysis lives in [`suvrey-analisys/`](suvrey-analisys/) as notebook-style Python
scripts using `# %%` cells. Open
[`basic-analisys.py`](suvrey-analisys/basic-analisys.py) in VS Code, select the
actual response export and survey definition in its setup cell, and run the cells
interactively. The supporting
[`survey_responce.py`](suvrey-analisys/survey_responce.py) module:

- reconstructs best-middle-worst rankings from each triplet response;
- calculates per-criterion and overall Borda, stratified Borda, or Plackett-Luce scores; and
- summarizes average raw response size by model.

The default setup reads the synthetic files under `eval/output`; change it before
analyzing human responses. Keep synthetic and human exports separate.

To rank responses while they are being collected, run
[`live-analisys.ipynb`](suvrey-analisys/live-analisys.ipynb) instead. Its optional
refresh cell fetches `/api/responses`, `/api/participants/`, and
`/api/participant-questions` from a running Simple Survey instance and saves
`api-data-responses.json`, `api-data-participants.json`, and `api-data-participant-questions.json` in
`eval/final-assesment/`, replacing the previous fixed-name files.
Set `refresh_data = True` and run that cell once to populate or refresh the data.
For recalculation, skip the refresh cell or set `refresh_data = False` (the default,
also safe for Run All). All subsequent analysis, timeline, and activity cells read
these JSON files; they do not call the API or write response archives. Missing
cache files raise an error asking you to refresh; there is no automatic API fallback.
API connection settings are needed only when refreshing.
The analysis includes draft responses
but skips criteria where best or worst is not yet selected, and reads the survey
definition from `eval/output/survey.json`.
Set `language = "en"` (English) or `language = "sr"` (Serbian Latin) in the
response-filter configuration cell, then rerun the ranking and head-to-head cells.
The setting translates chart category titles, Overall and case-type labels,
head-to-head comparison and win counts, and empty-data messages. Model names,
underlying dataset keys, scores, and counts remain unchanged; participant tables
and static notebook headings are not translated. The six survey criteria have
English translations; other category titles retain their original text.
The ranking cell also saves one SVG for each category's All/Inclusive/General
block and one for Overall to `eval/analisys/`, without changing the combined
notebook display. Filenames are `ranking_<short-name>_<language>.svg`, using
`accuracy`, `course-alignment`, `student-suitability`, `terminology`,
`serbian-language`, `practical-use`, and `overall`. Rerunning replaces the files
for the selected language and keeps the other language's files. The export
folder is ignored by Git; no files are written when there are no complete rankings.
The first code cell keeps SVG labels as text and sets the chart font preference
to Aptos, then Calibri, Arial, DejaVu Sans, and the renderer's sans-serif fallback.
The preferences are configured as sans-serif alternatives so missing preferred
fonts do not produce repeated font-family warnings. Actual font selection depends
on installed fonts and the application rendering the SVG.
Ranking charts use 12 pt titles, 11 pt case-type labels and empty-data messages,
and 10 pt model names and percentages, in both the notebook and SVG exports.
Individual SVGs share the same plot-area position and dimensions, reserving space
for the tallest wrapped title so their bars and labels align when placed side by
side. The combined notebook layout is unchanged.
Set `ranking_method` in the ranking cell to `"borda"` (the unchanged default),
`"plackett_luce"`, `"borda_stratified_case_group"`, or `"borda_stratified_case"`. All four methods support the category,
Overall, Total, Inclusive, and General views.

Borda assigns 5/3/1 points to best/middle/worst and averages per model appearance.
Stratified Borda offers two stratifications:

- `"borda_stratified_case_group"` uses case-group pairs, keyed by `f"{case_key}-{group}"`.
- `"borda_stratified_case"` uses `case_key` alone, pooling groups within each case.

Both first average each model's points within a stratum, then average its stratum
means equally. For example, 20 answers averaging 5 points in one stratum and
2 answers averaging 1 in another yield
3.0 stratified points, rather than ordinary Borda's 102/22.
Unanswered strata and strata not containing a model are excluded from that model's
denominator. `answer_count` still counts individual valid rankings;
`stratum_count`, returned only by stratified Borda, counts contributing strata:
case-group pairs or cases, depending on the method.
Per-category rankings pool only that category's answers. Overall pools all
categories within each stratum before averaging stratum means, rather than
averaging category scores. Each valid ranking has equal weight within a stratum, so
categories with more valid answers contribute more to that stratum's mean.
This gives each observed stratum equal weight per model, but does not balance
opponent combinations or adjust for opponent strength.

For Python callers, `extract_observations_by_category` and
`extract_observations_by_case_type` return immutable `RankingObservation` records
with `case_key`, integer `group`, `category_id`, and `triplet` fields.
For example, `TC-006__0__group-10__ranking` gives `case_key="TC-006"` and `group=10`.
The internal variant is always `0` in this survey and is not stored; extraction
rejects names with other variants or an invalid format.
Pass these records to `rank_borda_stratified_case_group` (case-group) or
`rank_borda_stratified_case` (case-only), or use
`rank_observations(observations, method=...)` with any of the four methods.
Both stratified rankers delegate to `_rank_borda_stratified(observations, stratum_key)`,
whose callback constructs a string key for each observation.
`rank_by_category` and `rank_overall` accept either observations with a matching
ranker or the original triplets. Existing triplet extraction functions, rankers,
and convenience functions remain supported;
`rank_llms_by_category_borda_stratified_case_group` and
`rank_llms_by_category_borda_stratified_case` provide response-level shortcuts.
The notebook's head-to-head section continues counting individual triplets,
independently of the selected ranking method.

Each fetch saves the complete, unfiltered `/api/responses` JSON to
`eval/final-assesment/responce-YY-MM-DD-hh-mm.json`, using local time and a
24-hour clock. Fetches in the same minute overwrite that minute's file. The folder
is ignored by Git; both these snapshots and the fixed-name cache files include
sensitive participant data. Refreshing keeps the raw archive behavior unchanged;
recalculating from the cache neither creates nor overwrites an archive.
Live analysis also includes participants whose labels match `^p\d{2}` but who
have no response, identified by participant token. Their analysis records have
status `not-started`, empty answers, and no saved timestamp or last page; these
missing values are displayed as blank cells in the participant table. These
records are not added to raw snapshots. They are excluded when
`min_completed_cases` is greater than zero.
The **Responses by group** table follows the participant table and summarizes
the filtered participants per group: no cases completed, at least one case
completed, all cases completed, submission statuses, and total completed cases
and rankings. `all_cases_completed` requires every case assigned to that group
within the selected case-position range and courses to be completed, regardless
of submission status. Groups with no selected cases have zero participants
counted as completing all cases. Participants without a group appear in a
separate row with a blank group.
Set `n_cases` in the fetch cell (initially `10`) to analyze only the first N case
pages in each participant group's survey order. All matching participants remain
included; progress counts and rankings use only answers from those pages.
The `last_page` column remains the actual page recorded by the API, not a capped
analysis count.
Category rankings and Overall use side-by-side Total, Inclusive, and General
horizontal bar charts in one figure per category, with a shared model-color legend
below the three panels. Each panel is ordered by rank with the highest-ranked model
at the top; models are identified in the legend rather than repeated beside bars.
Bars show scores rounded to three decimals, without rank numbers or score-axis labels.
Answer and stratum counts are not shown; the underlying ranking datasets retain
answer counts, stratum counts when applicable, and original score precision.
The three panels in each figure share a zero-based score scale ending 15% above
that figure's largest score, leaving room for labels without excessive empty space.
Model colors are shared with the head-to-head charts: GPT is teal, base Qwen
models are purple (darker for 32B), fine-tuned Qwen is orange, and Llama is blue.
Additional model names receive deterministic colors from Matplotlib's `tab20` palette.
The question timeline section fetches `/api/participant-questions` and displays a
chronological question timeline for `timeline_participant` (initially `"p07"`).
Timestamps show the first recorded appearance of each question in saved answers
in UTC, not completion times. The timeline is not restricted by `n_cases`.
The time and activity table uses consecutive first-appearance timestamps of
`__ranking` questions for each participant labelled `^p\d{2}`, independently of
response-analysis filters. It reports the mean of gaps strictly under
20 minutes, counts breaks from 20 minutes to under 3 hours and breaks of 3 hours
or more, and counts activity days with any question activity except `TC-001`.
Each activity day runs from 04:00 to just before 04:00 the following morning
in Europe/Belgrade local time, including across daylight-saving changes.
`TC-001` is still included in the ranking-time calculation.
The first ranking has no preceding interval; these estimates do not measure
completion time. Participants without qualifying gaps have a blank mean.
The head-to-head section compares two configurable models (initially `Qwen/Qwen3-14B`
and `Qwen/Qwen3-32B`) by head-to-head win counts. Only complete criterion rankings
containing both models in the same triplet count; whichever is ranked higher wins.
It shows Total, Inclusive, and General pie charts side by side for each category and
Overall, with percentages and win counts, using the same filtered responses as the
ranking section. Slices and legends are ordered by wins from highest to lowest
(ties keep the configured model order), with consistent colors per model.
Overall pools
comparisons across categories, so a triplet can contribute once per answered
criterion. Groups with no direct comparisons show a message instead of a pie.
The charts use Matplotlib, included in the development dependencies.

The **Human head-to-head wins by LLM judge verdict** section then compares
`Qwen/Qwen3-14B` with `Qwen/Qwen3-14B-ft` separately for cases classified as
`base`, `ft`, and `tie` by the judge. Set `judge_csv_path` in that cell; it defaults
to `eval/output/judge-eval_gpt-5.4-v2_qwen3-14b-vs-ft.csv`. Only `case_key` and
the final `verdict` are used, not scores or position-specific verdicts.
The cell retains the ranking section's response and case filters and shows
per-criterion and pooled Overall human win counts in three side-by-side panels.
A judge `tie` is a case subset, not a human tied ranking. The summary reports
classified case counts, cases with filtered rankings, and cases with direct
comparisons; `judge_cases` retains the case-to-verdict classification.
Duplicate cases, invalid verdicts, and filtered cases without a judge verdict
raise errors instead of being silently excluded. Run the preceding ranking and
head-to-head cells first; this report works with `comparison_models = None`.
Keep the source CSV available locally: generated `eval/output/` data is not
committed.

Put the connection settings in `suvrey-analisys/live-analisys-config.json`, which is
ignored by Git:

```json
{
  "base_url": "http://127.0.0.1:5000",
  "admin_token": "<Simple Survey admin token>"
}
```

## Artifact lifecycle

| Path | Contents | Handling |
| --- | --- | --- |
| `eval/test-cases.yml` | Round-specific source cases | Tracked source data |
| `eval/output/test-cases-sysmsg.json` | Prepared cases with lesson context | Generated; reproducible |
| `eval/output/*_<take>_<model>.{txt,html,json}` | Inference responses and metadata | Generated; input to later stages |
| `eval/output/judge_results_*.yml` and judge HTML/JSON | Automated comparison evidence | Generated experiment output |
| `eval/output/human_eval/` | Blind pairwise annotation packages | Generated; completed feedback may be retained as evidence |
| `eval/output/calibrate/` | Pointwise scorer calibration packages and cache | Generated experiment output |
| `eval/output/survey.json` | 2026 SurveyJS definition | Generated from take-1 inference |
| `eval/output/survey-test*.json` | Synthetic flow-test evidence | Generated; not human results |

The entire `eval/output/` directory is ignored by Git. Do not assume that an
assessment artifact there is part of the permanent record. Before archiving final
human results, place the selected export and enough provenance to reproduce it in a
deliberately tracked location agreed for the assessment; never commit participant
tokens or other secrets.

## Development checks

After changing cases or round-specific tooling, run:

```bash
uv run llmcmp check_cases -c eval/test-cases.yml
uv run pytest
```

Use CLI help for the authoritative option list:

```bash
uv run llmcmp --help
uv run llmcmp test_survey --help
uv run plcmp --help
uv run plcmp judge_compare --help
```

## Documentation

Deeper project documentation lives in [`docs/`](docs/). Start with the
[codebase overview](docs/overview.md). AI assistants should also read
[`AGENTS.md`](AGENTS.md).

## Status

`eval/test-cases.yml` contains 55 assessment cases across 7 courses, with generated
responses available for five models. The survey pipeline has been validated with
synthetic responses; human evaluation results are still pending.
