# Talent Market Scout Agent

You give it a hiring request like `Data Analyst, Bangalore` and it pulls live job postings from Adzuna and writes a
short market brief: how many jobs are open, what they pay, which skills come up most, what to call the role, and how
hard it's likely to be to hire for.

It's built with LangGraph and LangChain. If the request is vague, it stops and asks before searching, and it shows
you the search plan before running it. You can use it from the command line or from a small Streamlit web app,
which is also deployed on Streamlit Community Cloud (the link and access code are in my submission).

There are two example runs in [samples/](samples/) and a one-page write-up in [WRITEUP.md](WRITEUP.md).

## How it works

```mermaid
flowchart TD
    request([Hiring request]) --> intake
    intake -->|unclear| clarify
    clarify -->|answers| intake
    intake -->|no location| stop([Stop])
    intake -->|clear| plan_search
    plan_search -->|country not covered| stop
    plan_search --> review_plan
    review_plan -->|changes| plan_search
    review_plan -->|approved| fetch
    fetch -->|too few postings| broaden
    broaden --> fetch
    fetch -->|enough, or 2 retries used| analyse
    analyse -->|nothing relevant| stop
    analyse --> write_brief
    write_brief --> brief([Market brief])

    classDef pause fill:#fde68a,stroke:#b45309
    class clarify,review_plan pause
```

The two yellow nodes are where the graph pauses for the user.

1. `intake` reads the request with the LLM and decides whether it's specific enough to search. "Engineer, Texas"
   isn't: it could be software or civil, and the whole state or one city.
2. If not, `clarify` asks 1 to 3 questions using `interrupt()`, and the run continues with `Command(resume=...)`.
   The answers go back through `intake`, which can ask once more. After two rounds it goes with its best guess
   and says so in the brief.
3. `plan_search` picks title variants, the country and the location. `review_plan` shows the plan so you can
   approve it or ask for changes.
4. `fetch` gives the model a `search_jobs` tool and lets it run one search per title. If there are fewer than 30
   postings, `broaden` relaxes the search (match descriptions too, look further back, then search the whole
   country) and tries again, at most twice.
5. `analyse` has the model read the postings 50 at a time to drop irrelevant ones and pull out skills. Pay,
   recency, employer and skill counts are all worked out in plain Python.
6. `write_brief` gives the model a list of numbered facts and has it write the summary and insights around them.
   Each insight has to cite the facts it used, and the code sets the confidence tag, so the model never makes up
   a number or decides how sure to be.

A few important things:

- The pause nodes do nothing before `interrupt()`. LangGraph re-runs a node from the top when it resumes, so an
  LLM call placed before the pause would run twice.
- Duplicate postings are removed by a reducer on the `postings` field, not in a node.
- The search tool returns a one-line summary to the model and keeps the actual postings as an artifact, so the
  model doesn't have to read 100 job ads just to decide whether to search again.
- Confidence is a rule: High from 30 postings, Medium from 10, Low below that. Pay drops to Medium if fewer than a
  quarter of postings state it or the range is very wide. Skills never go above Medium (see the limitations).

## Setup

You need Python 3.10 or newer, a free [Adzuna API key](https://developer.adzuna.com/), and an API key for an LLM.
I used Gemini's free tier.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

On macOS or Linux, use `source .venv/bin/activate` and `cp` instead.

Then fill in `.env`. `LLM_MODEL` takes a `provider:model` string, for example
`google_genai:gemini-3.5-flash-lite` or `anthropic:claude-haiku-5-5`. Set the matching `GOOGLE_API_KEY` or
`ANTHROPIC_API_KEY`.

`LLM_FALLBACK_MODEL` is optional. If the main model keeps failing, every LLM call is retried on this one instead.
Free quotas are per model, so pointing it at a second Gemini model (I use `google_genai:gemini-3.8-flash`) gives you
a second daily quota to fall back on.

`APP_ACCESS_CODE` is only needed for the web app. Pick any code; the app asks for it before doing anything.

## Running it

```powershell
python -m scout.cli "Engineer, Texas"
```

Answer any questions it asks, then press Enter to approve the search plan or type what you'd like changed
(for example `only the last 14 days`). The brief is printed and saved to `output/` as `brief.json` and `brief.md`.
Pass `--out some-folder` to save it somewhere else.

A run takes about a minute and uses 6 to 10 LLM calls, so Gemini's free tier only covers a few runs a day.
The run notes at the end of the brief say which models were configured.

### Web app

```powershell
streamlit run app.py
```

This runs the same graph in the browser: the questions and the plan show up as forms, and the brief has download
buttons for the JSON and Markdown. It asks for the access code in `APP_ACCESS_CODE` first and stays locked if
that isn't set, so a public link can't be used to spend your API quota.

To deploy it on Streamlit Community Cloud, point a new app at this repo with `app.py` as the entry file, and paste
your `.env` values into the app's Secrets in TOML form (`ADZUNA_APP_ID = "..."` and so on). Each browser tab
gets its own thread, but runs are kept in memory, so a paused run is lost if the app restarts.

## Tests

The tests swap in a fake LLM and a fake search tool, so they don't need API keys.

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

## Code layout

| File | Contents |
|---|---|
| `scout/graph.py` | Builds the graph and the checkpointer |
| `scout/state.py` | Graph state and reducers |
| `scout/nodes.py` | Nodes and routing functions |
| `scout/prompts.py` | System prompts |
| `scout/models.py` | Pydantic models |
| `scout/tools.py` | The `search_jobs` tool |
| `scout/adzuna.py` | Adzuna client with retries |
| `scout/analysis.py` | Pay, demand and skill stats |
| `scout/brief.py` | Facts, confidence rules, Markdown output |
| `scout/cli.py` | Command-line runner |
| `app.py` | Streamlit web app |

## Limitations

- Adzuna's API only returns the first 500 or so characters of each job description, and that's often the company
  blurb. Lots of skills get missed, which is why skill findings are capped at Medium confidence.
- Pay data is thin. In Bangalore about 1 in 10 postings state a salary. In the US most salaries are Adzuna's own
  estimates, which I leave out.
- Job postings only show demand. Nothing here measures how many candidates are out there, so the hiring outlook
  is a judgement based on demand alone.
- The insights are tied to facts, but the summary isn't checked, so it can still claim more than the data shows.
- Employer names aren't merged, so "Oracle" and "Oracle Corporation" count separately.
- Pay stays in the local currency. If you ask for USD in India you get INR and a note.
- Adzuna covers 19 countries. Anywhere else, the run stops and says why.
- Paused runs live in memory, so they're lost if the CLI exits or the deployed app restarts.
- Everyone using the deployed app shares one access code and one LLM quota, so it only handles a few runs a day.
- Batches of postings are analysed one after another, not in parallel.
