# Talent Market Scout Agent: write-up

## Architecture

The agent is a LangGraph `StateGraph` with eight nodes: `intake`, `clarify`, `plan_search`, `review_plan`,
`fetch`, `broaden`, `analyse` and `write_brief`. Every routing decision is a conditional edge with a small router
function that only reads state, so the graph shows where a run can go. Besides the two required decisions, it
can stop early with a plain reason when there's no usable location, Adzuna doesn't cover the country, or nothing
relevant is left after analysis.

The state is one `TypedDict`. Most fields are replaced when a node returns them, but a few use reducers.
`clarifications`, `search_log` and `notes` append, and `postings` uses a custom reducer that merges new results and
drops duplicates by title, company and location (Adzuna reposts jobs under new ids). Because dedupe is in the
reducer, every fetch, retries included, goes through it.

The main rule I followed is that the LLM handles language and Python handles numbers. The model reads the request,
plans, picks tool calls, judges relevance, lists skills and writes the text. Counts, pay, percentiles and confidence
tags are code. In `write_brief` each insight must cite numbered facts; ones citing a missing fact are dropped, and
the tag comes from the weakest fact cited, so every number traces back to postings.

Tool calling goes through a `search_jobs` `@tool` bound to the model. It returns a one-line summary to the model and
keeps the postings as an artifact, so the model never reads 100 job ads just to decide whether to search again.
LLM calls retry three times and can fall back to a second model; if `fetch` still gets no tool calls, it builds them
from the plan and notes it.

The graph has two thin front ends: a CLI and a Streamlit web app, deployed on Streamlit Community Cloud behind an
access code.

## Human-in-the-loop

The run pauses in two places. `clarify` asks 1 to 3 questions when `intake` decides the request is too vague, and
`review_plan` shows the search plan so the user can approve it or ask for changes. Both use `interrupt()`, and a
`MemorySaver` checkpointer saves the state under the run's `thread_id`. Both front ends resume with
`Command(resume=...)` on the same thread, and the answer becomes the return value of `interrupt()`. The web app
gives each browser session its own `thread_id` and creates the graph once per server, so paused runs survive
between clicks.

LangGraph re-runs a node from its first line on resume, so the pause nodes do nothing before `interrupt()`; the LLM
call that writes the questions lives in `intake`. Answers go back through `intake`, which may ask once more. After
two rounds it uses its best guess and lists its assumptions in the brief, so vague answers can't loop forever.

## Failure modes

- Skills are the weakest part. Adzuna returns about 500 characters of each description, often the company blurb,
  so many skills never appear. I cap skill findings at Medium for this reason.
- Pay is thin. About 1 in 10 Bangalore postings state a salary, and most US salaries are Adzuna estimates, which I
  leave out. Adzuna gives no pay period, so small values are treated as hourly using per-currency limits, which
  can be wrong near the limits.
- The hiring outlook uses demand only. Postings don't show how many candidates exist, so "Competitive" is a
  judgement from volume and employer spread.
- The summary isn't checked against facts the way insights are. In the Texas sample it mentions "permanent and
  contract opportunities" without a fact behind it.
- Employer names aren't merged ("Oracle" and "Oracle Corporation" count separately), and pay isn't converted between
  currencies.
- I tested on Gemini Flash-Lite for the free tier. Its wording is generic; a stronger model would likely give better
  recommendations. Paused runs also live in memory, so closing the CLI or restarting the deployed app loses them.
- Everyone using the deployed app shares one access code and one free quota, so a few runs can use up the day.

## What's next

- Parallel batch analysis with LangGraph's `Send` API. Batches currently run one after another.
- A `Store` that remembers preferences like currency across runs, and a database checkpointer (SQLite or Postgres)
  so paused runs survive a restart of the deployed app.
- Per-user sign-in and rate limits on the web app instead of one shared access code.
- Full descriptions for a sample of postings to improve skills, and merged employer names.
- Fact-checking for the summary, and a small eval set of requests to compare models and prompts.
