# Sample runs

Both were run on 13 December 2026 with `google_genai:gemini-3.5-flash-lite`, approving the search plan unchanged.
Each folder has the brief as `brief.json` and `brief.md`. Questions and answers are in the run notes.

| Folder | Request | Questions asked | Answers given |
|---|---|---|---|
| [clear-data-analyst-bangalore](clear-data-analyst-bangalore/brief.md) | `Data Analyst, Bangalore` | None: the request was clear | |
| [ambiguous-engineer-texas](ambiguous-engineer-texas/brief.md) | `Engineer, Texas` | Which kind of engineer: software, civil or mechanical? | software |
| | | Which city in Texas are you looking to hire in? | the whole state |

To reproduce:

```powershell
python -m scout.cli "Data Analyst, Bangalore" --out samples
python -m scout.cli "Engineer, Texas" --out samples
```

Results will differ: postings change every day.
