# Talent Market Scout

An AI agent that turns a hiring request such as "Data Analyst, Bangalore" into a short market brief. It asks when something is unclear, gathers real job ads, and reports how many jobs are open, what they pay, which skills employers want and how hard the role will be to fill.

It is built with LangGraph and LangChain, uses open models on Groq, and gets its job ads from the Adzuna API.

**Live app:** https://ujjwal-talent-market-scout.streamlit.app (it asks for a passcode, because it runs on free API limits)

You can read two finished briefs in [samples](samples) and the reasoning behind the design in [WRITEUP.md](WRITEUP.md).

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs the right Python version, and two free API keys.

1. Clone the repo and install the packages.

   ```bash
   git clone https://github.com/Ujjwal5705/talent-market-scout.git
   cd talent-market-scout
   uv sync
   ```

2. Get a key from [Groq](https://console.groq.com/keys) and an app id and key from [Adzuna](https://developer.adzuna.com/signup).

3. Copy the example file and paste your keys into it. Git ignores `.env`, and keys in it win over keys already set in your shell.

   ```bash
   cp .env.example .env
   ```

## Run it

In the terminal:

```bash
uv run scout "Data Analyst, Bangalore"
uv run scout "Engineer, Texas"                          # asks questions first
uv run scout "Nurse, Leeds" --review-plan               # lets you edit the search plan
uv run scout "Data Analyst, Pune, show pay in USD"      # USD is remembered next time
```

The brief is printed and saved as JSON and Markdown in `runs/`.

In the browser:

```bash
uv run streamlit run app.py
```

Set `APP_PASSCODE` in `.env` to put a passcode in front of the web app.

A run takes between half a minute and two minutes. The slower ones are waiting for the token limits of the free Groq plan.

Tests use stand ins for both APIs, so they need no keys:

```bash
uv run pytest
```

## How it works

```mermaid
flowchart TD
    start([Hiring request]) --> load[load_preferences]
    load --> check[check_request]
    check -->|unclear| ask[/ask_user, pause/]
    ask --> merge[merge_answers]
    merge --> plan[plan_search]
    check -->|clear| plan
    plan -->|review is on| review[/review_plan, pause/]
    review --> agent[search_agent]
    plan -->|review is off| agent
    agent -->|tool call| tools[run_tools]
    tools -->|titles left| agent
    tools -->|target met or no titles left| collect[collect]
    collect -->|fewer than 30 ads, at most 2 retries| broaden[broaden]
    broaden --> agent
    collect -->|one branch per 15 ads| batch[analyse_batch]
    collect -->|no ads at all| skills
    collect -->|every search failed| stop([Stop with a reason])
    batch --> skills[check_skills]
    skills --> stats[compute_stats]
    stats --> brief[write_brief]
    brief --> save[save_preferences]
    save --> done([Market brief])
```

The LLM reads, asks, searches and writes. It never counts. Every number is computed in `stats.py` from a list of postings, and a sentence with a number that is not in those results is sent back and then replaced.

### State

| Field | What it holds |
|---|---|
| `raw_request` | What the user typed |
| `preferences` | Remembered settings of this user, such as currency |
| `request` | Role, location, country, seniority, work mode and currency |
| `questions` | What to ask. Empty means the request is clear |
| `answers` | Each question with the user's answer |
| `plan` | Titles, location, date range, target, and wider options for a retry |
| `messages` | The tool calling conversation, which is also the log of every search |
| `postings` | Unique ads with a matching title |
| `retries` | How often the search was widened |
| `analysed` | Skills, pay text and relevance per ad. Parallel batches add to it |
| `skill_counts`, `skill_postings` | Skill counts from the full ad text, and the ads behind them |
| `stats` | All computed facts, the salary band and the outlook |
| `brief` | The final result |
| `assumptions`, `warnings` | Everything the reader should know about the run |

### Confidence tags

| Tag | Ads behind the finding | Why |
|---|---|---|
| High | 40 or more | A percentage is accurate to about 15 points either way |
| Medium | 10 to 39 | Accurate to about 30 points at the low end |
| Low | Under 10 | One ad can change the story |

A tag drops one level when the search had to be widened, and one more when the middle 50% of pay is wider than half of the median.

### Hiring outlook

Fixed rules pick the label, so the same data always gives the same answer. The LLM only explains it. There is one point for each of these:

- 40 or more employers are hiring, or there are 300 or more live ads
- 35% or more of the ads from the last 30 days are older than 14 days
- The search had to be widened to find enough ads

No points means Favourable, one means Competitive, and two or more mean Hard to fill. When fewer than 5 ads exist even after widening, the role counts as Hard to fill.

## Project layout

```
app.py                  web app
src/scout/
  graph.py              nodes, edges and every routing decision
  state.py              the typed state
  schemas.py            Pydantic models for LLM output and for the brief
  prompts.py            all prompts
  nodes/                one file per stage of the graph
  tools.py              the jobs API as a LangChain tool
  adzuna.py             API client with retries and timeouts
  llm.py                Groq models, token limits, retries and fallback
  stats.py              counts, confidence tags and outlook
  salary.py             hourly, monthly and "LPA" pay to yearly pay
  skills.py             merging of skill names such as Postgres and PostgreSQL
tests/                  offline tests
samples/                two real runs
```

## Known limitations

- **Daily limit.** The free Groq plan allows 200,000 tokens a day for each model, which is enough for about 10 runs. After that the agent says how long to wait.
- **Skills come from a keyword search.** Adzuna returns only the first 500 characters of an ad but searches all of it, so the agent asks it how many ads mention each skill. "Excel" also matches "excel in a team". Skills are counted among ads with the most common title, not across every title variant.
- **Demand only.** Job ads do not show how many candidates exist, so the outlook is an estimate.
- **Pay is often missing.** Only about 1 in 12 data analyst ads in Bangalore state it. Salaries that Adzuna estimated itself are not counted.
- **Pay periods can be guessed.** Adzuna gives a number without a period. The agent picks the one that makes a believable yearly salary and drops the rest.
- **Remote is a keyword.** Adzuna has no remote filter, so the agent looks for the word in the ad. Hybrid and onsite cannot be filtered.
- **19 countries.** The agent asks for another country when Adzuna does not cover the one requested.
- **Paused runs live in memory.** They are lost when the app restarts. Preferences are saved on disk.

## Credits

Job data comes from [The Adzuna API](https://www.adzuna.com) and exchange rates from [Frankfurter](https://frankfurter.dev). AI coding tools were used to help build this project.
