# Talent Market Scout, short write-up

## Architecture

The agent is a LangGraph `StateGraph` with a typed state. It has four stages: understand the request, gather ads, analyse them, write the brief. Each routing decision is a small function in `graph.py`, so the flow can be read in one file.

The main idea is a split of work. **The LLM reads and writes, and plain Python counts.** The model extracts skills and pay from each ad, but medians, shares, confidence tags and the outlook come from code. The model then phrases facts that are already computed. If it uses a number that is not in the facts, the draft goes back once, and after that the sentence is replaced with the fact itself.

Searching is a small loop. The model picks the next search through a bound tool and sees a three line summary, while the full ads stay in the tool message as an artifact. That keeps the prompt short. Ads are analysed in parallel batches of 15 with `Send`.

Real data changed the design. Adzuna cuts every ad at 500 characters, and those extracts showed SQL in 6 of 62 data analyst ads. Its search covers the full text and found 48 of 63, so a separate node now checks skills that way. A manual look at three of the extra ads found SQL in all three. Adzuna also adds its own salary estimates, which were 38 of the first 50 engineering ads in Texas. Those are not counted as stated pay.

## Human in the loop

The graph pauses in `ask_user` when a request is unclear, and in `review_plan` when the user wants to approve the search. Both call `interrupt()` and continue with `Command(resume=...)` on the same thread through a checkpointer.

LangGraph runs a paused node again from the top when it resumes. The questions are therefore written one node earlier, and the pausing node does nothing else, so resuming never repeats an LLM call. A vague answer does not start a second round of questions. The agent picks the most common reading and lists it under assumptions.

## Failure modes

- **The outlook is only half the picture.** Ads show demand but not how many candidates exist. My rules are a reasonable guess, and I have not tested them against real hiring times.
- **The number check is literal.** It catches invented numbers, but not a correct number with a wrong explanation.
- **Skill counts are keyword counts.** "Excel" also matches "excel in a team". Longer names are searched as exact phrases, which misses some ads.
- **Some duplicates survive.** Copies with another employer name are caught by their text, but an agency that rewrites the ad is counted as a second job.
- **Unusual titles are missed.** An ad called "SDE II" is not found by a search for Software Engineer unless the plan includes it.
- **The free Groq plan is tight.** Testing used up the daily limit of two models. The agent spreads work over three models and waits when it has to, but a busy day still ends with an error message.

## What's next

1. Compare the outlook with real time to fill data and adjust the rules.
2. Label a small set of ads by hand to measure skill and relevance accuracy.
3. Add a second jobs source, since one source can be thin in some countries.
4. Save paused runs in a database so they survive a restart.
