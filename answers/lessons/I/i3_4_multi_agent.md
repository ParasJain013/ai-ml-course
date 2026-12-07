# Answer key: I3.4 Multi-agent patterns and orchestration

Lesson: [`lessons/I/i3_4_multi_agent.md`](../../../lessons/I/i3_4_multi_agent.md)

## Exercise 1 (by hand)

**Solution:**

(a) $W = 4$ workers.

| | Latency | Tokens | Cost at \$1.00 per million |
|---|---|---|---|
| Single call | 3.5 s | 2,000 | \$0.002000 |
| Orchestrator, workers in sequence | $0.8 + 4 \times 2.5 + 1.5 = 12.3$ s | $250 + 4 \times 1{,}100 + 1{,}000 = 5{,}650$ | \$0.005650 |
| Orchestrator, workers in parallel | $0.8 + \max(2.5, \ldots) + 1.5 = 4.8$ s | 5,650 | \$0.005650 |

Token ratio $5{,}650 / 2{,}000 = 2.825$. Running the workers in parallel cuts latency from 12.3 s to 4.8 s and saves
no tokens at all; even in parallel the orchestrator is 1.3 s slower than the single call, because decompose and merge
run one after the other, around the workers.

(b) Six steps (decompose, four workers, merge), all of which must be right:
$0.93^6$: $0.93^2 = 0.8649$, $0.93^3 = 0.8649 \times 0.93 = 0.80436$, $0.93^6 = 0.80436^2 = 0.6470$. The single
call ties if it is right with probability 0.6470. If the single call does better than 65%, the split loses unless
each step is more reliable than 0.93, which is the whole argument for a split: easier sub-tasks, higher $s$.

(c) Round $r$ runs only if every earlier critic rejected, so with $1 - q = 0.6$ round 1 runs with probability 1,
round 2 with 0.6, round 3 with $0.6^2 = 0.36$. Each round that runs costs a critic call (250) and, with probability
0.6, a revision (900): $250 + 0.6 \times 900 = 790$ tokens expected per round.

$$\mathbb{E}[\text{extra}] = 790 \times (1 + 0.6 + 0.36) = 790 \times 1.96 = 1{,}548.4 \text{ tokens}.$$

Term by term: $250 + 0.6 \times (900 + 250) + 0.36 \times (900 + 250) + 0.216 \times 900 = 250 + 690 + 414 + 194.4
= 1{,}548.4$. The worst case (the critic never accepts) is $3 \times (250 + 900) = 3{,}450$.

Under the exercise's rules a rejection in round 3 is still followed by a revision (there is just no critic after
it). If you assumed instead that round 3's rejection ends the loop with no revision, the last term goes and you get
$1{,}548.4 - 194.4 = 1{,}354$; that is fine if you said so. Either way the expected cost is a geometric sum with ratio
$1 - q$, capped at $R$ terms.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) 12.3 s and 4.8 s, with the single call's 3.5 s still faster | 2 |
| (a) 5,650 tokens, ratio 2.825, costs \$0.00565 and \$0.002 | 2 |
| (b) $0.93^6 = 0.6470$, and the tie point stated | 2 |
| (c) round probabilities 1, 0.6, 0.36 | 2 |
| (c) expected extra 1,548 tokens (or a consistent answer for a stated other reading), worst case 3,450 | 2 |

**Likely mistakes:**
- Computing parallel latency as the average of the workers, or as one worker without decompose and merge.
- Believing parallelism saves tokens. Every worker's prompt and answer is still paid for.
- In (b), using five steps (forgetting decompose or merge) or adding the error rates ($6 \times 0.07 = 0.42$, so
  0.58). Independent steps multiply.
- In (c), multiplying every round by the full critic-plus-revision cost unconditionally (3,450), or forgetting that
  round 1's critic always runs.

## Exercise 2 (code)

**Solution:** [`i3_4_multi_agent_ex2.py`](i3_4_multi_agent_ex2.py). It copies the lab's data, retrieval, backend,
single agent and orchestrator, and adds:

- **`copy_check(answer, passages, n=12)`**: lower-case both, split into words, and flag the answer if any run of 12
  consecutive answer words also appears as a run in a retrieved passage (a set of 12-word tuples per passage, then a
  set intersection). Coverage is reported twice: as computed, and with flagged answers scored 0, which is what a
  grader that refuses pasted text would give.
- **`fixed_parts(q)`**: a regex for "Compare X and Y" and "Compare X with Y" that returns `["What is X?", "What is
  Y?"]`; a one-word X borrows Y's tail, so "stored and virtual generated columns" becomes "stored generated columns"
  and "virtual generated columns". It returns `None` when the pattern does not match, and only then does the
  orchestrator fall back to the model's decomposition.
- **The run**: the four default questions through the single agent, the original orchestrator and the fixed one. It
  reads the lab's cassette for the calls they share and records its own new calls in
  `data/llm_cassettes/i3_4_ex2_local.jsonl`.

Real output (from `uv run python answers/lessons/I/i3_4_multi_agent_ex2.py`, `~` lines removed):

```text
== the fixed decomposition ==
Compare the json and jsonb data types. -> ['What is json data types?', 'What is jsonb data types?']
Compare GIN and GiST indexes for full-text search. -> ['What is GIN indexes for full-text search?', 'What is GiST indexes for full-text search?']
Compare stored and virtual generated columns. -> ['What is stored generated columns?', 'What is virtual generated columns?']
Compare standard VACUUM with VACUUM FULL. -> ['What is standard VACUUM?', 'What is VACUUM FULL?']

== the copy check, tested ==
pasted sentence flagged: True; paraphrase flagged: False

== three methods with the copy check ==
Compare the json and jsonb data types.
  single      : coverage 0.00, copied False, citations ok False, 631 tokens
                'The json and jsonb data types in PostgreSQL are used to store JSON data. The json data type is used for storing JSON primitive typ'
  orchestrator: coverage 0.50, copied True, citations ok True, 1,386 tokens
                'Question: Compare the json and jsonb data types.\nFindings:\n- JSON (JavaScript Object Notation):: Sources:\n[datatype-json] JSON Typ'
  orch-fixed  : coverage 0.25, copied True, citations ok False, 1,231 tokens
                '- What is json data types?: json data types are for storing JSON (JavaScript Object Notation) data, as specified in RFC 7159. Such'
Compare GIN and GiST indexes for full-text search.
  single      : coverage 0.25, copied False, citations ok False, 685 tokens
                'GIN (Generalized Inverted Index) and GiST (Generalized Search Tree) indexes are two types of indexes used for full-text search in '
  orchestrator: coverage 0.00, copied False, citations ok False, 1,977 tokens
                '- What are the disadvantages of using GIN and GiST indexes: GIN and GiST indexes are more complex and require more maintenance tha'
  orch-fixed  : coverage 0.00, copied False, citations ok False, 1,284 tokens
                'comparisons, such as the one you provided, because they allow for more efficient querying of large amounts of text data.'
Compare stored and virtual generated columns.
  single      : coverage 0.50, copied False, citations ok False, 612 tokens
                'Stored generated columns are computed when they are written (inserted or updated) and occupy storage as if they were a normal colu'
  orchestrator: coverage 0.25, copied False, citations ok False, 1,321 tokens
                '- What are the differences between stored and virtual columns?: Stored columns are computed columns that are always computed from '
  orch-fixed  : coverage 0.50, copied True, citations ok False, 1,204 tokens
                '- What is stored generated columns?: Stored generated columns are columns that are computed when they are written (inserted or upd'
Compare standard VACUUM with VACUUM FULL.
  single      : coverage 0.00, copied False, citations ok False, 678 tokens
                'Standard VACUUM and VACUUM FULL are both used to perform routine vacuuming of a database, but they serve different purposes and ha'
  orchestrator: coverage 0.25, copied False, citations ok False, 835 tokens
                'standard disk space. It is typically used for routine cleaning and maintenance tasks.\n\nVACUUM FULL, on the other hand, is a more a'
  orch-fixed  : coverage 0.50, copied True, citations ok False, 1,308 tokens
                '- What is standard VACUUM?: Standard VACUUM is a routine that is run by the PostgreSQL query planner to update the visibility map,'
method       coverage  coverage (copied = 0)  copied  citations  tokens
single       0.19      0.19                   0/4     0.00          652
orchestrator 0.25      0.12                   1/4     0.25        1,380
orch-fixed   0.31      0.00                   3/4     0.00        1,257
```

How to read it:

- **The fixed split did what it was built for, and the parts are still clumsy.** Every question matched the
  pattern, so no decompose call ran (about 120 tokens saved per question: 1,257 against 1,380). The parts are
  grammatically rough ("What is json data types?"); a real version would also ask "how do they differ?", because two
  "what is" answers do not make a comparison.
- **The copy check changes the conclusion.** On coverage alone the fixed orchestrator looks best (0.31 against 0.19
  for one call). With copied answers scored 0 it is the worst (0.00): in 3 of 4 questions the merge pasted the
  workers' findings, which themselves repeat the sources word for word. The single agent never copied, so its 0.19
  is all its own. This is the failure the lesson calls copy-through, now measured instead of noticed by eye.
- **Correctness is not covered by either check.** "Standard VACUUM is a routine that is run by the PostgreSQL query
  planner" is wrong, and the regex checklist does not notice. The GIN answer starts mid-sentence: the 100-token merge
  limit and a weak model.
- **Four questions settle nothing.** One question changing by 0.25 moves a mean by 0.06. The honest summary is: the
  fixed split saves a call, the merge step is where quality is lost, and the next change to try is a merge prompt
  that must write its own sentences (checked with the copy check), not more workers.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Copy check on word n-grams, tested on an obvious copy and an obvious non-copy | 2 |
| Coverage reported with and without copied answers | 1.5 |
| Fixed decomposition in code for both phrasings, model fallback only when it does not match | 2 |
| Four questions run for all three methods on `local` | 1.5 |
| Coverage, citations, tokens and flagged count reported per method | 1.5 |
| An honest reading: what changed, what did not, and why four questions settle little | 1.5 |

**Likely mistakes:**
- Comparing characters instead of words, or checking only the first 12 words, so a copied paragraph in the middle is
  missed.
- Letting the fixed split run on every question (it then turns "How does X work?" into nonsense parts) instead of
  only on a match.
- Reporting coverage alone. A pasted passage scores well on a fact checklist; that is the reason for the copy check.
- Re-recording the lab's own cassette instead of a separate one.

## Exercise 3 (think)

**Strong answer:** The design has nine roles; per question that is at least a planner call, one call per specialist
consulted (often two or three, each with a tool loop of 2–4 calls), a writer call and a reviewer call, with a
revision when the reviewer objects. Roughly 8–15 model calls and, with each specialist resending its tools and
retrieved context, perhaps 4–8 times the tokens of a single agent with routing (1–4 calls). Latency is planner +
slowest specialist + writer + reviewer (+ revision), in sequence: 4–5 sequential call times against 1–2. Those are
estimates to replace with measurements.

Failure modes I expect: the planner routes to the wrong specialists or splits a question that should not be split
("why is the API slow?" is databases *and* networking *and* infrastructure); specialists answer with overlapping or
contradictory claims and the writer smooths over the conflict; context lost at each hand-off (the writer sees
summaries, not sources, so citations break); the reviewer either rubber-stamps or never approves; errors compound
over steps ($0.95^6 \approx 0.74$); debugging a wrong answer means reading nine transcripts; cost and latency vary
widely per question; and five tool sets mean five permission surfaces to secure.

What I would build first: one agent with good retrieval over all the engineering documents, a small router (a
classifier or one cheap call) that picks the tool set and the document filters for the question's area, and
citations checked in code. Then an eval set of 50–100 real questions with reference answers and fact checklists,
from each area, including cross-area questions, run several times, with cost and latency recorded.

What would justify the full design: the eval showing a specific, measured failure of the single agent that the split
fixes, for example cross-area questions with coverage well below single-area ones because one context cannot hold
the relevant documents. Then add only the piece that targets it (orchestrator–workers for cross-area questions only,
behind the router), and keep it if it beats the single agent on a paired comparison of the same questions, by more
than the interval, at a cost per question the team accepts. A reviewer is added only with criteria it can check.

**Weak answer:** "Good design: specialists are more accurate because each is an expert, and the reviewer catches
mistakes. I would use a framework that supports multi-agent orchestration and start with all nine agents." It
assumes specialisation helps without evidence, ignores the cost, latency and compounding errors, gives no simpler
baseline and no measurement, and the reviewer has no criteria.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Calls, tokens and latency estimated for both designs, with the arithmetic | 2 |
| At least four failure modes specific to this design | 2 |
| A simpler first build: one agent, routing, retrieval, citations | 2 |
| An eval set and measurement plan (repeated runs, cost and latency, paired comparison) | 2 |
| A clear trigger for adding pieces, one at a time, tied to a measured failure | 2 |

## Scoring

Total 30 pts. Pass ≥ 70% (21). Topic ids to revisit for each lost criterion: exercise 1, I3.4 (latency and tokens of
the patterns) and A5.1 (independence); exercise 2, I3.4 (orchestrator–workers) and I2.4 (evaluating answers);
exercise 3, I3.4 (when not to use multiple agents) and I3.3 (agent evals).
