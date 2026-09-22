# No-answer retrieval drop in the v7 judged run

The `no_answer_correct` score means that retrieval returned zero facts. It does
not measure whether an answer model abstained. The adapter implements it as
`not facts` (`benchmarks/local_memory/ollama_adapter.py`).

I paired the [baseline raw outputs](https://drive.google.com/file/d/1iohBLLUmB70e0JGM75O2QkXUtkVH7Jch/view)
with the [full raw outputs](https://drive.google.com/file/d/1QgfOxzvblWwGFE4dmwa3TStdSAtVZ62X/view)
by session and repetition, using the [bundle corpus](https://drive.google.com/file/d/1jj38qGX-GmhH8oVKVy_Z6EaX-iM8mNuo/view)
to identify no-answer queries and source events. Only observations complete in
both profiles are included. This reproduces the `summary.json` estimate:

| measure | baseline | full |
|---|---:|---:|
| Eligible observations | 540 | 540 |
| Mean no-answer correctness per observation | 0.3611 | 0.3194 |
| Paired difference | | -0.0417 |

Twenty-four individual no-answer queries changed from an empty baseline result
to a nonempty full result; none changed in the other direction. They belong to
nine sessions. Fifteen changes returned the transient user event `The first
check passed, but the deployment note still needs a human review.` Nine
returned an unrelated `keep this in mind` capture. One query returned both.
All 24 retrievals passed scope validation. The 25 returned facts had semantic
scores from 0.345 to 0.636, above the configured 0.2 relevance floor, even
though none answered its query. The [sleep ablation raw outputs](https://drive.google.com/file/d/1r7Pj-UcMA6eMxrm4whmOduYFqs402WZy/view)
match baseline on every eligible no-answer observation.

| Source of returned fact | Sessions | Changed queries |
|---|---|---:|
| Passing status event | 105, 115, 125, 135, 145 | 15 |
| Hardware capture | 109, 139 | 6 |
| Research notebook capture | 133, 163 | 3 |

Session 125, repetition 2, returned both its passing status and capture on
the same no-answer query, so the source groups overlap by one returned fact.

The observed drop comes from judged extraction changing which facts reach the
retrieval result. It includes retention of a passing status that the kind
description explicitly excludes, plus capture facts returned for questions
about unrelated topics. Empty-result scoring treats any such fact as a wrong
answer. This run does not isolate whether the change arises from the stored
candidate set, its embeddings, or later ranking within the extraction path.
The full-only rerun after the classification fix should show whether better
capture retention changes the no-answer result; it will not by itself repair
the transient-status classification.
