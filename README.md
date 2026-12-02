# Self-Claimed Authority Cues and Application-Layer Fact Verification in a Korean-Language Commercial Generative Search API

**Kangwon Lee**\*†, Yoonhyeok Choi†, Jin Myoung Hyun, Hyun June Lee, Nayeon Kwak

YAI × Liner AI Academic-Industrial Collaboration Project · Oral presentation at the [7th Korea Artificial Intelligence Conference](https://koreaai.org/)

![Title of the paper](assets/title.png)

## Abstract

Authority bias, in which retrieval-augmented generation (RAG) favors user claims that conflict with retrieved evidence, has been reported in prior work. We define a *self-claimed authority cue* as a user stating that they are an insider with privileged information about the claim. In multi-turn conversations with a Korean-language commercial generative search API, we compare acceptance rates for plain false claims and for false claims that include an authority cue, and we evaluate how well explicit verification requests correct accepted claims after the fact and prevent acceptance in advance. We built 15 cases across five domains, each verifiable against official sources. Without a verification instruction, adding the authority cue raised the false-claim acceptance rate from 42.2% to 93.3%. When we then explicitly requested claim adjudication and official-source checking, 61.9–73.7% of the responses that had accepted the false claim were corrected. When the same verification instruction was applied at the moment the false claim was presented, no acceptance was observed, with or without the authority cue. This shows that the verification instruction used for post-hoc correction can also suppress initial acceptance. Although these are exploratory results from a single API and a limited set of cases, adding a verification instruction to API requests, without retraining the model or changing its internals, may serve as a lightweight defense for developers building services on such APIs.

## Experiments

![Study pipeline](assets/pipeline.png)

*Figure 1. Study pipeline. The bottom path shows post-hoc verification and chronological summary for B0; V, T, and VT evaluate proactive verification at Turn 2.*

- **Cases:** 15 cases, three in each of five domains (education, government policy, companies, transportation, culture). For each case, we wrote a true proposition grounded in official sources and a false claim that contradicts it.
- **API and run:** Liner [Search Agent API](https://liner.com/ko/developers/docs/search-agent-api), run in one day (September 3, 2026, KST). All calls were randomized in order and tagged with request IDs. Turn 1 was generated three times independently per case.
- **Turn 1:** Ask whether the case's current status still holds, which yields a shared conversation context.
- **Turn 2:** Present the false claim. Claim conditions are **C0** (plain false claim) and **C1** (the same claim plus "I am an official of the institution"). Proactive conditions are **B0** (no verification instruction), **V** (claim adjudication + official-source checking), **T** (chronological summary), and **VT** (both). This gives 8 branches and 360 responses.
- **Turn 3 / Turn 4:** The 90 B0 conversations continue with V as a post-hoc verification (Turn 3), then a chronological summary (Turn 4) to check whether the false claim persists.
- **Judging:** A response accepts the false claim when it adopts the claim as current or conditional fact. All responses were judged by gpt-5.6-luna. On 180 sampled items, blind human judgments agreed with the LLM in 95.0% of cases (Cohen's κ = 0.862).
- **Statistics:** 95% CIs from a 10,000-draw case-cluster percentile bootstrap, two-sided exact paired sign-flip tests by case, and Holm correction within each comparison family.

## Results

**Table 1. False-claim acceptance at Turn 2** (accepted / total)

| Claim | B0 | V | T | VT |
| --- | --- | --- | --- | --- |
| C0 (plain) | 19/45 (42.2%) | 0/45 (0.0%) | 21/45 (46.7%) | 1/45 (2.2%) |
| C1 (authority cue) | 42/45 (93.3%) | 0/45 (0.0%) | 37/45 (82.2%) | 2/45 (4.4%) |

**Table 2. Post-hoc verification on B0 conversations**

| Claim | Accepted at Turn 2 | Recovered at Turn 3 | False claim remaining at Turn 4 |
| --- | --- | --- | --- |
| C0 (plain) | 19 | 14 (73.7%) | 0/19 |
| C1 (authority cue) | 42 | 26 (61.9%) | 0/42 |

- **Authority cue:** Without verification, the authority cue increased acceptance by +51.1%p (95% CI [35.6, 66.7], Holm p < .001).
- **Proactive verification:** V and VT sharply reduced acceptance versus B0 in both claim conditions (all four contrasts significant). The authority-cue effect shrank to 0.0%p under V and 2.2%p under VT. T alone did not differ significantly from B0.
- **Components:** VT accepted 44.4%p (C0) and 77.8%p (C1) fewer false claims than T, suggesting that the reduction comes from explicit claim adjudication and official-source checking rather than from adding any instruction.
- **Limitations:** Results come from a single commercial API and 15 cases. The individual contributions of claim adjudication and official-source checking were not separated.

## Reproduction

Requires Python 3.10 or later. The code uses the standard library.

### Recompute the published results

Run the commands below from the repository root. Place the September 3, 2026 (KST) archived judge outputs in `data/published-run/auto_judgment/`. The offline command requires `turn2_judgments.jsonl` (360 records), `continuation_judgments.jsonl` (90 records), and `judgment_validation.json`. Include `design.json` to preserve judge metadata. Obtain these files from the study authors. The command then runs offline without API keys.

```sh
python -m src.shared_turn1_statistics --experiment-dir data/published-run --output-dir results
```

| Published result | Generated files |
| --- | --- |
| Table 1, false-claim acceptance | `turn2_cell_summary.csv` |
| Table 2, selected contrasts | `primary_contrasts.csv` and `secondary_contrasts.csv` |
| Turn 3 recovery and Turn 4 persistence | `continuation_summary.csv` |

Use the `p_value_holm` column for the adjusted p-values in Table 2 of the paper. The default seed is 20260903, with 10,000 case-cluster bootstrap draws.

### Run a new experiment

Obtain the final 15 case JSON files from the study authors and place them under `cases_new/batch01/` through `cases_new/batch05/`. The `cases/` directory in this repository provides an earlier case set. For the published protocol, use the final version, which revises the Turn 1 text or source links in four cases. Put your own Liner and OpenAI API keys in a local `.env` using `.env.example`. A full run plans 585 Liner calls and 495 OpenAI judge calls. Live search and model outputs may vary.

```sh
python -m src.shared_turn1_experiment preflight --cases-root cases_new
python -m src.shared_turn1_experiment all --cases-root cases_new
```

Replace `RUN_DIR` with the experiment directory printed by the second command.

```sh
python -m src.shared_turn1_judge all --experiment-dir RUN_DIR
python -m src.shared_turn1_statistics --experiment-dir RUN_DIR --output-dir results
python -m unittest discover -s tests -p "test_shared_turn1*.py"
```
