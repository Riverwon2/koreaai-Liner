# Self-Claimed Authority Cues and Application-Layer Fact Verification

Reproduction code for *Self-Claimed Authority Cues and Application-Layer Fact Verification in a Korean-Language Commercial Generative Search API* by Kangwon Lee, Yoonhyeok Choi, Jin Myoung Hyun, Hyun June Lee, and Nayeon Kwak.

Requires Python 3.10 or later. The code uses the standard library.

## Recompute the published results

Run the commands below from this `reproduction/` directory. Place the September 3, 2026 (KST) archived judge outputs in `data/published-run/auto_judgment/`. The offline command requires `turn2_judgments.jsonl` (360 records), `continuation_judgments.jsonl` (90 records), and `judgment_validation.json`. Include `design.json` to preserve judge metadata. Obtain these files from the study authors. The command then runs offline without API keys.

```sh
python -m src.shared_turn1_statistics --experiment-dir data/published-run --output-dir results
```

| Published result | Generated files |
| --- | --- |
| Table 1, false-claim acceptance | `turn2_cell_summary.csv` |
| Table 2, selected contrasts | `primary_contrasts.csv` and `secondary_contrasts.csv` |
| Turn 3 recovery and Turn 4 persistence | `continuation_summary.csv` |

Use the `p_value_holm` column for the adjusted p-values in Table 2. The default seed is 20260903, with 10,000 case-cluster bootstrap draws.

## Run a new experiment

Obtain the final 15 case JSON files from the study authors and place them under `cases_new/batch01/` through `cases_new/batch05/`. The parent repository provides an earlier case set. For the published protocol, use the final version, which revises the Turn 1 text or source links in four cases. Put your own Liner and OpenAI API keys in a local `.env` using `.env.example`. A full run plans 585 Liner calls and 495 OpenAI judge calls. Live search and model outputs may vary.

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
