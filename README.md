# fauji.ai: a grounded language assistant for defence doctrine

> **Reference copy, view only.** This repository is shared so that reviewers (for example, admissions or
> hiring committee members) can see what the project is and how it is built. It is **not** for reuse,
> deployment or redistribution. Read [USAGE_TERMS.md](USAGE_TERMS.md) first.
> It contains **no training data, no model weights and no credentials.**

## What this is

fauji.ai is a research project to build a language assistant for Indian Armed Forces and allied (NATO)
doctrine that stays **trustworthy**: it answers from a curated library of source documents, uses its own
knowledge only where that is correct, and says "no information" instead of inventing details. It is built
to run on modest hardware (a 24 GB and a 48 GB GPU) and, in its final form, fully offline on an air-gapped
server.

## The problem it started from

A smaller model fine-tuned on doctrine text sounds more authoritative than the original model while
knowing no more, and it fills gaps with fluent invention. The question behind the project: how do you make
a compact, affordable model reliable in a setting where mistakes matter?

## What the experiments showed

The first round of experiments is recorded in [docs/experiments.csv](docs/experiments.csv).
In short (higher is better in both columns):

| Run | What changed | facts | no_madeup |
|---|---|---|---|
| E00 | plain base model, no search | 8.2 | 0 |
| E01 | fine-tuned only, no search (closed-book) | 11.0 | 35 |
| E02 | base model + search over the library | 80.3 | 100 |
| E03 | fine-tuned model + search | 68.5 | 75 |

Fine-tuning alone made answers sound right but invent details. Giving the base model search over the
library fixed most of that. So the system is **retrieval first**, and fine-tuning is used only where an
evaluation shows a specific weakness. Later rounds added a reasoning-focused LoRA fine-tune, then moved to a
larger base model (Mistral Small 3.2, 24B) with search; further fine-tuning is on hold until a clear weak
area is found. How each score is computed is in `scripts/eval/`.

## How it works

1. **Library.** Doctrine documents are downloaded, cleaned and split into passages (`scripts/`). The
   documents themselves are not in this repository.
2. **Retrieval.** For each question the most relevant passages are found and sent to the model with the
   question (`server/baseline_common.py`, `scripts/eval/rag.py`).
3. **Answer.** The model answers from those passages and its own knowledge (`server/chatbot_server_v3.py`).
4. **Skills.** For tasks that need exact numbers, the model does not do the arithmetic. A router recognises
   the request, a form collects the inputs, ordinary tested code computes the result, and the model only
   explains it (`server/skills_api.py`, `server/skills/`).
5. **Web app.** A chat page that works on phones (installable as a PWA), with document upload, Google
   sign-in for per-user feedback, and thumbs up/down.

## Skills

- **Aircraft specification comparison** (included): compare up to four aircraft on a fixed set of criteria
  from a prepared library; each value carries its source. Values have **not** been checked by a serving
  officer.
- **Patrol planning** (not included): built on a published solver that is not mine to redistribute.
- **Analytical workflows** (design stage only, nothing implemented): a plan for letting the model carry out
  analyses such as an aircraft radius-of-action study. The idea is that the model plans and writes while
  tested code does every calculation, with checks that block a report if a result fails.

## Training and evaluation

- **Corpus:** USAF, NATO and Indian tri-service doctrine, plus publications from the USI of India (all from
  public sources). Not redistributed here.
- **Training plan:** continued pretraining on the library, then supervised fine-tuning with LoRA/QLoRA.
- **Evaluation:** an exam built from held-out passages, a manually written question set, and a judge model;
  every change is compared with the previous best before it is kept (`scripts/eval/`).

## Repository map

| Folder | What is in it |
|---|---|
| `server/` | Chat server, search and prompt building, skills API, sign-in checks, feedback logging, web app pages |
| `server/skills/` | Side-panel pages and scripts for the aircraft comparison skill |
| `scripts/` | Data pipeline: download, clean, build training sets, fine-tune, compare |
| `scripts/eval/` | Evaluation: exam builder, scoring, manual evaluation, leak check |
| `scripts/usaf/`, `scripts/usi/` | Pipelines for the USAF and USI document sources (with their own READMEs) |
| `tests/` | Automated checks for the server, sign-in, routing, skills and web app |
| `docs/` | Experiment log |

## What is not here, and why

- **Data and corpus:** third-party documents carry their own licences and are not mine to republish.
- **Model weights and adapters:** derived from that data.
- **Patrol-planning solver:** someone else's published work.
- **Deployment setup and credentials:** removed on purpose. Placeholders such as `REPLACE_WITH_YOUR_KEY`
  mark where a key would go.

## Limits to be aware of

This is a research prototype. It is not an operational tool and its output must not be used for defence
decisions. The code expects a private corpus, so it is not meant to be run end to end from this repository.

## Author

[Your name], [your email]
Shared with permission of [supervisor / institution], as noted in the usage terms.
