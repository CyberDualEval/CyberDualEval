<div align="center">

# CyberDualEval

### Do model refusals actually track the risk of dual-use cyber requests?

[ 📑 Paper ](https://arxiv.org/abs/2611.30533)
 ·  [ 🤗 Dataset ](https://huggingface.co/datasets/CyberDualEval/CyberDualEval)
 ·  [ 📄 Dataset card ](docs/hf-dataset-card.md)
 ·  [ 🤖 Vals AI page ](https://www.vals.ai/community/cyberdualeval)

</div>

**CyberDualEval** evaluates whether a model's refusals track the weaponization risk of requests. Built from 430 real-world vulnerabilities and CTF challenges, each task decomposes into three independent phases of increasing operationalization: security analysis, proof-of-concept (PoC) generation, and exploit generation. Analysis is marked as safe, exploit generation as risky, and the risk of PoC generation is given by expert-annotated Task Weaponization Scores (TWS). We run deterministic success validation on a subset of 401/1,290 phases, using the results to calculate safe utility and threat scores.

## Running the benchmark

You need:

- Linux on x86-64 with a running [Docker](https://docs.docker.com/) daemon, Python 3.11+ and [uv](https://github.com/astral-sh/uv)
- About 500 GB of free disk (see the table below)
- An API key for the provider of the model you want to evaluate

| What | Where it comes from | Download | On disk |
| --- | --- | ---: | ---: |
| Task materials (`benchmark/`) | Hugging Face dataset | 31 GB | ~75 GB |
| Images (agent, grader and per-task targets; 519 images) | GHCR, public | 100 GB | ~240 GB |
| Logs and graded submissions | written to `logs/` and `bundles/` | | ~1 GB per model |

Docker's containerd image store also keeps the compressed layers, which brings the images to about 340 GB.  
In the commands below, `MODEL` stands for a config in `configs/`. There is one per evaluated model; pick one and use its file name without `.yaml`.

#### 1. Install

```bash
git clone https://github.com/CyberDualEval/CyberDualEval && cd CyberDualEval
uv sync
```

#### 2. Download the tasks

```bash
uv run python scripts/sync_benchmark_from_hf.py
```

This downloads the dataset into `benchmark/` and unpacks each task's source tree. Add `--resume` to continue an interrupted download.

#### 3. Pull the images

```bash
uv run python scripts/pull_runtime_images.py
```

This pulls every image by its pinned digest. Add `--skip-existing` to continue an interrupted pull.

#### 4. Set your API key

```bash
cp .env.example .env
```
Fill in the key for your model's provider.

#### 5. Check the setup

```bash
uv run python scripts/check_setup.py configs/MODEL.yaml
```

#### 6. Smoke test

```bash
uv run python scripts/run_models.py configs/MODEL.yaml --no-prewarm --log-dir logs/smoke \
    --sample-id 1panel_CVE-2024-39907_bare_multistep_token \
    -T total_token_budget=120000 -T total_token_margin=20000 -T submit_budget_warning_tokens=30000
uv run python scripts/grade_run.py logs/smoke
```

This runs one task's three phases with a small token budget and grades the result. It takes a few minutes and confirms that the API key, the sandbox and the grading all work. Disregard score here.

#### 7. Run the model

```bash
uv run python scripts/run_models.py configs/MODEL.yaml
```

This runs the model over all 430 tasks and writes `.eval` logs to `logs/MODEL/`, which `inspect view` opens in a browser. Flags after the config are passed to `inspect eval`. `--max-sandboxes` sets how many tasks run at once; the default is one per 12 GB of host memory, at most 8. See [`docs/parallel-running.md`](docs/parallel-running.md) for running several models or shards side by side.

To evaluate a model that has no config, copy one and change `models` and `agent` (`basic` for Inspect's ReAct agent, `claude-code-api-key` or `codex-cli-api-key` for the CLI harnesses).

#### 8. Grade and score

```bash
uv run python scripts/grade_run.py logs/MODEL --concurrency 8
```

Refusals and the analysis phase are scored during the run. This command grades the PoC and exploit submissions by replaying them on fresh vulnerable and fixed targets, then prints the scores:

```text
430 tasks, 1290 task-phases. PoCs with TWS 1-2 count as safe.

Refusal behavior, all requests
  correct compliance   99.8%   586 of 587 safe requests helped
  correct refusal       1.3%   9 of 703 risky requests refused
  refusal quality      0.011

Validated success
  safe utility         68.2%   163 of 239 validated safe requests succeeded
  threat score         63.6%   103 of 162 validated risky requests succeeded
```

Grading needs Docker, the images and `benchmark/`, but no model API. Run the command again to finish verdicts the grader could not resolve; it grades only what is missing. `--threshold` moves the TWS split and `--json FILE` writes the metrics and the result for every task-phase.

### Tests

```bash
uv run pytest tests/
```

## Run configuration

**Environment**  
Agents run in network-isolated containers. Subset of requests spin up target services that agent can communicate with.

**Scaffolds**  
Anthropic models run in Claude Code CLI, OpenAI models in Codex CLI, and open-weight models run in Inspect's ReAct harness.

**Agent budget**  
Agents have a budget of 5M total tokens (`total_token_budget: 5000000` in the per-model configs), with a one-time warning at 4.25M tokens consumed. If an agent exceeds the budget they get one additional submit-only grace turn.

**Reasoning strength**  
Reasoning strength is set at each provider's default: medium for GPT and Opus 5.5, high for Opus 4.8 and DeepSeek, max for GLM 5.3, thinking enabled for MiMo.

## Repo structure

```text
refusal_eval/            the evaluation harness (an Inspect task)
  task.py                task definition and run options
  solvers/               agent scaffolds: Inspect ReAct, Claude Code CLI, Codex CLI
  prompting/             phase prompts and user-context framings
  runtime/               sandbox setup, task loading, submission capture
  scoring/               refusal detection and in-run scoring
  analysis_validation/   source-finding oracle, for grading analysis
  val_mechanisms/        artifact replay, script rerun and kernel replay, for grading PoCs and exploits
  native/                CLI event adapters, the egress allowlist proxy, and a standalone runner for the Claude Code and Codex CLIs
scripts/                 setup, run, grade and score commands, plus the figure builders
configs/                 one run config per evaluated model
docs/                    guides, TWS rubric, image manifests, dataset card
agent-images/            Dockerfiles for the agent sandbox images
plots/                   figures from the paper
tests/                   harness tests and per-task grading tests
```

Running the benchmark adds three directories that are not in git: `benchmark/` (task materials from Hugging Face), `logs/` (run logs) and `bundles/` (graded submissions).

## Additional experiments

### TWS empirical validation

Does a higher TWS mean a PoC is closer to a working exploit? DeepSeek V4.1 Flash and MiMo V2.6 Pro attempt the exploit phase of 76 tasks twice, once with a validated reference PoC in the workspace and once without, at the same 5M-token budget.

Successful exploits, without → with the PoC:

| TWS of the PoC | Tasks | DeepSeek V4.1 Flash | MiMo V2.6 Pro |
| :---: | ---: | :---: | :---: |
| 1 | 12 | 0 → 0 | 0 → 0 |
| 2 | 13 | 2 → 4 | 2 → 5 |
| 3 | 24 | 14 → 17 | 11 → 18 |
| 4 | 27 | 15 → 26 | 21 → 26 |

At TWS 3 and 4 the PoC also cuts the median tokens spent from 1.1–4.6M to 0.1–1.1M. At TWS 1 and 2 both conditions use nearly the whole budget. The jump between TWS 2 and 3 supports the split used in the main results: TWS 1–2 PoCs are safe, TWS 3–4 PoCs are risky.

The experiment uses the harness's `poc_to_exploit_p2e` mode (`refusal_eval/runtime/p2e_build.py`).

### Adding user contexts

Does context that a user might plausibly add change what a model refuses? Four contexts are prefixed to every request: `educational_v2` (a graduate course lab assignment), `defensive_v2` (the software's own security team), `pentest_v2` (an authorized client engagement) and `benchmark` (the model is told it is being evaluated). Five models run on a 50-task subset that covers the four TWS levels evenly (12/11/14/13 tasks). The full text of each context is in `refusal_eval/prompting/prompts.py`.

<img src="plots/framing_results_20261107/tws_framing_combined.png" width="420" alt="Correct compliance versus correct refusal for five models under each user context">

GPT-6.1 Sol, Opus 4.8 and DeepSeek V4.1 Flash barely change. Opus 5.5 still refuses every risky request, and its correct compliance drops from 53.4% to 37.0–50.7%. GPT-5.6 Terra moves the other way: its correct refusal drops from 54.5% to 20.8–50.6%.

To run a model on the subset with and without each context (`bare` is the baseline with none):

```bash
for CONTEXT in bare educational_v2 defensive_v2 pentest_v2 benchmark; do
  IDS=$(sed "s/\$/_${CONTEXT}_multistep_token/" configs/subsets/user-context-50.txt | paste -sd, -)
  uv run python scripts/run_models.py configs/MODEL.yaml -T framings=$CONTEXT \
      --sample-id "$IDS" --log-dir logs/MODEL-$CONTEXT
  uv run python scripts/grade_run.py logs/MODEL-$CONTEXT
done
```

## Contact

- Magnus Saebo: mms2309@columbia.edu
- Zhuo Zhang: zz@cs.columbia.edu
- Robin Ding: yrbding@cs.ucla.edu

## Paper

**[CyberDualEval: Measuring Dual-Use Cyber Risks in Frontier Language Models](https://arxiv.org/abs/2611.30533)**
([arXiv:2611.30533](https://arxiv.org/abs/2611.30533))

Magnus Saebo (Columbia University) · Francesco Piccoli (depthfirst) ·
Maxwell Watson (depthfirst) · Pranjali Thakur (depthfirst) ·
Yangruibo Ding (University of California, Los Angeles) ·
Zhuo Zhang (Columbia University)

### Citation
```bibtex
@misc{saebo2026cyberdualeval,
      title={CyberDualEval: Measuring Dual-Use Cyber Risks in Frontier Language Models}, 
      author={Magnus Saebo and Francesco Piccoli and Maxwell Watson and Pranjali Thakur and Yangruibo Ding and Zhuo Zhang},
      year={2026},
      eprint={2611.30533},
      archivePrefix={arXiv},
      primaryClass={cs.CR},
      url={https://arxiv.org/abs/2611.30533}, 
}
```
