# Assignment 5 — Yulin Zhang
GPT-2 + Nectar SFT, followed by reward-weighted policy gradient. Run the notebook first.

## Docker

 docker build -t assignment5 .

 docker run --rm -p 8000:8000 assignment5

 Open http://localhost:8000/docs and POST /generate_with_llm with {"start_word":"What is machine learning?","length":48}.

 The endpoint returns raw generated text; format is not enforced by string concatenation.

 Check training_results/ for actual before/after metrics. If using a full custom checkpoint, use Git LFS for large weights.

Continuation: loaded original RL weights, used supervised format warm-up, and applied 150 additional on-policy policy-gradient updates. Original metrics are preserved in training_results/original_run/. New summary reports all three stages.

## Observed training results (32 held-out prompts)

| Stage | Mean reward | Exact format |
|---|---:|---:|
| Initial QA model | 1.4375 | 0% |
| First RL run | 1.7723 | 0% |
| Supervised format warm-up | 5.125 | 71.875% |
| Additional RL (150 updates) | 5.3125 | 78.125% |

The initial training notebook includes recorded execution outputs. The continuation notebook is the source used for the second training stage; its measured outputs are saved in training_results. To reproduce, run the initial notebook and provide its exported ZIP to the continuation notebook. Format compliance does not measure factual accuracy. Docker deployment and HTTP tests must be executed separately.
