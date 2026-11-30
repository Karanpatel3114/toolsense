# DPO pairs report

- Train prompts answered by the SFT model: 6000
- Answered exactly right (skipped): 5744
- Pairs (gold = chosen, the model's wrong answer = rejected): 256

| Error type | Answers | Pairs |
|---|---|---|
| wrong_arguments | 170 | 170 |
| missed_refusal | 72 | 72 |
| false_refusal | 14 | 14 |
