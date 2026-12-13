# MiniLLM-Lab

A NumPy study of low-rank adaptation on a 64-token bigram model. Install with `python -m pip install numpy`. A smoothed source count matrix provides frozen logits. The synthetic domain shift has rank two by construction, favoring rank-two adapters. Independent held-out transition counts measure negative log likelihood in nats per token. Full tuning and adapters use different fixed step sizes. Results describe one seed and cannot establish performance on large language models.

## Run with Python 3.10+

```sh
python train.py
```

## Example output

```text
Frozen test NLL 3.8010
1 params 128 train 3.1979 test 3.2331
2 params 256 train 2.8104 test 2.8574
4 params 512 train 2.7869 test 2.8712
full params 4096 train 2.6127 test 3.0864
```
