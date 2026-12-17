# MiniLLM-Lab 低秩适配实验

使用 NumPy 在词表大小为 64 的二元语言模型上比较低秩适配与全参数微调。先运行 `python -m pip install numpy`。对源域转移计数进行平滑并取对数，得到冻结的基础分数。合成的目标域偏移设为秩 2，因此有利于秩 2 的适配器。用独立留出的转移计数计算每个词元的平均负对数似然（单位为 nat），数值越低越好。两种训练方式采用不同的固定步长。结果来自单个随机种子，无法据此推断大语言模型上的表现。

## 运行方法（Python 3.10 及以上版本）

```sh
python train.py
```

## 示例输出

```text
Frozen test NLL 3.8010
1 params 128 train 3.1979 test 3.2331
2 params 256 train 2.8104 test 2.8574
4 params 512 train 2.7869 test 2.8712
full params 4096 train 2.6127 test 3.0864
```
