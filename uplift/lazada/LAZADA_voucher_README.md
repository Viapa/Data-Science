# Lazada Voucher Experiment 数据说明

> 东南亚电商 Lazada 的**优惠券发放**因果实验数据，配套的 DESCN 模型论文发布（KDD 2022）。
> 本地文件：`data/lzd_data_public/full_trainset.csv`（455 MB）、`full_testset.csv`（94 MB）

---

## 1. 它是什么

| 项 | 内容 |
|---|---|
| 来源 | Kailiang Zhong et al., *DESCN: Deep Entire Space Cross Networks for ITE Estimation*（KDD 2022, arXiv:2207.09920）|
| 业务场景 | 电商平台给用户**发优惠券（voucher）**，观察是否带来转化（购买/响应）|
| 数据规模 | 训练集 926,669 行 + 测试集 181,669 行 |
| 许可 | BSD 两条款（作者随数据附带 LICENSE）|
| 官方仓库 | https://github.com/kailiang-zhong/DESCN/tree/main/data/Lazada_dataset |

### 这份数据的"灵魂"：训练有偏，测试随机

这是**第一个同时包含"有偏训练"和"随机测试"的工业级数据集**，也是它最有价值的地方：

- **训练集 `full_trainset.csv`**：按**生产投放策略**发券——历史策略会挑"本来就可能买"的人发券，因此存在严重的选择偏差；
- **测试集 `full_testset.csv`**：优惠券**随机分配**，是干净的无偏 RCT 样本。

这个设计精确复刻了真实补贴业务的困境：**线上日志是策略产生的（有偏），但你真正想知道的是随机干预下的增量效果**。

---

## 2. 字段结构（共 86 列）

| 列名 | 类型 | 含义 |
|---|---|---|
| `data_id` | string | 记录 ID（`train_0...` / `test_0...`），**非特征**，应排除 |
| `label` | 0/1 | 结果标签：是否响应 / 转化 |
| `is_treat` | 0/1 | 是否收到优惠券（treatment 指示）|
| `f0` ~ `f82` | 数值 | 83 个匿名化特征（用户/商品画像）|

> 建模时：`X = [f0..f82]`，`y = label`，`t = is_treat`，`data_id` 丢弃。

---

## 3. 关键统计（本地实测，与官方一致）

### 训练集：有偏（生产策略）

| 分组 | 样本数 | 转化数 | 转化率 |
|---|---|---|---|
| 发券组 | 205,480 | 11,638 | **5.66%** |
| 对照组 | 721,189 | 6,810 | **0.94%** |
| 合计 | 926,669 | 18,448 | 1.99% |

发券组转化率是对照组的 **6.02 倍**——这个巨大差距并非全是优惠券的功劳，而是策略把高倾向用户挑出来发券（**选择偏差**）。

### 测试集：随机（无偏 RCT）

| 分组 | 样本数 | 转化数 | 转化率 |
|---|---|---|---|
| 发券组 | 94,682 | 3,503 | **3.70%** |
| 对照组 | 86,987 | 2,893 | **3.33%** |

真实增量只有 **+0.37 个百分点**，远小于训练集的 +4.72 个百分点。这个对比是整个数据集的核心教学点。

---

## 4. 这份数据适合做什么 uplift 工作

1. **补贴/优惠券 recipients 选择**：业务问题 = "有限的券发给谁，增量转化最大"，Lazada 是最贴近的公开代理场景。
2. **有偏 → 无偏的泛化研究（OOD generalization）**：在 `train` 上学策略，在随机 `test` 上评估。这是 DESCN、ESN 等"全空间"模型要解决的问题——消除训练选择偏差。
3. **处理组不平衡 + 选择偏差双重挑战**：训练阶段 treatment 仅 22.17%，且高度倾向高价值用户，检验 IPW、倾向得分、表示学习去偏方法。
4. **深度 uplift 模型评测**：DUMOM 基准用它作为"分布外测试"——发现**在 Criteo 上有偏日志里表现好的模型（如 EFIN），到 Lazada 随机测试集上排名会掉**，揭示"离线榜单幻觉"。
5. **propensity 建模**：训练集本身就是天然的倾向得分建模样本（可以还原生产策略的选人逻辑）。

---

## 5. 不适合做什么 / 主要坑点

1. **评估必须用 test，不能用 train 的随机 holdout**：从 `train` 里切一块验证，仍然反映原投放策略，指标虚高。官方教程明确：两棵树模型在 train 上看着不错，到 RCT test 上 Qini 只有 **−0.0086**（略差于随机）。
2. **没有个体级真值**：和所有真实 RCT 一样，只有聚合的 Qini / AUUC / 策略价值，算不了 √PEHE。若要算个体误差，需配半合成数据（如 DESCN 仓库里的 ACIC2019-epilepsy）。
3. **标签极稀疏**：整体响应率仅 2%（train）/ 3.5%（test），注意做置信区间（bootstrap）再下结论。
4. **train 与 test 分布不同**：这是**故意设计**的，不是数据错误——把它们当成同分布切分会导致错误结论。

---

## 6. 评估协议（推荐）

**正确流程**：
```
1. 在 train 上拟合 uplift 模型（处理选择偏差：IPW / DESCN / X-Learner 等）
2. 输出每个人的 uplift 排序
3. 在 test（随机 RCT）上计算 Qini / AUUC / uplift@k
```

**Qini 系数**（归一化，1 为完美、0 为随机）：

$$
\text{Qini} = \frac{\text{Area}(qini_{model}) - \text{Area}(qini_{random})}{\text{Area}(qini_{perfect}) - \text{Area}(qini_{random})}
$$

**基线参考**（官方教程，两棵浅树）：随机 test 上 Qini = **−0.0086**。可作为你模型的起跑线。

---

## 7. 快速上手（本地文件）

```python
import pandas as pd

FEATURES = [f"f{i}" for i in range(83)]
train = pd.read_csv("data/lzd_data_public/full_trainset.csv")
test  = pd.read_csv("data/lzd_data_public/full_testset.csv")

X_tr, y_tr, t_tr = train[FEATURES], train["label"], train["is_treat"]
X_te, y_te, t_te = test[FEATURES],  test["label"],  test["is_treat"]

# 建模在 train，评估在 test（RCT）
# 注意：train 有 NaN，需做缺失值填充（如中位数）
```

> 文件**有表头**（首行是列名），直接 `pd.read_csv` 即可，不要传 `names=`。

**数据指纹（MD5，作者提供，可用于校验完整性）**：
- `full_trainset.csv` = `efffc70375e700bcb91a9d41eddd7f66`
- `full_testset.csv` = `9058fa57b984f0112a1ecf71dc52fb1e`

---

## 8. 参考

- Zhong et al., *DESCN: Deep Entire Space Cross Networks for Individual Treatment Effect Estimation*, KDD 2022
- scikit-uplift 教程（含官方基线复现）：https://www.uplift-modeling.com/en/latest/tutorials/lazada-vouchers-data-analysis.html
- DUMOM 基准：arXiv:2406.00335
