# 当前 DiffuSeq-SID 的完整形式化设计

本文描述包内代码的**当前实际行为**。旧实验和其它模型变体不属于本文范围。

## 1. 总流程与符号

完整管线为：

> Beauty 序列与文本特征 → 训练 RQ-VAE → 导出固定 SID → 训练连续高斯 DiffuSeq-SID → 普通 DDIM 或部分条件合法 beam 评估。

| 符号 | 含义 | Beauty 默认值 |
|---|---|---:|
| $N$ | 合法物品数 | 12,101 |
| $L$ | 最大历史物品数 | 20 |
| $M$ | RQ 语义码层数 | 3 |
| $D$ | 生成器 SID 宽度，含碰撞后缀 | 4 |
| $K$ | 每个语义层的码表大小 | 256 |
| $d_r$ | RQ-VAE 量化嵌入维度 | 32 |
| $d$ | 生成器自有 SID 嵌入维度 | 128 |
| $T$ | 高斯扩散状态数 | 32 |
| $B$ | 每用户 beam 上限 | 评估默认 20 |

物品 $i$ 的 SID 写为：

$$
\operatorname{SID}(i)=(c_{i,1},c_{i,2},c_{i,3},d_i).
$$

前三个位置是 RQ 语义码，$d_i$ 是碰撞后缀。完整四元组与真实合法物品一一对应。

## 2. Beauty 数据与物品特征

### 2.1 序列划分

对原始用户序列，最后一个物品作为测试目标，倒数第二个物品作为验证目标，其余物品构成训练序列。验证目标不会追加到完整前缀训练样本中。

设保留下来的训练序列先截取最后至多 $L$ 个物品，得到：

$$
s=(i_0,\ldots,i_{m-1}),\qquad m\le L.
$$

当前 `FullPrefixSeqData` 构造：

$$
(i_0,\ldots,i_{t-1})\longrightarrow i_t,
\qquad t=1,\ldots,m-1.
$$

Beauty 共得到 116,259 条训练前缀。历史右侧用 $-1$ padding 到 20 个物品，padding 的 SID 嵌入置零，注意力中被屏蔽。

**枚举顺序需要特别注意：当前代码是“先截取最后 20 个训练物品，再展开前缀”，不是“先在完整序列展开所有目标，再分别截取历史”。**

### 2.2 物品内容特征

RQ-VAE 输入为 $f_i\in\mathbb R^{768}$，特征行号必须等于零基原始物品 ID。已有特征可直接校验使用。

若从原始文本生成，文本模板为：

```text
Title: <title>; Brand: <brand>; Categories: <categories[0]>; Price: <price>;
```

编码模型为 `sentence-transformers/sentence-t5-xl`。文本编码只发生在数据准备阶段，不参与 RQ-VAE 或生成器的梯度训练。

对应代码：`scripts/prepare_beauty.py`、`scripts/prepare_item_features.py`、`diffuseq_sid/data.py`。

## 3. RQ-VAE 分词器

### 3.1 编码器、解码器与残差量化

默认编码器为无偏置 MLP：

$$
768\rightarrow512\rightarrow256\rightarrow128\rightarrow32,
$$

中间激活为 SiLU。记：

$$
z_i=E_\psi(f_i)\in\mathbb R^{32}.
$$

解码器使用反向隐层结构和末端 L2 归一化，将三层量化嵌入之和重构回 768 维：

$$
\hat f_i=D_\psi\left(\sum_{\ell=1}^{3}q_{i,\ell}\right).
$$

这里的 $q_{i,\ell}$ 表示量化输出；训练使用 rotation trick 时，重构通路采用其梯度变换版本，离散码仍由下面的最近邻规则确定。令初始残差 $r_{i,0}=z_i$。第 $\ell$ 层的最近码和残差更新为：

$$
c_{i,\ell}=\arg\min_{c\in\{0,\ldots,255\}}
\|r_{i,\ell-1}-e_{\ell,c}\|_2^2,
$$

$$
q_{i,\ell}=Q_\ell(r_{i,\ell-1}),\qquad
r_{i,\ell}=r_{i,\ell-1}-q_{i,\ell}.
$$

默认 `codebook_normalize=False`、`codebook_sim_vq=False`，因此码表输出投影为单位映射。训练默认使用 rotation trick；评估和导出使用最近码硬量化。第一次训练前向使用最多 20,000 个物品做 k-means 初始化，Beauty 实际使用全部 12,101 个物品。

### 3.2 RQ-VAE 损失与训练协议

记 $\operatorname{sg}[\cdot]$ 为停止梯度。当前特征没有类别字段，即 `n_cat_features=0`，重构项为逐维平方误差之和：

$$
\mathcal L_{\mathrm{rec}}(i)=\|f_i-\hat f_i\|_2^2.
$$

第 $\ell$ 层量化损失为：

$$
\mathcal L_{q,\ell}(i)=
\|\operatorname{sg}[r_{i,\ell-1}]-q_{i,\ell}\|_2^2
+0.25\|r_{i,\ell-1}-\operatorname{sg}[q_{i,\ell}]\|_2^2.
$$

批次优化目标为：

$$
\mathcal L_{\mathrm{RQ}}=
\frac1{|\mathcal B|}\sum_{i\in\mathcal B}
\left(\mathcal L_{\mathrm{rec}}(i)+
\sum_{\ell=1}^{3}\mathcal L_{q,\ell}(i)\right).
$$

独立训练入口默认使用全部物品特征，AdamW、50,000 步、batch 64、学习率 $5\times10^{-4}$、weight decay 0.01、温度 0.2、seed 102。没有独立物品验证集或早停。

### 3.3 碰撞后缀与冻结资产

对语义三元组相同的物品，按物品行顺序追加从 0 开始的排名：

$$
d_i=\sum_{j<i}\mathbf 1
\left[(c_{j,1},c_{j,2},c_{j,3})=(c_{i,1},c_{i,2},c_{i,3})\right].
$$

导出张量为 `int64[N,4]`。即使多个物品共享语义三元组，完整 SID 仍唯一。导出后 RQ-VAE 不再更新；生成器只读取固定映射，不读取 RQ 码向量。

对应代码：`diffuseq_sid/tokenizer/`、`train_rqvae.py`、`export_sid.py`。

## 4. DiffuSeq-SID 的表示与去噪网络

### 4.1 生成器自有嵌入

前三层生成器码表为：

$$
\Phi_\ell\in\mathbb R^{K\times d},\qquad \ell=1,2,3,
$$

碰撞位置使用：

$$
\Phi_4\in\mathbb R^{N\times d}.
$$

物品 $i$ 的干净目标连续表示为：

$$
y_0(i)=
[\Phi_1[c_{i,1}];\Phi_2[c_{i,2}];\Phi_3[c_{i,3}];\Phi_4[d_i]]
\in\mathbb R^{4\times128}.
$$

这些表由生成器训练损失更新，与 RQ-VAE 码表不是同一组参数。历史物品也使用 $\Phi_\ell$ 表示，并保持干净、未加噪。

### 4.2 序列拼接与 Transformer

每个历史物品展开为 4 个 SID 位置，因此历史宽度为 $20\times4=80$；目标再占 4 个位置，总输入长度为 84：

$$
X=[X_{\mathrm{history}};X_{\mathrm{target}}]
\in\mathbb R^{84\times128}.
$$

输入先经过：

$$
128\rightarrow256\rightarrow256,
$$

两层线性之间使用 Tanh。随后加入：

- 可学习位置嵌入；
- 可学习 SID 层嵌入；
- 时间步嵌入；
- 可选的揭示标记嵌入。

时间步先缩放为 $\tau_t=1000t/T$，再经 128 维正弦／余弦编码和 MLP：

$$
128\rightarrow512\rightarrow256.
$$

揭示标记向量在训练开始时为零，只加到被揭示的目标位置。历史没有该标记。

主干是双向 BERT Encoder：hidden size 256、4 层、4 头、FFN 1024、dropout 0.1，不使用因果注意力掩码。padding 历史位置被屏蔽，四个目标位置始终参与注意力。最后取目标四个位置，经输出投影：

$$
256\rightarrow256\rightarrow128,
$$

得到：

$$
\hat y_{0|t}=f_\theta(h,z,t,V)\in\mathbb R^{4\times128}.
$$

训练与反向 DDIM 都把该输出当作干净连续表示的预测。网络不输出历史重构结果。

对应代码：`diffuseq_sid/model.py`。

## 5. 高斯前向过程与部分真实码条件

### 5.1 `trunc_lin` 日程

默认 $T=32$，并定义：

$$
\mathrm{scale}=1000/T,
$$

$$
\beta_{\mathrm{start}}=\mathrm{scale}\times0.0001+0.01,
\qquad
\beta_{\mathrm{end}}=\mathrm{scale}\times0.02+0.01.
$$

在 $[\beta_{\mathrm{start}},\beta_{\mathrm{end}}]$ 上线性取 32 个 $\beta_t$，并计算：

$$
\bar\alpha_t=\prod_{s=0}^{t}(1-\beta_s),
\qquad
\alpha_t=\sqrt{\bar\alpha_t},
\qquad
\sigma_t=\sqrt{1-\bar\alpha_t}.
$$

训练时随机采样 $t\sim U\{0,\ldots,31\}$，每个样本只进行一次该时间步的前向，不在训练中运行完整反向链。

### 5.2 揭示集合

令 $V\subseteq\{1,2,3,4\}$ 为真实 SID 的揭示位置集合。`clean` 和 `renoise` 训练中：

$$
|V|\sim U\{0,1,2,3\},
$$

随后均匀随机选择对应数量的位置，因此不会一次揭示全部四位。`none` 始终使用 $V=\varnothing$。

### 5.3 `x0_jitter` 与加噪

未揭示位置先加入小幅干净表示扰动：

$$
\tilde y_{0,\ell}=
\begin{cases}
y_{0,\ell},&\ell\in V,\\
y_{0,\ell}+\sigma_0\xi_\ell,&\ell\notin V,
\end{cases}
\qquad \xi_\ell\sim\mathcal N(0,I).
$$

再统一执行：

$$
x_t=\alpha_t\tilde y_0+\sigma_t\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).
$$

三种模型输入状态为：

$$
z_\ell=
\begin{cases}
x_{t,\ell},&\texttt{none},\\[2pt]
\mathbf 1[\ell\in V]y_{0,\ell}+
\mathbf 1[\ell\notin V]x_{t,\ell},&\texttt{clean},\\[2pt]
x_{t,\ell},&\texttt{renoise}.
\end{cases}
$$

`none` 与旧的无真实码条件训练状态一致。`clean` 直接输入揭示码嵌入；`renoise` 保留加噪后的码状态。它们都是连续高斯适配，**不是离散扩散的吸收态 `[MASK]`**。

对应代码：`diffuseq_sid/partial_context.py`。

## 6. 合法物品读出与训练损失

### 6.1 加和物品分数

默认 `dot` 评分对真实物品 $i$ 定义：

$$
\boxed{
s_\theta(i)=
\sum_{\ell=1}^{4}
\left\langle\hat y_{0|t,\ell},\Phi_\ell[c_{i,\ell}]\right\rangle
}
$$

其中 $c_{i,4}=d_i$。可选 `distance` 评分将每层内积替换为负平方欧氏距离：

$$
s_{\theta,\ell}^{\mathrm{dist}}(i)=
-\|\hat y_{0|t,\ell}-\Phi_\ell[c_{i,\ell}]\|_2^2.
$$

### 6.2 兼容合法物品集合与联合 CE

训练目标物品为 $i^*$，其真实码为 $c^*$。与揭示集合兼容的物品集合为：

$$
\mathcal A(V)=
\{i:c_{i,\ell}=c^*_\ell,\ \forall\ell\in V\}.
$$

当 $V=\varnothing$ 时，$\mathcal A(V)$ 是全部 $N$ 个合法物品。不兼容物品的 logit 置为 $-\infty$，唯一参与反向传播的损失为：

$$
\boxed{
\mathcal L_{\mathrm{CE}}=
-\log\frac{\exp s_\theta(i^*)}
{\sum_{i\in\mathcal A(V)}\exp s_\theta(i)}
}
$$

批次损失取平均。连续 MSE 只记录，不优化；原 DiffuSeq 的 `decoder_nll`、`tT_loss` 和历史重构损失均不参与当前训练。

这里必须区分三个概念：

1. **联合归一化**：在完整合法物品或兼容物品集合上计算 softmax；
2. **加和读出**：物品 logit 仍是四个位置分数之和，单次前向下不是独立全秩物品头；
3. **部分条件化**：固定码后重新前向可让剩余表示依赖固定码，但不等于 TIGER 的显式链式分解 $p(c_\ell\mid h,c_{<\ell})$。

对应代码：`diffuseq_sid/joint_ce.py`、`diffuseq_sid/partial_context.py`。

## 7. 生成器优化与 checkpoint

默认使用 AdamW、1,000 步、batch 1024、学习率 $10^{-4}$、weight decay 0、seed 102。学习率按总标尺 $S$ 线性衰减：

$$
\eta_k=\eta_0\max\left(0,1-\frac{k}{S}\right),
$$

默认 $S=1000$。没有早停或基于验证集选择最佳 checkpoint。

默认每 250 步及最后一步保存模型、AdamW、scheduler、Python／NumPy／PyTorch RNG、固定 SID、完整配置和最近指标，同时更新 `checkpoint_final.pt`。续训从保存的 `iter+1` 开始。

对应代码：`train.py`、`diffuseq_sid/runtime.py`。

## 8. 普通 DDIM 完整链

从标准高斯噪声开始：

$$
x\sim\mathcal N(0,I),\qquad x\in\mathbb R^{4\times128}.
$$

反向状态索引按以下规则生成：

$$
g=\max(1,\lfloor T/\texttt{nfe}\rfloor),
$$

从 $T-1$ 到 0 按间隔 $g$ 取状态，若末尾不是 0 则追加 0。因此 `T=32、nfe=20` 时 $g=1$，实际访问 32 个状态，而不是 20 个。

每个状态执行一次无揭示条件的网络前向，令 $\hat x_0=\hat y_{0|t}$，再计算：

$$
\hat\epsilon_t=
\frac{x_t/\sqrt{\bar\alpha_t}-\hat x_0}
{\sqrt{1/\bar\alpha_t-1}},
$$

$$
x_s=\sqrt{\bar\alpha_s}\hat x_0+
\sqrt{1-\bar\alpha_s}\hat\epsilon_t,
\qquad s<t.
$$

这是确定性 DDIM 更新，不使用 ancestral 随机采样。最后一个前向的物品 logits 直接在全部合法物品上排序，得到 Top-20；不需要逐位置独立 rounding。

对应代码：`diffuseq_sid/joint_ce.py`。

## 9. 部分真实码条件的合法 beam

### 9.1 Beam 状态与固定时机

每个用户至多保留 $B$ 个 beam。每个 beam 保存：

- 当前连续状态 $x_t$；
- 已固定的位置—码集合 $A$；
- 当前兼容物品集合 $\mathcal A(A)$；
- 累计搜索分数 $S$。

在反向状态序列中选取四个近似等间隔的状态，每次固定一个位置；其余状态只执行 DDIM 更新。固定后会在下一前向重新计算所有剩余位置的表示。

### 9.2 码边缘分数与位置选择

固定前，在当前兼容物品集合上归一化：

$$
p(i\mid A)=
\operatorname{softmax}_{i\in\mathcal A(A)}s_\theta(i).
$$

自由位置 $\ell$ 上码值 $a$ 的对数边缘分数为：

$$
M_\ell(a)=
\log\sum_{i\in\mathcal A(A),\ c_{i,\ell}=a}p(i\mid A).
$$

位置置信度定义为：

$$
q_\ell=\max_a M_\ell(a),
$$

选择 $q_\ell$ 最大的自由位置。每个候选扩展的累计分数为：

$$
S_{\mathrm{new}}=S+M_\ell(a).
$$

实现先在各被选择位置生成候选，再按用户保留累计分数最高的至多 $B$ 个 beam。

### 9.3 合法化、连续状态更新与最终物品

固定新码后，立即更新兼容物品集合：

$$
\mathcal A_{\mathrm{new}}=
\{i\in\mathcal A(A):c_{i,\ell}=a\}.
$$

执行 DDIM 前，已固定位置的 $\hat x_0$ 被替换为对应生成器码嵌入，未固定位置保留网络输出：

$$
\hat x_{0,j}=
\begin{cases}
\Phi_j[c_j],&j\in A_{\mathrm{new}},\\
f_\theta(\cdot)_j,&j\notin A_{\mathrm{new}}.
\end{cases}
$$

下一前向中，`clean` 直接输入固定码嵌入；`renoise` 使用连续加噪状态。四位全部固定后，每个 beam 的兼容集合恰好剩一个真实物品。最后按累计分数排序，并对同一用户的重复物品去重。

这些分数是**合法物品后验诱导的码边缘分数**，不是 LLaDA-Rec 的全词表 token 对数概率，也不是 TIGER 的精确链式联合概率。训练时揭示码来自真实标签，推理时固定码来自模型自身预测，因此 exposure bias 仍存在。

对应代码：`diffuseq_sid/partial_context.py`。

## 10. 评估协议

### 10.1 训练过程中的固定诊断

`train.py` 默认评估首批 512 名测试用户，并对同一批历史做跨样本置换，保持目标不变，形成正常／打乱历史配对。

报告内容包括：

- 在最高噪状态 $t=T-1$ 揭示 0 位真实目标码时的终端联合 CE、Recall@20、NDCG@20；`clean／renoise` 还评估揭示 2 位的对应指标；
- 普通 DDIM 完整链的 NLL、Recall@20、NDCG@20 和预测分布熵；
- 正常／打乱历史的 Top-20 重叠和输出表示变化；
- 训练侧随机子序列审计指标。

训练侧随机子序列审计沿用原采样器，可能使用验证目标，但**不参与参数拟合、学习率调度或 checkpoint 选择**；完整前缀拟合数据不追加验证目标。

### 10.2 独立评估入口

`evaluate.py` 支持普通链和 clean／renoise beam，报告 Recall@1／4／10／20、NDCG@20、Top-1 不同物品数、Top-20 并集物品数、正常／打乱历史 Top-20 重叠和空槽率。普通链另报告 NLL；beam 不计算该 NLL。

合法率、较低 NLL 或较高目标自恢复准确率都不能单独证明推荐有效。当前 Beauty held-out 结果仍是负结果，本文档描述的是实现现状，不宣称性能修复。

对应代码：`train.py`、`evaluate.py`。

## 11. 当前模型的明确边界

当前版本是：

- 固定 RQ-SID 上的连续高斯生成模型；
- 干净历史与目标连续状态拼接的双向 Transformer；
- 随机时间步单次前向、合法物品联合 CE 训练；
- 加和物品读出；
- 普通 DDIM 与部分条件合法 beam 两种推理路径。

当前版本不是：

- 离散吸收态扩散；
- 原 DiffuSeq 的 MSE 主导训练配置；
- 独立全秩物品分类头；
- TIGER 式左到右 teacher-forcing 链式分解；
- 已验证有效的 Beauty 推荐模型。

实现仅支持单进程、单 GPU、FP32，不承诺不同硬件或依赖版本下逐位一致。
