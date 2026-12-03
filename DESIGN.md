# DiffuSeq-SID 模型设计

本文定义当前实现的模型，重点说明**表示什么、学习什么、如何生成**。训练步数、文件格式、checkpoint 和评估脚本等工程细节不属于本文范围。

## 1. 任务与总体图景

给定用户按时间排序的历史交互序列

$$
h=(i_1,i_2,\ldots,i_n),
$$

模型需要预测下一个物品 $i^*$。所有物品组成集合 $\mathcal I=\{1,\ldots,N\}$，因此推荐目标可以写为学习条件分布

$$
p_\theta(i^*\mid h).
$$

模型分为两个阶段：

1. **物品离散化**：用 RQ-VAE 把物品内容特征转成语义码，再追加碰撞后缀，得到每个物品唯一的语义标识符 SID。
2. **条件生成**：固定物品到 SID 的映射，用连续高斯扩散生成目标物品的 SID 连续表示，再通过合法物品集合上的概率分布完成推荐。

```text
阶段一：离线构建 SID

物品内容特征 f_i
      │
      ▼
   RQ-VAE
      │
      ▼
M 层语义码 (c_i,1, ..., c_i,M) ──► 碰撞后缀 a_i ──► 唯一 SID


阶段二：训练条件生成器

历史物品 h ──► SID ──► 干净的生成器嵌入 H ───────────┐
                                                    │
目标物品 i* ──► 干净表示 y_0 ──► 加噪 x_t ──────────┤
                                  │                 ▼
                       可选真实码揭示集合 R ──► 双向 Transformer
                                                    │
                                                    ▼
                                      目标干净表示预测 ŷ_0
                                                    │
                                                    ▼
                                  合法物品分数与联合交叉熵
```

推理时没有真实目标 $i^*$。模型从标准高斯噪声出发，反复预测 $\hat y_0$ 并更新连续状态，最后对合法物品排序；也可以在反向过程中逐步固定 SID，并用 beam search 保证最终输出对应真实物品。

## 2. 符号总表

| 符号 | 含义 |
|---|---|
| $N$ | 物品总数 |
| $\mathcal I$ | 合法物品集合，$|\mathcal I|=N$ |
| $h$ | 用户历史物品序列 |
| $i^*$ | 待预测的目标物品 |
| $L$ | 历史物品的最大保留数量 |
| $M$ | RQ-VAE 的语义量化层数 |
| $D=M+1$ | SID 总宽度：$M$ 个语义码加 1 个碰撞后缀 |
| $K$ | 每个 RQ 语义层的码表大小 |
| $c_{i,\ell}$ | 物品 $i$ 在第 $\ell$ 个 SID 位置上的离散码 |
| $a_i$ | 物品 $i$ 的碰撞后缀，也记为 $c_{i,D}$ |
| $d$ | **生成器**中每个 SID 位置的嵌入维度 |
| $\Phi_\ell$ | 生成器在第 $\ell$ 个 SID 位置上的可训练嵌入表 |
| $y_0(i)$ | 物品 $i$ 的干净目标连续表示，形状为 $D\times d$ |
| $T$ | 高斯扩散的离散时间状态数，$t\in\{0,\ldots,T-1\}$ |
| $x_t$ | 目标表示在时间 $t$ 的加噪状态 |
| $z_t$ | 实际输入去噪网络的目标状态；它可能包含已揭示的干净码嵌入 |
| $\mathcal R$ | 训练时揭示真实目标码的位置集合，$\mathcal R\subseteq\{1,\ldots,D\}$ |
| $\hat y_0$ | 去噪网络对干净目标表示的预测，形状为 $D\times d$ |
| $\mathcal A$ | 与当前已揭示或已固定码兼容的合法物品集合 |

Beauty 默认实例中，$L=20$、$M=3$、$D=4$、$K=256$、$d=128$、$T=32$。

## 3. 阶段一：构建物品 SID

### 3.1 RQ-VAE 语义量化

设物品 $i$ 的内容特征为 $\mathbf f_i\in\mathbb R^{d_f}$，其中 $d_f$ 是内容特征维度。RQ-VAE 编码器 $E_\psi$ 将其映射为潜在向量

$$
\mathbf u_i=E_\psi(\mathbf f_i)\in\mathbb R^{d_q},
$$

其中 $d_q$ 是量化空间的维度，$\psi$ 表示分词器参数。

第 $\ell$ 层量化码本记为

$$
\{\mathbf e_{\ell,k}\in\mathbb R^{d_q}\mid k=0,\ldots,K-1\}.
$$

令初始残差 $\mathbf r_{i,0}=\mathbf u_i$。第 $\ell$ 层通过最近邻搜索选择语义码：

$$
c_{i,\ell}
=\arg\min_{k\in\{0,\ldots,K-1\}}
\left\|\mathbf r_{i,\ell-1}-\mathbf e_{\ell,k}\right\|_2^2.
$$

对应的量化向量及新残差为

$$
\mathbf q_{i,\ell}=\mathbf e_{\ell,c_{i,\ell}},
\qquad
\mathbf r_{i,\ell}=\mathbf r_{i,\ell-1}-\mathbf q_{i,\ell}.
$$

因此，每一层只编码上一层尚未解释的残差，而不是重复量化同一个完整输入。解码器 $D_\psi$ 使用各层量化向量之和重构内容特征：

$$
\hat{\mathbf f}_i
=D_\psi\left(\sum_{\ell=1}^{M}\mathbf q_{i,\ell}\right).
$$

分词器同时优化内容重构和量化误差：

$$
\mathcal L_{\mathrm{RQ}}
=\sum_i\left[
\left\|\mathbf f_i-\hat{\mathbf f}_i\right\|_2^2
+\sum_{\ell=1}^{M}
\left(
\left\|\operatorname{sg}[\mathbf r_{i,\ell-1}]-\mathbf q_{i,\ell}\right\|_2^2
+\beta\left\|\mathbf r_{i,\ell-1}-\operatorname{sg}[\mathbf q_{i,\ell}]\right\|_2^2
\right)
\right].
$$

其中 $\operatorname{sg}[\cdot]$ 表示停止梯度，$\beta>0$ 控制承诺损失强度。训练时使用 rotation trick 改善量化通路的梯度传播；导出 SID 时使用确定性的最近邻硬量化。

### 3.2 碰撞后缀与唯一性

仅凭 $M$ 个语义码，不同物品仍可能共享同一个组合。对语义组合相同的物品，按物品编号顺序追加后缀：

$$
a_i=\sum_{j<i}\mathbf 1
\left[
(c_{j,1},\ldots,c_{j,M})=(c_{i,1},\ldots,c_{i,M})
\right].
$$

最终 SID 为

$$
\operatorname{SID}(i)
=\mathbf c_i=(c_{i,1},\ldots,c_{i,M},a_i).
$$

完整 SID 与合法物品一一对应。生成器训练期间，映射 $i\mapsto\mathbf c_i$ 被冻结。

> RQ-VAE 的码向量 $\mathbf e_{\ell,k}$ 只用于构建 SID。下文的生成器嵌入 $\Phi_\ell$ 是另一套独立参数，不能直接等同于 RQ-VAE 码本。

## 4. 阶段二：SID 的连续生成表示

### 4.1 生成器自己的嵌入表

生成器为每个 SID 位置维护独立嵌入表：

$$
\Phi_\ell\in\mathbb R^{K\times d},\qquad \ell=1,\ldots,M,
$$

以及碰撞后缀嵌入表

$$
\Phi_D\in\mathbb R^{N\times d}.
$$

物品 $i$ 的干净连续表示由各位嵌入按行组成：

$$
y_0(i)=
\begin{bmatrix}
\Phi_1[c_{i,1}]\\
\vdots\\
\Phi_M[c_{i,M}]\\
\Phi_D[a_i]
\end{bmatrix}
\in\mathbb R^{D\times d}.
$$

这里不是先生成一个 $d$ 维物品向量再拆成 $D$ 份，而是直接学习 $D$ 个位置的表示。所有 $\Phi_\ell$ 都由推荐生成器的训练目标更新。

历史物品也使用同一组 $\Phi_\ell$ 转成嵌入，但历史始终保持干净，不加扩散噪声。将历史 SID 位置和 $D$ 个目标 SID 位置拼接后，得到去噪网络的输入序列。每个位置还会加入位置编号、SID 层编号和扩散时间的信息。

### 4.2 双向条件去噪网络

去噪网络记为 $F_\theta$，参数为 $\theta$。它读取：

- 干净的历史 SID 表示 $H(h)$；
- 当前目标状态 $z_t$；
- 扩散时间 $t$；
- 已揭示位置 $\mathcal R$ 的标记。

输出只对应目标的 $D$ 个 SID 位置：

$$
\hat y_0=F_\theta\bigl(H(h),z_t,t,\mathcal R\bigr)
\in\mathbb R^{D\times d}.
$$

当前主干为双向 Transformer，历史与目标之间通过 self-attention 交换信息，不使用从左到右的因果注意力掩码。网络不重构历史物品。

Beauty 默认实例使用 4 层、4 个注意力头和 256 维隐状态；这些数值只决定网络容量，不改变上述模型定义。

## 5. 高斯扩散与部分码条件

### 5.1 前向加噪

定义 $\beta_t\in(0,1)$ 为噪声日程，并令

$$
\bar\alpha_t=\prod_{s=0}^{t}(1-\beta_s).
$$

干净目标表示为 $y_0=y_0(i^*)$。标准高斯前向过程为

$$
x_t=\sqrt{\bar\alpha_t}\,y_0
+\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I).
$$

当前训练还对未揭示位置的干净表示加入小幅高斯扰动，以减弱模型对低噪目标通路的依赖。若记扰动强度为 $\sigma_0$，则实际用于加噪的起点为

$$
\tilde y_{0,\ell}=
\begin{cases}
y_{0,\ell}, & \ell\in\mathcal R,\\
y_{0,\ell}+\sigma_0\xi_\ell, & \ell\notin\mathcal R,
\end{cases}
\qquad \xi_\ell\sim\mathcal N(0,I),
$$

并用 $\tilde y_0$ 替代上式中的 $y_0$ 计算 $x_t$。

### 5.2 部分真实码揭示

为了训练“已知一部分 SID，再生成剩余 SID”的能力，训练样本随机揭示 $0$ 到 $D-1$ 个真实目标位置，其位置组成 $\mathcal R$。不会在同一训练样本中揭示全部 $D$ 位。

网络输入 $z_t$ 有三种定义：

- **`none`**：$\mathcal R=\varnothing$，$z_t=x_t$，不提供真实目标码。
- **`clean`**：揭示位置直接输入干净码嵌入，其余位置输入加噪状态：
  $$
  z_{t,\ell}=
  \begin{cases}
  y_{0,\ell}, & \ell\in\mathcal R,\\
  x_{t,\ell}, & \ell\notin\mathcal R.
  \end{cases}
  $$
- **`renoise`**：$z_t=x_t$，揭示位置仍保留加噪状态，但网络会收到 $\mathcal R$ 的位置标记。

`clean` 和 `renoise` 是连续扩散中的两种条件状态设计，不应与离散扩散的吸收态 `[MASK]` 混为一谈。

### 5.3 训练与推理的时间差异

训练时，每条样本随机采样一个 $t$，只执行**一次**前向加噪和**一次**去噪网络前向，然后计算推荐损失；训练不会为每条样本运行完整反向链。

推理时才从高噪声开始，沿多个时间状态反复调用同一个 $F_\theta$。因此，训练学习的是不同噪声程度下的局部条件预测，推理则把这些局部预测串成完整生成过程。

## 6. 合法物品概率与训练目标

### 6.1 从连续表示到物品分数

对任意合法物品 $i$，先读取其 SID $\mathbf c_i$，再把预测表示的各位与生成器嵌入进行比较。默认使用内积：

$$
s_\theta(i\mid h,z_t,t,\mathcal R)
=\sum_{\ell=1}^{D}
\left\langle \hat y_{0,\ell},\Phi_\ell[c_{i,\ell}]\right\rangle.
$$

可选实现把内积替换为负平方欧氏距离。两种评分都得到一个 $N$ 维物品分数向量，而不是分别生成 $D$ 个互不相关的离散标签。

### 6.2 兼容合法物品集合

若训练揭示了真实目标在 $\mathcal R$ 上的码，则兼容物品集合为

$$
\mathcal A(\mathcal R,i^*)
=\left\{
i\in\mathcal I\ \middle|
c_{i,\ell}=c_{i^*,\ell},\ \forall\ell\in\mathcal R
\right\}.
$$

例如，第一位真实码已经揭示时，只有第一位码相同的物品保留在候选集合中；$\mathcal R=\varnothing$ 时，$\mathcal A=\mathcal I$。

在该集合上进行联合归一化：

$$
p_\theta(i\mid h,z_t,t,\mathcal R)
=
\frac{
\mathbf 1[i\in\mathcal A(\mathcal R,i^*)]\exp s_\theta(i\mid h,z_t,t,\mathcal R)
}{
\sum_{j\in\mathcal A(\mathcal R,i^*)}
\exp s_\theta(j\mid h,z_t,t,\mathcal R)
}.
$$

唯一的训练损失是目标物品的负对数似然：

$$
\boxed{
\mathcal L_{\mathrm{CE}}
=-\log p_\theta(i^*\mid h,z_t,t,\mathcal R)
}
$$

并对批次取平均。连续表示的 MSE 可以作为诊断量记录，但**不参与参数优化**。

### 6.3 “联合 CE”不等于“全秩物品头”

这里的“联合”是指：softmax 在完整合法物品或兼容合法物品集合上归一化，目标是一个真实物品，而不是分别优化 $D$ 个 SID 位置的独立交叉熵。

但物品 logit 仍由 $D$ 个位置的分数相加得到，因此输出层具有低秩、分解式结构。它既不是独立参数化的全秩物品分类头，也不是显式链式分解

$$
p(i\mid h)=p(c_{i,1}\mid h)
\prod_{\ell=2}^{D}p(c_{i,\ell}\mid h,c_{i,<\ell}).
$$

## 7. 推理：从噪声到合法推荐

### 7.1 普通 DDIM 反向链

普通推理不提供真实目标码，即 $\mathcal R=\varnothing$。从

$$
x_{T-1}\sim\mathcal N(0,I)
$$

开始，在当前状态 $x_t$ 预测 $\hat y_0$，再估计噪声

$$
\hat\epsilon_t
=\frac{x_t-\sqrt{\bar\alpha_t}\,\hat y_0}
{\sqrt{1-\bar\alpha_t}}.
$$

对下一个较低噪声状态 $s<t$，执行确定性 DDIM 更新：

$$
x_s=\sqrt{\bar\alpha_s}\,\hat y_0
+\sqrt{1-\bar\alpha_s}\,\hat\epsilon_t.
$$

除初始噪声外，该过程不再注入随机性。到达最后一个状态后，按第 6 节定义的物品分数对全部合法物品排序，直接输出 Top-$k$ 推荐。

这条路径**不需要逐位置 rounding**：最终推荐依据是合法物品分数，而不是把每个连续位置独立吸附到最近码。

### 7.2 部分条件合法 beam search

第二条推理路径在反向过程中逐步固定 SID。用

$$
\mathcal F=\{(\ell,b_\ell)\}
$$

表示模型已经确定的“位置—码”赋值，其中 $b_\ell$ 是模型选择的码，不再是训练时的真实标签。兼容物品集合为

$$
\mathcal A(\mathcal F)
=\{i\in\mathcal I\mid c_{i,\ell}=b_\ell,\ \forall(\ell,b_\ell)\in\mathcal F\}.
$$

每次固定前，模型在 $\mathcal A(\mathcal F)$ 上计算合法物品概率，并由此得到自由位置 $\ell$ 上码值 $a$ 的对数边缘分数：

$$
m_\ell(a)
=\log\sum_{\substack{i\in\mathcal A(\mathcal F)\\c_{i,\ell}=a}}
p_\theta(i\mid h,z_t,t,\mathcal F).
$$

算法选择最置信的自由位置，用 $m_\ell(a)$ 扩展并累计 beam 分数，每位用户最多保留 $B$ 个候选，其中 $B$ 为 beam 宽度。

固定新码后立即收缩 $\mathcal A(\mathcal F)$，所以不可能从不兼容物品中继续扩展。执行 DDIM 更新时，固定位置的干净表示预测被替换为对应码嵌入：

$$
\hat y_{0,\ell}\leftarrow\Phi_\ell[b_\ell],
\qquad (\ell,b_\ell)\in\mathcal F.
$$

下一前向中，`clean` 直接输入这些干净码嵌入；`renoise` 输入相应的连续加噪状态。未固定位置仍由网络重新预测，因此后续表示可以响应已经确定的码。

当 $D$ 个位置全部固定后，每个 beam 的 $\mathcal A(\mathcal F)$ 只剩一个真实物品。最终按累计 beam 分数排序并去除重复物品，因而推荐结果天然满足 SID 组合合法性。

## 8. 训练与推理的对应关系

| 环节 | 训练 | 推理 |
|---|---|---|
| 历史条件 | 真实历史，保持干净 | 用户真实历史，保持干净 |
| 目标输入 | 从真实 $y_0(i^*)$ 构造的随机时间状态 | 从高斯噪声开始的反向状态 |
| 网络调用 | 每条样本一次随机 $t$ 前向 | 多次反向调用同一网络 |
| 部分码条件 | 随机揭示真实目标码 | 逐步固定模型预测的码 |
| 监督或搜索依据 | 兼容合法物品上的联合 CE | 合法物品分数及其诱导的码边缘分数 |
| 最终输出 | 不直接生成推荐列表 | 普通排序或合法 beam 的 Top-$k$ 物品 |

训练揭示真实码、推理固定预测码，两者之间仍存在暴露差异；合法化只保证输出是真实物品，不保证早期固定的码正确。

## 9. 与相关方法的关系及当前边界

- **与 DiffuSeq 的关系**：保留连续高斯状态、干净表示预测和 Transformer 去噪框架；当前推荐训练目标改为合法物品联合 CE，而不是 MSE 主导的重建目标。
- **与 DiffuRec 的关系**：借鉴通过物品分类概率参与扩散训练和推理的思路，但当前物品表示与分数仍由多个 SID 位置分解得到。
- **与 TIGER 的关系**：都采用 SID 表示物品；当前模型不是自回归 teacher forcing，也没有显式链式条件概率分解。
- **与 LLaDA-Rec 的关系**：借鉴部分码条件和逐步合法化生成，但连续高斯状态与离散吸收态扩散在数学上并不等价。

当前版本应准确理解为：

> **固定 RQ-SID 上，以干净历史为条件、以合法物品联合 CE 训练的连续高斯生成模型，使用加和物品读出，并支持普通 DDIM 与部分条件合法 beam 两种推理方式。**

SID 合法性由映射和候选集合保证，但条件依赖、泛化能力和反向迭代是否有效仍需实验验证。当前 Beauty 结果尚未证明该设计能形成有效推荐，本文不构成性能声明。
