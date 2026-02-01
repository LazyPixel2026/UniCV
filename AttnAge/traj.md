# 注意力家族总览：MHA / GQA / MLA / Cross-Attention / Linear Transformer

这篇笔记想帮你把几种常见/前沿的注意力机制放到同一框架下理解：

- **MHA (Multi-Head Attention)**：最标准的多头自注意力。
- **GQA (Grouped-Query Attention)**：Query 细，KV 粗，用“分组共享 KV”省显存。
- **MLA (Multi-Head Latent Attention)**：DeepSeek 系列使用的“压缩 KV + 显式位置分路”的极致省显存方案。
- **Cross-Attention**：多模态/Encoder-Decoder 中常见的“跨序列注意力”。
- **Linear Transformer**：把自注意力从 $O(L^2)$ 降到 $O(L)$ 的线性复杂度变体。

核心对比维度：

- **谁共享了谁的 KV**（头之间 / 序列之间 / 压缩后共享）。
- **中间计算与显存占用如何缩减**（KV Cache 的大小 & 访问带宽）。

---

## 0. 统一符号与标准 Self-Attention 公式

设：

- 输入序列：$X \in \mathbb{R}^{L \times d_{\text{model}}}$，长度 $L$，每个 token 维度 $d_{\text{model}}$。
- 投影矩阵：
  - $W_Q, W_K, W_V \in \mathbb{R}^{d_{\text{model}} \times d_k}$
  - 输出投影：$W_O \in \mathbb{R}^{d_k \times d_{\text{model}}}$（多头时会略有调整）。

**单头 Self-Attention：**

$$
Q = X W_Q,\quad K = X W_K,\quad V = X W_V
$$

$$
\operatorname{Attn}(Q, K, V)
= \operatorname{softmax}\Big(\frac{QK^\top}{\sqrt{d_k}}\Big) V
$$

- 注意力矩阵 $A = \operatorname{softmax}(QK^\top/\sqrt{d_k}) \in \mathbb{R}^{L \times L}$。
- 行 $i$ 表示第 $i$ 个 token 对所有 token 的关注权重。

**多头 Self-Attention（MHA）的基本思想**：

- 把维度 $d_{\text{model}}$ 划分为 $h$ 个头，每头维度 $d_h = d_{\text{model}} / h$。
- 每个头都有自己的 $W_Q^{(i)}, W_K^{(i)}, W_V^{(i)}$。
- 各头独立算注意力，再拼接、线性映射回 $d_{\text{model}}$。

---

## 1. MHA（Multi-Head Attention）

**特点**：

- 每个 Query 头对应一对独立的 Key 头和 Value 头。
- **Q/K/V 的头数完全一样：** $h_Q = h_K = h_V = h$。
- **显存：** KV Cache 最大，因为要存每个头的完整 KV。

### 1.1 计算公式

设有 $h$ 个头，单头维度 $d_h = d_{\text{model}}/h$。

第 $i$ 个头：

$$
Q^{(i)} = X W_Q^{(i)},\quad K^{(i)} = X W_K^{(i)},\quad V^{(i)} = X W_V^{(i)},\quad Q^{(i)},K^{(i)},V^{(i)} \in \mathbb{R}^{L \times d_h}
$$

$$
\operatorname{head}_i = \operatorname{softmax}\Big(\frac{Q^{(i)} (K^{(i)})^\top}{\sqrt{d_h}}\Big) V^{(i)} \in \mathbb{R}^{L \times d_h}
$$

拼接所有头并输出：

$$
\operatorname{MHA}(X)
  = \operatorname{Concat}\big(\operatorname{head}_1, \dots, \operatorname{head}_h\big) W_O
  \in \mathbb{R}^{L \times d_{\text{model}}}
$$

复杂度（忽略常数与维度细节）：

- **计算复杂度**：$O(L^2 d_{\text{model}})$，主因是 $QK^\top$ 为 $L \times L$。
- **显存/KV Cache**： $O(L h d_h) = O(L d_{\text{model}})$。

### 1.2 参考实现（伪代码）

```python
def mha(x, num_heads, d_model):
    B, L, _ = x.shape
    d_h = d_model // num_heads

    # 生成多头 Q, K, V: [B, num_heads, L, d_h]
    q = (x @ Wq).view(B, L, num_heads, d_h).transpose(1, 2)
    k = (x @ Wk).view(B, L, num_heads, d_h).transpose(1, 2)
    v = (x @ Wv).view(B, L, num_heads, d_h).transpose(1, 2)

    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_h)  # [B, h, L, L]
    attn = softmax(scores, dim=-1)

    out = (attn @ v).transpose(1, 2).reshape(B, L, d_model)
    return out @ Wo
```

---

## 2. GQA（Grouped-Query Attention）

**核心想法：**

- Query 仍然保持细粒度（头数多），但 **K/V 的头数减少**，多个 Q 头共享同一组 KV。
- 设：
  - Query 头数 $h_Q = h$。
  - KV 头数 $h_{KV} = g$，通常 $g \ll h$。
  - 每组 Q 头数 $s = h / g$。
- **物理存储上：** KV 只存 $g$ 份，大幅节省 KV Cache。
- **计算时：** 通过逻辑复制/广播，让 KV 头数与 Q 头数对齐，再按 MHA 的方式算注意力。

### 2.1 计算公式

投影：

$$
Q = X W_Q \in \mathbb{R}^{L \times (h d_h)}
$$

把 Q 拆成 $h$ 个头：

$$
Q^{(i)} \in \mathbb{R}^{L \times d_h},\quad i = 1,\dots,h
$$

对 K/V，只产生 $g$ 个头：

$$
K^{(j)} = X W_K^{(j)},\quad V^{(j)} = X W_V^{(j)},\quad j = 1,\dots,g
$$

分组共享：第 $i$ 个 Q 头属于第 $j = \lfloor i / s \rfloor$ 组，使用对应的 $K^{(j)}, V^{(j)}$：

$$
\operatorname{head}_i
  = \operatorname{softmax}\Big(\frac{Q^{(i)} (K^{(j)})^\top}{\sqrt{d_h}}\Big) V^{(j)},\quad
  j = \Big\lfloor \frac{i}{s} \Big\rfloor
$$

最终仍然是：

$$
\operatorname{GQA}(X)
  = \operatorname{Concat}\big(\operatorname{head}_1, \dots, \operatorname{head}_h\big) W_O
$$

但 **存储 KV Cache 的头数**从 $h$ 变为 $g$，显存开销约为 MHA 的 $g/h$（例如 $h=64, g=8$，约为 1/8）。

### 2.2 形状对齐的直观代码

```python
def gqa(x, num_q_heads, num_kv_heads, d_model):
    B, L, _ = x.shape
    d_h = d_model // num_q_heads
    groups = num_q_heads // num_kv_heads  # 每组多少个 Q 头

    # Q: [B, h_q, L, d_h]
    q = (x @ Wq).view(B, L, num_q_heads, d_h).transpose(1, 2)

    # K, V 只有 g 个头: [B, g, L, d_h]
    k = (x @ Wk).view(B, L, num_kv_heads, d_h).transpose(1, 2)
    v = (x @ Wv).view(B, L, num_kv_heads, d_h).transpose(1, 2)

    # 关键：复制/广播 K, V 来对齐 Q 的头数
    k_aligned = k.repeat_interleave(groups, dim=1)  # [B, h_q, L, d_h]
    v_aligned = v.repeat_interleave(groups, dim=1)  # [B, h_q, L, d_h]

    scores = (q @ k_aligned.transpose(-2, -1)) / math.sqrt(d_h)
    attn = softmax(scores, dim=-1)

    out = (attn @ v_aligned).transpose(1, 2).reshape(B, L, d_model)
    return out @ Wo
```

**要点总结：**

- **物理存储上**：$Q \in \mathbb{R}^{B \times h \times L \times d_h}$，$K,V \in \mathbb{R}^{B \times g \times L \times d_h}$。
- **数学计算上**：通过 `repeat_interleave` 逻辑上变为 $B \times h \times L \times d_h$，再按 MHA 公式算。
- **优势**：KV Cache 的存储从 $O(L h d_h)$ 降到 $O(L g d_h)$，显存和带宽压力显著减小。

---

## 3. MLA（Multi-Head Latent Attention）

**核心特点（以 DeepSeek MLA 为例的抽象版）：**

- 对 **KV 先整体降维压缩**到一个小的“潜在空间” $d_{\text{latent}}$；
- 再从这个潜在空间中“解压”出多头的 Content KV；
- 位置（RoPE 等）信息不走压缩通道，而是单独建模；
- 显存极低：真正持久缓存的是压缩后的 latent 表示，而不是完整多头 KV。

### 3.1 符号与结构

设：

- 压缩维度：$d_{\text{latent}} \ll d_{\text{model}}$。
- 内容维度（每头）：$d_h$。
- 位置维度：$d_{\text{rope}}$。

**1）压缩 KV：**

$$
C = X W_{\text{down}}^{\text{kv}} \in \mathbb{R}^{L \times d_{\text{latent}}}
$$

这是 KV 在 latent 空间中的共享表示，也是推理时真正缓存的对象（KV Cache）。

**2）从 latent 解压 Content KV：**

$$
K_c = C W_{\text{up}}^{K} \in \mathbb{R}^{L \times (h d_h)},\quad
V_c = C W_{\text{up}}^{V} \in \mathbb{R}^{L \times (h d_h)}
$$

再拆成多头：

$$
K_c^{(i)}, V_c^{(i)} \in \mathbb{R}^{L \times d_h},\quad i = 1,\dots,h
$$

**3）位置 RoPE 通道（不压缩）：**

$$
Q_r = X W_Q^{\text{rope}} \in \mathbb{R}^{L \times (h d_{\text{rope}})},\quad
K_r = X W_K^{\text{rope}} \in \mathbb{R}^{L \times d_{\text{rope}}}
$$

通常会对 $Q_r, K_r$ 施加 RoPE 等位置编码，然后也拆分成多头。

**4）综合打分：** 将语义 Content 部分与位置 RoPE 部分分开计算再相加：

$$
\operatorname{score}^{(i)}
  = \frac{Q_c^{(i)} (K_c^{(i)})^\top}{\sqrt{d_h}}
  + \frac{Q_r^{(i)} (K_r^{(i)})^\top}{\sqrt{d_{\text{rope}}}}
$$

$$
A^{(i)} = \operatorname{softmax}(\operatorname{score}^{(i)}),\quad
\operatorname{head}_i = A^{(i)} V_c^{(i)}
$$

最后再拼接多头输出：

$$
\operatorname{MLA}(X)
  = \operatorname{Concat}\big(\operatorname{head}_1, \dots, \operatorname{head}_h\big) W_O
$$

### 3.2 伪代码示意

（逻辑示意，忽略具体 RoPE 实现细节）

```python
def mla(x, num_heads, d_latent, d_rope, d_model):
    B, L, _ = x.shape
    d_h = d_model // num_heads

    # 1. 压缩 KV 到 latent 空间
    c_kv = x @ W_down_kv  # [B, L, d_latent]

    # 2. 从 latent 解压出 Content K/V
    k_c = (c_kv @ W_up_k).view(B, L, num_heads, d_h)
    v_c = (c_kv @ W_up_v).view(B, L, num_heads, d_h)

    # 3. 位置通道（RoPE 专用）
    q_r = (x @ W_q_rope).view(B, L, num_heads, d_rope)
    k_r = (x @ W_k_rope).view(B, L, 1, d_rope)  # K 位置可按设计共享

    # 实际实现中还会对 q_r, k_r 做 RoPE 旋转
    q_c = (x @ W_q_content).view(B, L, num_heads, d_h)

    # 4. 打分：语义 + 位置
    q_c = q_c.transpose(1, 2)  # [B, h, L, d_h]
    k_c = k_c.transpose(1, 2)
    v_c = v_c.transpose(1, 2)
    q_r = q_r.transpose(1, 2)  # [B, h, L, d_rope]
    k_r = k_r.transpose(1, 2)  # [B, 1, L, d_rope] -> 视实现而定

    score_content = q_c @ k_c.transpose(-2, -1) / math.sqrt(d_h)
    score_pos = q_r @ k_r.transpose(-2, -1) / math.sqrt(d_rope)

    scores = score_content + score_pos
    attn = softmax(scores, dim=-1)

    out = (attn @ v_c).transpose(1, 2).reshape(B, L, d_model)
    return out @ Wo
```

**要点总结：**

- 压缩维度 $d_{\text{latent}}$ 很小，因此 **KV Cache 按 $L \times d_{\text{latent}}$ 存**，远小于传统 $L \times d_{\text{model}}$。
- 多头 KV 是从 latent 中按需解码出来的，更多是“算出来的临时量”。
- 位置通道专门处理 RoPE，避免直接对压缩向量做旋转而丢失精度。

---

## 4. Cross-Attention（交叉注意力）

**场景：**

- 多模态（文本-图像）、Encoder-Decoder（如机器翻译）、检索增强生成等。
- Query 来自“当前任务序列”（例如 Decoder），Key/Value 来自“外部上下文”（例如 Encoder 输出、检索向量）。

### 4.1 计算公式

设：

- 解码器当前序列：$X_{\text{dec}} \in \mathbb{R}^{L_1 \times d_{\text{model}}}$。
- 编码器/外部序列：$X_{\text{enc}} \in \mathbb{R}^{L_2 \times d_{\text{model}}}$。

则：

$$
Q = X_{\text{dec}} W_Q,\quad
K = X_{\text{enc}} W_K,\quad
V = X_{\text{enc}} W_V
$$

$$
\operatorname{CrossAttn}(X_{\text{dec}}, X_{\text{enc}})
 = \operatorname{softmax}\Big(\frac{QK^\top}{\sqrt{d_k}}\Big) V
$$

- 注意：注意力矩阵 $A \in \mathbb{R}^{L_1 \times L_2}$。
  - 行：Decoder token；
  - 列：Encoder token 或外部上下文 token。
- 多头版本与 MHA 完全类似，只是 Q, K, V 的来源不同。

### 4.2 伪代码示意

```python
def cross_attention(x_dec, x_enc):
    # x_dec: [B, L1, d]
    # x_enc: [B, L2, d]

    q = x_dec @ Wq  # [B, L1, d_k]
    k = x_enc @ Wk  # [B, L2, d_k]
    v = x_enc @ Wv  # [B, L2, d_v]

    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)  # [B, L1, L2]
    attn = softmax(scores, dim=-1)

    return attn @ v  # [B, L1, d_v]
```

---

## 5. Linear Transformer：把注意力复杂度从 $O(L^2)$ 变成 $O(L)$

在标准 Transformer 中，自注意力的计算复杂度主要来自 $QK^\top$：

- **计算复杂度**：$O(L^2 d_k)$，经常被简称为 $O(L^2)$。
- **显存与带宽**：注意力矩阵 $A \in \mathbb{R}^{L \times L}$ 需要显存，也需要大量读写。

Linear Transformer 的目标是：

- 用某种 **核函数 $\phi(\cdot)$** 近似 softmax，
- 利用矩阵乘法的**结合律**改变计算顺序，
- 把复杂度变成关于序列长度的 **线性**（$O(L)$）。

### 5.1 从 Softmax Attention 到 线性 Attention

标准 softmax 注意力可以写成：

$$
\operatorname{Attn}(Q,K,V)
  = \operatorname{softmax}\Big(\frac{QK^\top}{\sqrt{d_k}}\Big)V
$$

Linear Transformer 用一个正值核函数 $\phi(\cdot)$ 来近似 softmax：

$$
\forall x,\quad \phi(x) > 0
$$

将注意力写成“核注意力”的形式：

$$
A_{ij} \propto \phi(q_i)^\top \phi(k_j)
$$

于是：

$$
\operatorname{Attn}_{\text{lin}}(Q,K,V)
  = D^{-1} \big(\Phi_Q (\Phi_K^\top V)\big)
$$

其中：

- $\Phi_Q = \phi(Q) \in \mathbb{R}^{L \times d_k}$
- $\Phi_K = \phi(K) \in \mathbb{R}^{L \times d_k}$
- $D$ 是归一化因子，对每个 Query 位置：

$$
D = \operatorname{diag}\big(\Phi_Q (\Phi_K^\top \mathbf{1})\big)
$$

这里 $\mathbf{1} \in \mathbb{R}^{L}$ 是全 1 向量。

关键在于：

1. 先按时间维度累积：

$$
S_V = \Phi_K^\top V \in \mathbb{R}^{d_k \times d_v}
$$

2. 再对每个位置用 $\Phi_Q$ 左乘：

$$
\text{out} = D^{-1} (\Phi_Q S_V)
$$

- **复杂度**：$\Phi_K^\top V$ 是 $O(L d_k d_v)$，$\Phi_Q S_V$ 也是 $O(L d_k d_v)$，整体关于 $L$ 为线性。
- 在训练时，可以一次性并行完成；在推理时，可以递归/增量更新 $S_V$，表现得像 RNN。

### 5.2 伪代码示意

下面用一种常见选择 $\phi(x) = \operatorname{elu}(x) + 1$（确保大于 0）：

```python
def linear_attention(q, k, v):
    # q, k, v: [B, h, L, d_h]

    # 1. 施加核函数映射
    phi_q = elu(q) + 1  # [B, h, L, d_h]
    phi_k = elu(k) + 1  # [B, h, L, d_h]

    # 2. 先累积 KV 特征：不显式构造 [L, L] 注意力矩阵
    kv_state = phi_k.transpose(-2, -1) @ v  # [B, h, d_h, d_v]

    # 3. 计算分母（归一化项）：
    k_sum = phi_k.sum(dim=-2, keepdim=True)  # [B, h, 1, d_h]
    z = phi_q @ k_sum.transpose(-2, -1)      # [B, h, L, 1]

    # 4. 得到输出
    out = (phi_q @ kv_state) / z             # [B, h, L, d_v]
    return out
```

### 5.3 训练模式 vs 推理模式

- **训练（并行）**：
  - 整个序列一起算 $\Phi_Q, \Phi_K, S_V$，像普通 Transformer 一样高度向量化。
- **推理（递归/RNN 风格）**：
  - 把 $S_V$ 和 $k_\text{sum}$ 当成“隐藏状态”，每来一个新 token 就增量更新：

    $$
    S_V^{(t)} = S_V^{(t-1)} + \phi(k_t)^\top v_t
    $$

    $$
    k_\text{sum}^{(t)} = k_\text{sum}^{(t-1)} + \phi(k_t)
    $$

  - 输出：

    $$
    \text{out}_t = \frac{\phi(q_t) S_V^{(t)}}{\phi(q_t) (k_\text{sum}^{(t)})^\top}
    $$

  - 因此推理时，不需要存增长中的 KV Cache，只要存 $S_V$ 和 $k_\text{sum}$ 即可，显存与序列长度无关。

---

## 6. 小结对比

| 机制 | 谁共享谁 | KV Cache 大小（推理） | 计算复杂度（单层，自注意力部分） | 典型应用 |
| --- | --- | --- | --- | --- |
| **MHA** | 每头独立 Q/K/V | $O(L h d_h) \approx O(L d_{\text{model}})$ | $O(L^2 d_{\text{model}})$ | 标准 Transformer |
| **GQA** | 多个 Q 头共享同一组 KV 头 | $O(L g d_h)$，通常 $g \ll h$ | 计算仍是 $O(L^2)$，但带宽/显存更省 | Llama 3 等大模型 |
| **MLA** | 所有头共享同一 latent KV，再解码多头 | $O(L d_{\text{latent}})$，远小于 $O(L d_{\text{model}})$ | 计算略复杂但整体仍近似 $O(L^2)$，更省显存 | DeepSeek 系列等 |
| **Cross-Attn** | Q 来自序列 A，K/V 来自序列 B | 取决于上下文序列长度 $L_2$ | $O(L_1 L_2 d)$ | 多模态、Encoder-Decoder |
| **Linear Transformer** | 不改变 Q/K/V 归属，而是改变计算顺序 | 可只存状态（如 $S_V, k_\text{sum}$） | 关于长度为 $O(L)$ 的线性复杂度 | 超长上下文建模、RetNet/RWKV 等的思想来源 |

这样，你可以把它们统一理解为：

- **MHA**：最原始、最直接的“每头一套 KV”。
- **GQA**：在“头的维度”上做共享，减小 KV Cache 维度。
- **MLA**：在“通道维度”上压缩，再按需解码，同时分离位置与语义信息。
- **Cross-Attention**：让一个序列去“读”另一个序列的 KV。
- **Linear Transformer**：在“时间维度”上利用结合律改变计算顺序，把 $L^2$ 变成 $L$。
