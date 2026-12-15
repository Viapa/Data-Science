import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import config

# 定义GPU设备
DEVICE = config.device


class Embeddings(nn.Module):
    """
    将输入的离散词索引转换为连续的向量表示（词嵌入层构建）
    """

    def __init__(self, d_model, vocab):
        super(Embeddings, self).__init__()
        # 查表矩阵：shape = (vocab, d_model)
        # 第 i 行就是词表中第 i 个词的 d_model 维向量，初始化约服从 N(0, 1)
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model  # 存下来，forward 里缩放要用

    def forward(self, x):
        # x: (B, S)，每个元素是词的整数 id
        embedded = self.lut(x)  # 查表 → (B, S, d_model)

        # 乘以 sqrt(d_model)：把 embedding 的方差放大到约 d_model 量级
        # 这样它和后面位置编码（sin/cos 输出在 [-1,1]）的尺度更匹配，
        # 避免位置信息被淹没，也利于后续层的训练稳定
        return embedded * math.sqrt(self.d_model)
        # 输出 shape: (B, S, d_model)


class PositionalEncoding(nn.Module):
    """
    为每个输入位置添加一个唯一的位置编码（位置编码层构建）
    并将位置编码添加到词向量中
    """

    def __init__(self, d_model, dropout_p=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout_p)

        # ---------- 1. 建全零位置矩阵 ----------
        pe = torch.zeros(max_len, d_model)  # (max_len, d_model)
        # 行号 = 位置下标，列号 = 特征维度

        # ---------- 2. 位置下标列向量 ----------
        position = torch.arange(0., max_len)  # (max_len,)
        position = position.unsqueeze(1)  # (max_len, 1)
        # unsqueeze(1) 是为了和 div_term 广播出 (max_len, d_model/2)

        # ---------- 3. 频率系数 div_term ----------
        # arange(0, d_model, 2) → 偶数下标 0,2,4,...,d_model-2，共 d_model/2 个
        even_idx = torch.arange(0., d_model, 2)  # (d_model/2,)

        # 原式：1 / 10000^(2i/d_model) = exp(2i/d_model * -ln10000)
        div_term = even_idx / d_model  # (d_model/2,)
        div_term = div_term * (-math.log(10000.0))  # (d_model/2,)
        div_term = torch.exp(div_term)  # (d_model/2,)
        # div_term[i] = 1 / 10000^(2i/d_model)，即第 i 对维度共用的频率系数

        # ---------- 4. 计算角度 θ = pos / 10000^(2i/d_model) ----------
        angle = position * div_term  # (max_len,1) * (d_model/2,) → 广播 → (max_len, d_model/2)

        # ---------- 5. 按奇偶【特征维】填入 sin / cos ----------
        # 注意：0::2 和 1::2 取的是矩阵的偶数列 / 奇数列，
        # 即"偶数维度 / 奇数维度"，不是"偶数位置 / 奇数位置"——位置由行号决定
        pe[:, 0::2] = torch.sin(angle)  # 偶数列 (0,2,4,...) 填 sin
        pe[:, 1::2] = torch.cos(angle)  # 奇数列 (1,3,5,...) 填 cos
        # 每一对 (2i, 2i+1) 共享同一个 angle[:, i]

        # ---------- 6. 加 batch 维 ----------
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        # 第 0 维占好 batch 位置，实际 batch 扩展靠相加时的广播完成

        # ---------- 7. 注册为 buffer ----------
        self.register_buffer('pe', pe)
        # 随 model.to(DEVICE) 自动搬设备；不是 Parameter，不参与梯度更新

    def forward(self, x):
        # x: (B, S, d_model)，来自 Embeddings
        S = x.size(1)  # 当前批次的实际序列长度

        pe_slice = self.pe[:, :S]  # (1, max_len, d_model) → (1, S, d_model)
        # 只取前 S 个位置；若 S < max_len，多余的预计算位置用不到

        x = x + pe_slice  # (B,S,d) + (1,S,d) → 广播 → (B,S,d)
        # 每个 batch 共享同一份位置编码，无需复制内存

        return self.dropout(x)  # (B, S, d_model)，形状不变


def clones(module, N):
    """生成 N 个结构相同但权重独立的深拷贝（对应源码里的 clones）。"""
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


def attention(query, key, value, mask=None, dropout=None):
    """缩放点积注意力：softmax(QKᵀ/√d_k) V。"""
    d_k = query.size(-1)  # 每个头的维度
    scores = torch.matmul(query, key.transpose(-2, -1))  # (B,h,S,d_k)@(B,h,d_k,S) → (B,h,S,S)
    scores = scores / math.sqrt(d_k)  # 缩放，防止 softmax 饱和

    if mask is not None:  # mask: (B,1,S,S) 或 (B,1,1,S)
        scores = scores.masked_fill(mask == 0, -1e9)  # 被遮蔽处 → softmax 后≈0

    p_attn = F.softmax(scores, dim=-1)  # 沿 key 维归一化 → (B,h,S,S)
    if dropout is not None:
        p_attn = dropout(p_attn)  # 注意力权重的 dropout
    return torch.matmul(p_attn, value), p_attn  # 输出 (B,h,S,d_k)，权重 (B,h,S,S)


class MultiHeadedAttention(nn.Module):
    """定义多头注意力机制"""

    def __init__(self, h, d_model, dropout=0.1):
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0  # d_model 必须能被 h 整除
        self.d_k = d_model // h  # 每个头的维度（被动推导出来的），残差连接是"必要条件"，而 d_k = d_model/h 是满足这个条件的"最经济选择"。
        self.h = h  # 头的数量（唯一自由定义的超参）

        # 4 个独立的 d_model→d_model 线性层：
        # [0]=W^Q, [1]=W^K, [2]=W^V, [3]=W^O（拼接后的输出投影）
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None  # 保存注意力权重，便于可视化
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        # ---------- 0. mask 扩维 ----------
        if mask is not None:
            # 原 mask (B,S) 或 (B,1,S) → (B,1,S)/(B,1,1,S)
            # 第 1 维的 1 会广播到 h 个头，所有头共用同一掩码
            mask = mask.unsqueeze(1)

        nbatches = query.size(0)  # B

        # ---------- 1. 线性投影 + 拆成多头 ----------
        # 源码用列表推导一次性处理 Q/K/V，这里逐条展开，含义完全相同。
        # 每一步：投影 (B,S,d_model) → view 切块 (B,S,h,d_k) → transpose 换轴 (B,h,S,d_k)

        q = self.linears[0](query)  # W^Q x → (B, S, d_model)
        q = q.view(nbatches, -1, self.h, self.d_k)  # 把 d_model 切成 (h, d_k) → (B, S, h, d_k)
        q = q.transpose(1, 2)  # head 轴提到 seq 前 → (B, h, S, d_k)

        k = self.linears[1](key)  # W^K x → (B, S, d_model)
        k = k.view(nbatches, -1, self.h, self.d_k)  # → (B, S, h, d_k)
        k = k.transpose(1, 2)  # → (B, h, S, d_k)

        v = self.linears[2](value)  # W^V x → (B, S, d_model)
        v = v.view(nbatches, -1, self.h, self.d_k)  # → (B, S, h, d_k)
        v = v.transpose(1, 2)  # → (B, h, S, d_k)

        # ---------- 2. h 个头并行计算注意力 ----------
        x, self.attn = attention(q, k, v, mask=mask, dropout=self.dropout)
        # x: (B, h, S, d_k) —— h 个头各自的输出
        # self.attn: (B, h, S, S) —— 注意力权重矩阵

        # ---------- 3. 拼接多头，还原到 d_model ----------
        x = x.transpose(1, 2)  # (B, h, S, d_k) → (B, S, h, d_k)
        x = x.contiguous()  # transpose 只改 stride，需重排成连续内存
        x = x.view(nbatches, -1, self.h * self.d_k)  # 合并末两维 → (B, S, d_model)

        # ---------- 4. 输出投影 W^O 与 之前相乘的结果矩阵 ----------
        return self.linears[-1](x)  # (B, S, d_model)，与输入 x 同形


class LayerNorm(nn.Module):
    """定义层归一化部分"""

    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        # 两个可学习参数，形状都是 (features,)，即每个特征维各一个
        self.a_2 = nn.Parameter(torch.ones(features))  # 增益 gain，初始为 1
        self.b_2 = nn.Parameter(torch.zeros(features))  # 偏置 bias，初始为 0
        self.eps = eps  # 防除零的平滑项

    def forward(self, x):
        # x: (B, S, features)，通常 features = d_model

        # ---------- 1. 沿最后一维（特征维）算统计量 ----------
        mean = x.mean(dim=-1, keepdim=True)  # (B, S, features) → (B, S, 1)
        std = x.std(dim=-1, keepdim=True)  # (B, S, features) → (B, S, 1)
        # keepdim=True 保留那一维为 1，稍后才能广播回原形状

        # ---------- 2. 标准化：减均值、除标准差 ----------
        # Layer-Norm公式: y = a * (x - mean) / sqrt(std ^ 2 + eps) + b
        x_centered = x - mean  # (B,S,features) - (B,S,1) → 广播
        x_scaled = x_centered / torch.sqrt(std ** 2 + self.eps)
        # 分母 = sqrt(方差 + eps)；eps 防止标准差为 0 时除零

        # ---------- 3. 可学习的缩放与平移 ----------
        output = self.a_2 * x_scaled + self.b_2  # (features,) 广播到 (B,S,features)
        return output


class PositionwiseFeedForward(nn.Module):
    """定义attention后的前馈神经网络"""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        # 升维层：d_model → d_ff（论文里 d_ff 通常取 4*d_model）
        self.w_1 = nn.Linear(d_model, d_ff)
        # 降维层：d_ff → d_model，把维度压回，与输入同形
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        # x: (B, S, d_model)

        # ---------- 1. 升维 ----------
        hidden = self.w_1(x)  # (B, S, d_model) → (B, S, d_ff)

        # ---------- 2. 非线性激活（逐元素，形状不变） ----------
        activated = F.relu(hidden)  # (B, S, d_ff)

        # ---------- 3. dropout（训练时随机置零，形状不变） ----------
        dropped = self.dropout(activated)  # (B, S, d_ff)

        # ---------- 4. 降维回 d_model ----------
        output = self.w_2(dropped)  # (B, S, d_ff) → (B, S, d_model)
        return output


class SublayerConnection(nn.Module):
    """
    SublayerConnection的作用就是把Multi-Head Attention和Feed Forward层
    用 Pre-LN 方式包装子层：先对输入 x 做 LayerNorm，再送入子层，
    最后把子层输出与【原始输入 x】残差相加。sublayer 是单参数可调用对象。
    """

    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)  # 入口归一化（Pre-LN 的关键）
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, sublayer):
        # x: (B, S, d_model)
        # sublayer: 一个"可调用对象"，接受一个张量、返回一个同形张量

        # ---------- 1. 入口归一化 ----------
        normed = self.norm(x)  # (B, S, d_model)

        # ---------- 2. 调用子层 ----------
        out = sublayer(normed)  # (B, S, d_model)

        # ---------- 3. dropout ----------
        out = self.dropout(out)  # (B, S, d_model)

        # ---------- 4. 残差相加：用原始 x，不是 normed ----------
        return x + out  # (B, S, d_model)


class EncoderLayer(nn.Module):
    """定义单层编码器部分"""

    def __init__(self, size, self_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn  # MultiHeadedAttention 实例
        self.feed_forward = feed_forward  # PositionwiseFeedForward 实例

        # clones 生成 2 个【权重独立】的 SublayerConnection：
        # [0] 包注意力，[1] 包 FFN，各自的 LayerNorm(a_2,b_2) 和 Dropout 互不共享
        self.sublayer = clones(SublayerConnection(size, dropout), 2)

        self.size = size  # = d_model，供 Encoder 顶层构造 final norm

    def forward(self, x, mask):
        # x: (B, S, d_model)；mask: 只给注意力用

        # ---------- 子层 1：多头自注意力 + Add & Norm ----------
        # lambda z: ... 把四参数的 attn 适配成单参数 sublayer
        x = self.sublayer[0](x, lambda z: self.self_attn(z, z, z, mask))
        # 输出仍在 (B, S, d_model)，直接覆盖 x 作为下一层输入

        # ---------- 子层 2：前馈网络 + Add & Norm ----------
        # FFN 本来就是单入单出，直接传模块本身（nn.Module 天然 callable）
        x = self.sublayer[1](x, self.feed_forward)
        # (B, S, d_model)

        return x


class Encoder(nn.Module):
    """多层编码器堆叠"""

    def __init__(self, layer, N):
        super(Encoder, self).__init__()
        # layer 是一个【模板】EncoderLayer 实例，N=6
        self.layers = clones(layer, N)  # 深拷贝出 6 个参数【互相独立】的 EncoderLayer
        self.norm = LayerNorm(layer.size)  # final norm，layer.size = d_model

    def forward(self, x, mask):
        # x: (B, S, d_model)
        for layer in self.layers:
            x = layer(x, mask)  # 每层输出同形，直接喂给下一层
        return self.norm(x)  # (B, S, d_model), 在输出交给解码器之前，要做一次总体的 LayerNorm


class DecoderLayer(nn.Module):
    """定义单层解码器"""

    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        super().__init__()
        self.size = size
        self.self_attn = self_attn  # 带因果掩码的自注意力
        self.src_attn = src_attn  # 交叉注意力（对编码器输出做 attention）
        self.feed_forward = feed_forward

        # 3 个权重独立的 SublayerConnection：自注意力 / 交叉注意力 / FFN
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask, tgt_mask):
        # x: (B, S_t, d_model)  解码器自身输入
        # memory: (B, S_s, d_model)  编码器最终输出
        m = memory

        # ---------- 子层 0：masked 自注意力 ----------
        # Q=K=V 都来自解码器自身；tgt_mask 遮蔽"未来"位置（因果掩码）
        x = self.sublayer[0](x, lambda z: self.self_attn(z, z, z, tgt_mask))

        # ---------- 子层 1：交叉注意力 ----------
        # Q 来自解码器，K/V 来自编码器 memory；src_mask 遮蔽源端 padding
        x = self.sublayer[1](x, lambda z: self.src_attn(z, m, m, src_mask))

        # ---------- 子层 2：前馈网络 ----------
        return self.sublayer[2](x, self.feed_forward)
        # 输出 (B, S_t, d_model)


class Decoder(nn.Module):
    """多层解码器堆叠"""

    def __init__(self, layer, N):
        super().__init__()
        self.layers = clones(layer, N)  # N=6 个权重独立的 DecoderLayer
        self.norm = LayerNorm(layer.size)  # final norm，layer.size = d_model

    def forward(self, x, memory, src_mask, tgt_mask):
        # x: (B, S_t, d_model)           解码器输入
        # memory: (B, S_s, d_model)      编码器输出（只读）
        # src_mask: (B, 1, S_s)          源端 padding
        # tgt_mask: (B, S_t, S_t)        目标端 padding + causal
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)  # (B, S_t, d_model)，这里输出也需要做norm


class Generator(nn.Module):
    """把解码器隐藏状态投影成词表概率（模型输出端）"""

    def __init__(self, d_model, vocab):
        super().__init__()
        # 投影层：把 d_model 维的隐藏状态映射到词表大小
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        # x: (B, S_t, d_model)
        logits = self.proj(x)  # (B, S_t, vocab) 未归一化的分数
        return F.log_softmax(logits, dim=-1)  # 沿词表维做 log-softmax → (B, S_t, vocab)


class Transformer(nn.Module):
    """顶层容器：把编码器、解码器、两端嵌入、输出层组装成一个可被调用的模型。

    数据流：src → encode() → memory → decode() → 隐藏状态
    注意：generator 不接在 forward 末尾（原因见后文），训练/推理时单独调用。
    """

    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        super().__init__()
        self.encoder = encoder  # 6 层 Encoder 堆叠 + final norm
        self.decoder = decoder  # 6 层 Decoder 堆叠 + final norm
        self.src_embed = src_embed  # 源端：Embedding + 位置编码
        self.tgt_embed = tgt_embed  # 目标端：Embedding + 位置编码
        self.generator = generator  # Linear + log_softmax，输出端（不在 forward 里用）

    def encode(self, src, src_mask):
        # src: (B, S_s) 源词 id → 查表加位置编码 → (B, S_s, d_model)
        embedded = self.src_embed(src)
        # 过 6 层编码器 + final norm → (B, S_s, d_model)，这就是 memory
        memory = self.encoder(embedded, src_mask)
        return memory

    def decode(self, memory, src_mask, tgt, tgt_mask):
        # tgt: (B, S_t) 目标词 id → 查表加位置编码 → (B, S_t, d_model)
        embedded = self.tgt_embed(tgt)
        # 过 6 层解码器 + final norm → (B, S_t, d_model)
        # 每层交叉注意力的 K/V 都来自传入的 memory
        hidden = self.decoder(embedded, memory, src_mask, tgt_mask)
        return hidden  # 返回隐藏状态，不是词表概率

    def forward(self, src, tgt, src_mask, tgt_mask):
        memory = self.encode(src, src_mask)  # ① 先编码源序列
        return self.decode(memory, src_mask, tgt, tgt_mask)  # ② 再解码得到隐藏状态


def make_model(src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1):
    """模型工厂：造零件 → 组装 → 初始化 → 搬设备，返回完整 Transformer。"""
    c = copy.deepcopy  # 别名：深拷贝，每个副本参数独立，不共享

    # ---------- 第 1 步：造 3 个"模板"（超参只在这里写一次） ----------
    # 模板本身不直接进模型，只作为 c() 复制的模具
    attn = MultiHeadedAttention(h, d_model)  # 多头注意力
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)  # 前馈网络
    position = PositionalEncoding(d_model, dropout)  # 位置编码

    # ---------- 第 2 步：组装编码器 ----------
    # EncoderLayer 需要 1 个注意力 + 1 个 FFN，各复制一份
    encoder_layer = EncoderLayer(d_model, c(attn), c(ff), dropout)
    # Encoder 内部 clones 再把这一层复制 N=6 份 → 6 层参数互相独立
    encoder = Encoder(encoder_layer, N)

    # ---------- 第 3 步：组装解码器 ----------
    # DecoderLayer 需要 2 个注意力（自注意力 + 交叉注意力）+ 1 个 FFN
    # 两个 c(attn) 必须各自复制：用途不同，权重不能共享
    decoder_layer = DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout)
    decoder = Decoder(decoder_layer, N)

    # ---------- 第 4 步：造两端的嵌入层（词嵌入 + 位置编码串起来） ----------
    # 源端和目标端各需一份独立的 position 副本
    src_embed = nn.Sequential(Embeddings(d_model, src_vocab), c(position))
    tgt_embed = nn.Sequential(Embeddings(d_model, tgt_vocab), c(position))

    # ---------- 第 5 步：造输出端 + 总装 ----------
    generator = Generator(d_model, tgt_vocab)
    model = Transformer(encoder, decoder, src_embed, tgt_embed, generator)

    # ---------- 第 6 步：参数初始化 ----------
    # 只初始化权重矩阵（dim>1），跳过 1 维的 bias
    # Embedding 的 2 维查表也会被 Xavier 覆盖；position 是 buffer 不受影响
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    # to() 会递归作用于所有子模块，只在最后调一次即可
    return model.to(DEVICE)
