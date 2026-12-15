"""全局配置：模型超参、词表标记、训练/解码参数、路径与设备。

所有模块统一从本文件读取配置，改这里即可，无需翻动各处代码。
"""
import torch

# ========== 1. 模型结构 ==========
d_model = 512       # 词向量及各层隐状态的维度
n_heads = 8         # 多头注意力的头数
n_layers = 6        # 编码器 / 解码器堆叠层数
d_k = 64            # 每个头 Key 的维度（= d_model / n_heads）
d_v = 64            # 每个头 Value 的维度（= d_model / n_heads）
d_ff = 2048         # 前馈网络隐层维度（通常为 4 * d_model）
dropout = 0.1       # dropout 概率，防止过拟合

# ========== 2. 词表与特殊标记 ==========
src_vocab_size = 32000   # 源语言（英语）词表大小
tgt_vocab_size = 32000   # 目标语言（中文）词表大小
padding_idx = 0          # <pad> 填充符
bos_idx = 2              # <bos> 句子开始符
eos_idx = 3              # <eos> 句子结束符

# ========== 3. 训练 ==========
batch_size = 32     # 每个批次的样本数
epoch_num = 5       # 训练总轮数
lr = 1e-4           # 学习率（使用 Noam 优化器时实际由其调度）

# ========== 4. 解码 ==========
max_len = 60        # beam search 生成的最大 token 数
beam_size = 3       # beam search 的束宽

# ========== 5. 数据 / 权重路径 ==========
data_dir = './data'
train_data_path = './data/json/train.json'
dev_data_path = './data/json/dev.json'
test_data_path = './data/json/test.json'
model_path = './weights/transformer_model.pth'
test_model_path = './run/train/exp/weights/best_bleu_21.47.pth'

# ========== 6. 设备 ==========
gpu_id = '0'        # 可见 GPU（配合 CUDA_VISIBLE_DEVICES）
device_id = [0]     # 多卡损失计算使用的 GPU 列表
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
