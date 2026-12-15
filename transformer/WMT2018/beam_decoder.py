"""束搜索（beam search）自回归解码。

    Beam          维护单条源句的 beam 状态（分数、回溯指针、已生成序列）
    beam_search   对一个 batch 的源句并行做束搜索，返回候选序列及分数
"""
import torch

from tools.data_loader import subsequent_mask


class Beam:
    """单条句子的 beam 状态：保留 beam_size 个候选，逐步扩展直到出现 EOS。"""

    def __init__(self, size, pad, bos, eos, device=False):
        self.size = size          # 束宽
        self._done = False        # 首个候选是否已生成 EOS
        self.PAD, self.BOS, self.EOS = pad, bos, eos

        self.scores = torch.zeros((size,), dtype=torch.float, device=device)  # 各候选累计分数
        self.all_scores = []      # 每步的分数快照
        self.prev_ks = []         # 每步：每个候选来自上一步的哪个 beam（回溯指针）

        # 每步生成的 token；初始为 [BOS, PAD, PAD, ...]
        self.next_ys = [torch.full((size,), self.PAD, dtype=torch.long, device=device)]
        self.next_ys[0][0] = self.BOS

    @property
    def done(self):
        return self._done

    def get_current_state(self):
        """当前步所有候选的序列，形状 (beam, cur_len)。"""
        return self.get_tentative_hypothesis()

    def get_current_origin(self):
        """当前步的回溯指针。"""
        return self.prev_ks[-1]

    def advance(self, word_logprob):
        """用下一步的词概率更新 beam，返回是否已结束。"""
        num_words = word_logprob.size(1)

        # 累计分数：首步直接取第 0 行的概率，之后加上各自的历史分数
        if len(self.prev_ks) > 0:
            beam_lk = word_logprob + self.scores.unsqueeze(1).expand_as(word_logprob)
        else:
            beam_lk = word_logprob[0]

        # 展平后取分数最高的 size 个
        flat_beam_lk = beam_lk.view(-1)
        best_scores, best_ids = flat_beam_lk.topk(self.size, 0, True, True)

        self.all_scores.append(self.scores)
        self.scores = best_scores

        # best_ids 是 (beam × word) 展平后的下标，反推出来自哪个 beam、哪个词
        prev_k = best_ids // num_words
        self.prev_ks.append(prev_k)
        self.next_ys.append(best_ids - prev_k * num_words)

        # 结束条件：分数最高的候选生成了 EOS
        if self.next_ys[-1][0].item() == self.EOS:
            self._done = True
            self.all_scores.append(self.scores)
        return self._done

    def sort_scores(self):
        """按分数降序排序，返回 (分数, 对应下标)。"""
        return torch.sort(self.scores, 0, True)

    def get_the_best_score_and_idx(self):
        scores, ids = self.sort_scores()
        return scores[1], ids[1]

    def get_tentative_hypothesis(self):
        """当前步各候选的序列；首步只有 BOS，之后回溯构造完整序列。"""
        if len(self.next_ys) == 1:
            return self.next_ys[0].unsqueeze(1)
        _, keys = self.sort_scores()
        hyps = [[self.BOS] + self.get_hypothesis(k) for k in keys]
        return torch.LongTensor(hyps)

    def get_hypothesis(self, k):
        """沿回溯指针还原第 k 个候选的完整 token 序列（id 列表）。"""
        hyp = []
        for j in range(len(self.prev_ks) - 1, -1, -1):
            hyp.append(self.next_ys[j + 1][k])
            k = self.prev_ks[j][k]
        return list(map(lambda x: x.item(), hyp[::-1]))


def beam_search(model, src, src_mask, max_len, pad, bos, eos, beam_size, device):
    """对一个 batch 的源句并行做束搜索。

    Returns:
        all_hyp: [[句1的 n_best 条候选], [句2的 ...], ...]，每条候选是 token id 列表
        all_scores: 对应候选的分数
    """
    def get_inst_idx_to_tensor_position_map(inst_idx_list):
        """建立 样本id → tensor 中位置 的映射。"""
        return {inst_idx: pos for pos, inst_idx in enumerate(inst_idx_list)}

    def collect_active_part(beamed_tensor, curr_active_inst_idx, n_prev_active_inst, n_bm):
        """从张量中取出仍活跃样本对应的部分（已完成的样本不再参与解码）。"""
        _, *d_hs = beamed_tensor.size()
        n_curr_active_inst = len(curr_active_inst_idx)
        new_shape = (n_curr_active_inst * n_bm, *d_hs)  # 活跃样本 × beam × 其余维度

        beamed_tensor = beamed_tensor.view(n_prev_active_inst, -1)
        beamed_tensor = beamed_tensor.index_select(0, curr_active_inst_idx)
        return beamed_tensor.view(*new_shape)

    def collate_active_info(src_enc, src_mask, inst_idx_to_position_map, active_inst_idx_list):
        """筛出活跃样本的编码器输出、mask，并重建位置映射。"""
        n_prev_active_inst = len(inst_idx_to_position_map)
        active_inst_idx = [inst_idx_to_position_map[k] for k in active_inst_idx_list]
        active_inst_idx = torch.LongTensor(active_inst_idx).to(device)

        active_src_enc = collect_active_part(src_enc, active_inst_idx, n_prev_active_inst, beam_size)
        active_src_mask = collect_active_part(src_mask, active_inst_idx, n_prev_active_inst, beam_size)
        active_map = get_inst_idx_to_tensor_position_map(active_inst_idx_list)
        return active_src_enc, active_src_mask, active_map

    def beam_decode_step(inst_dec_beams, len_dec_seq, enc_output, inst_idx_to_position_map, n_bm):
        """单步解码：预测下一个词、更新各 beam，返回仍活跃的样本 id 列表。"""
        def prepare_beam_dec_seq(inst_dec_beams, len_dec_seq):
            # 收集所有未完成 beam 的当前序列 → (活跃样本×beam, dec_len)
            dec_partial_seq = [b.get_current_state() for b in inst_dec_beams if not b.done]
            dec_partial_seq = torch.stack(dec_partial_seq).to(device)
            return dec_partial_seq.view(-1, len_dec_seq)

        def predict_word(dec_seq, enc_output, n_active_inst, n_bm):
            # 解码器前向 → 取最后一位的隐藏状态 → 投影到词表
            out = model.decode(enc_output, src_mask, dec_seq,
                               subsequent_mask(dec_seq.size(1)).type_as(src.data))
            word_logprob = model.generator(out[:, -1])
            return word_logprob.view(n_active_inst, n_bm, -1)

        def collect_active_inst_idx_list(inst_beams, word_prob, inst_idx_to_position_map):
            active = []
            for inst_idx, inst_position in inst_idx_to_position_map.items():
                is_complete = inst_beams[inst_idx].advance(word_prob[inst_position])
                if not is_complete:   # 首候选已 EOS 的样本不再继续
                    active.append(inst_idx)
            return active

        n_active_inst = len(inst_idx_to_position_map)
        dec_seq = prepare_beam_dec_seq(inst_dec_beams, len_dec_seq)
        word_logprob = predict_word(dec_seq, enc_output, n_active_inst, n_bm)
        return collect_active_inst_idx_list(inst_dec_beams, word_logprob, inst_idx_to_position_map)

    def collect_hypothesis_and_scores(inst_dec_beams, n_best):
        """汇总每条源句的 n_best 条候选及其分数。"""
        all_hyp, all_scores = [], []
        for beam in inst_dec_beams:
            scores, tail_idxs = beam.sort_scores()
            all_scores.append(scores[:n_best])
            all_hyp.append([beam.get_hypothesis(i) for i in tail_idxs[:n_best]])
        return all_hyp, all_scores

    with torch.no_grad():
        # 1. 编码源序列（只编码一次）
        src_enc = model.encode(src, src_mask)

        # 2. 为 beam 复制编码器输出与 mask：batch×beam 展平到 batch 维
        n_best = beam_size
        batch_size, sent_len, h_dim = src_enc.size()
        src_enc = src_enc.repeat(1, beam_size, 1).view(batch_size * beam_size, sent_len, h_dim)
        src_mask = src_mask.repeat(1, beam_size, 1).view(batch_size * beam_size, 1, src_mask.size(-1))

        # 3. 每条源句一个 Beam 对象
        inst_dec_beams = [Beam(beam_size, pad, bos, eos, device) for _ in range(batch_size)]
        active_inst_list = list(range(batch_size))
        inst_idx_to_position_map = get_inst_idx_to_tensor_position_map(active_inst_list)

        # 4. 逐步解码，直到达到 max_len 或所有样本都生成 EOS
        for len_dec_seq in range(1, max_len + 1):
            active_inst_list = beam_decode_step(
                inst_dec_beams, len_dec_seq, src_enc, inst_idx_to_position_map, beam_size)
            if not active_inst_list:
                break
            # 剔除已完成样本，缩小后续计算量
            src_enc, src_mask, inst_idx_to_position_map = collate_active_info(
                src_enc, src_mask, inst_idx_to_position_map, active_inst_list)

    return collect_hypothesis_and_scores(inst_dec_beams, n_best)
