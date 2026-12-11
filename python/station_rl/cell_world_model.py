# python/station_rl/cell_world_model.py
"""场景通用世界模型:动作即图边,状态即自动网格化的单元图。

与 world_model.py 的关系
------------------------
world_model.py 是 P1 修好的**旧版**:204 维扁平 obs + 定长 one-hot 动作 +
手工语义分区的布局图。它的四道门都过了,但那是样本内、且动作被截成 agent-0。
本模块是场景通用的替代品,旧版保留作对照与溯源,不动它。

三条红线(见 docs/superpowers/plans/2026-08-15-wm-data-collection-design.md)
------------------------------------------------------------------------
R1 无场景固定维度
    没有 `n_actions`,没有 204。动作不是向量,是 sign->exit 的**有向边**;
    出口数、牌数、单元数全部由输入图自己决定。
R2 离散化自动生成
    单元来自场地包围盒的固定 5 m 网格,不依赖手画分区;邻接权重是 navmesh
    绕行比(薄墙占的面积可忽略,切断的是连通性)。
R3 置换等变
    R-GCN 的消息传递对节点编号置换等变;逆动力学是"按节点预测边"
    (每块牌在**本布局**的出口上做 masked softmax),牌数变了不改任何形状。

为什么动作必须是边(F1)
----------------------
旧版把 8 维联合动作截成 agent-0,转移在数学上就不是函数了:一个 (z, a₀) 对应
4⁷ 种真实联合动作、4⁷ 个不同的 z',最优拟合只能取平均 —— 把动作的因果效应
平均掉。这是 action_sensitivity 长期为 0 的一阶原因。改成边之后整条联合动作
都进了图,且不引入任何随牌数变化的张量维度。

尺度约束(承接 P1 的结论)
------------------------
潜变量尺度自由是坍缩与发散的**同一个**病根:目标被 detach 但仍与在线网络共享
参数,模型既可以缩成常量、也可以炸到无穷,两者损失都趋 0。所以 z 一律过
LayerNorm(抗发散),再加 VICReg 方差铰链(抗坍缩 —— LayerNorm 是逐样本的,
挡不住"所有样本输出同一个向量")。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from station_rl.cell_state import (DENS_COL, EXIT_EVAC_COL, EXIT_QUEUE_COL,
                                   EXIT_THR_COL,
                                   EXIT_WIDTH_COL, KIN_COLS, MAX_EXITS,
                                   POS_COLS, SPECIFIC_FLOW, _DENSITY_NORM,
                                   N_CELL_RELATIONS, cell_node_feat_dim,
                                   cells_to_graph, coarse_structure,
                                   collate_cell_graphs, set_action_edges,
                                   static_only_nodes)


class CellRGCN(nn.Module):
    """2 层 R-GCN,返回逐节点表征与掩码 SUM 池化。

    SUM 而非 MEAN:节点数本身是信息(把一个空间一分为二必须改变输出)。MEAN 对
    节点数免疫,那是旧版三重信号冲刷之一。

    keep_scale(F1):**LayerNorm 近似正标量不变** —— LN(N·v̄) ≈ LN(v̄),只差 eps 带来
    的 ~7e-4 相对残差(实测,见 test_layout_channel_fixpack)。各节点表征相近时,SUM
    里的节点数这个乘性因子几乎被约干净,上面那句"SUM 而非 MEAN"的设计意图被自己
    后面的 pool_norm 抵消。实测线性探针从 c 读场地单元数 R²=0.085。
    打开后读出改成 `[SUM/√N, MEAN, log N] -> Linear`:尺度以**方向**的形式进入,
    后续的 LayerNorm 只归一整体长度、不再抹掉它。
    """

    def __init__(self, node_feat_dim: int, hidden: int,
                 n_relations: int = N_CELL_RELATIONS, layers: int = 2,
                 keep_scale: bool = False, coarse_k: int = 0):
        super().__init__()
        self.inp = nn.Linear(node_feat_dim, hidden)
        self.msg = nn.ModuleList([nn.Linear(hidden, hidden)
                                  for _ in range(n_relations)])
        self.upd = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                          nn.Linear(hidden, hidden)) for _ in range(layers)])
        # SUM 池化的量级随节点数增长(384 个单元),不归一会把下游 GRU 推饱和。
        self.pool_norm = nn.LayerNorm(hidden)
        self.keep_scale = bool(keep_scale)
        if keep_scale:
            self.pool_proj = nn.Linear(2 * hidden + 1, hidden)
        # F3 多尺度:每一层细消息传递后,在 k×k 粗块图上再传一轮再播回来。
        self.coarse_k = int(coarse_k)
        if self.coarse_k > 0:
            self.c_msg = nn.ModuleList([nn.Linear(hidden, hidden)
                                        for _ in range(layers)])
            self.c_out = nn.ModuleList([nn.Linear(hidden, hidden)
                                        for _ in range(layers)])

    def _coarse_round(self, h, li, block, n_blocks, cedge):
        """块内均值 -> 块间传一跳 -> 播回节点。h: [B*N,H] -> 同形状增量。"""
        H = h.shape[-1]
        valid = block >= 0
        bidx = torch.where(valid, block, torch.zeros_like(block))
        w = valid.to(h.dtype).unsqueeze(-1)
        acc = torch.zeros(n_blocks, H, dtype=h.dtype, device=h.device)
        acc.index_add_(0, bidx, h * w)
        cnt = torch.zeros(n_blocks, 1, dtype=h.dtype, device=h.device)
        cnt.index_add_(0, bidx, w)
        hc = acc / cnt.clamp(min=1.0)
        m = self.c_msg[li](hc)
        agg = torch.zeros_like(hc).index_add_(0, cedge[1], m[cedge[0]])
        back = self.c_out[li](torch.relu(hc + agg))
        return back[bidx] * w        # 填充节点拿 0,不被粗块反向污染

    def _agg(self, h, edge_index, edge_type, edge_weight):
        msgs = torch.stack([m(h) for m in self.msg])       # [R, B*N, H]
        m = msgs[edge_type, edge_index[0]] * edge_weight.unsqueeze(-1)
        return torch.zeros_like(h).index_add_(0, edge_index[1], m)

    def nodes(self, batch: dict):
        """-> (h 扁平 [B*N,H], B, N)。供不同的读出方式复用同一次消息传递。"""
        nodes = torch.as_tensor(batch["nodes"])
        B, N, _ = nodes.shape
        ei = torch.as_tensor(batch["edge_index"])
        et = torch.as_tensor(batch["edge_type"])
        ew = torch.as_tensor(batch["edge_weight"], dtype=nodes.dtype)
        cst = None
        if self.coarse_k > 0:
            if "grid_iz" not in batch:
                raise KeyError(
                    "coarse_k>0 但 batch 里没有 grid_iz —— 这一批是用旧版 "
                    "collate 或手搭的 dict 建的。宁可报错也不要静默退化成"
                    "单尺度:那会让 F3 的实验结果看着像'加了粗化仍无效'。")
            block, n_blocks, cedge = coarse_structure(
                np.asarray(batch["grid_iz"]), np.asarray(batch["grid_ix"]),
                self.coarse_k)
            cst = (torch.as_tensor(block), n_blocks, torch.as_tensor(cedge))
        h = torch.relu(self.inp(nodes)).reshape(B * N, -1)
        for li, layer in enumerate(self.upd):
            h = torch.relu(layer(h + self._agg(h, ei, et, ew)))
            if cst is not None:
                h = h + self._coarse_round(h, li, *cst)
        return h, B, N

    def _readout(self, hn, m):
        """m: [B,N,1] float 掩码。-> [B,H]。"""
        s = (hn * m).sum(1)
        cnt = m.sum(1).clamp(min=1.0)                       # [B,1]
        if not self.keep_scale:
            return self.pool_norm(s)
        z = torch.cat([s / cnt.sqrt(), s / cnt, torch.log(cnt)], dim=-1)
        return self.pool_norm(self.pool_proj(z))

    def forward(self, batch: dict):
        h, B, N = self.nodes(batch)
        mask = torch.as_tensor(batch["mask"])
        hn = h.reshape(B, N, -1)
        pooled = self._readout(hn, mask.unsqueeze(-1).to(hn.dtype))
        return pooled, h    # h 保持扁平 [B*N,H] 供 index_select


class CellWorldModel(nn.Module):
    """z_{t+1} = LN(GRU([z_t, c_t], z_t));c_t = R-GCN(静态布局图 ∪ 动作边_t)。

    注意 GRU 的输入里**没有动作向量** —— 动作全部经由 c_t 的图边进入。因此换
    一个牌数不同的场景,这里一个张量形状都不用改。
    """

    def __init__(self, z_dim: int = 64, c_dim: int = 64,
                 node_feat_dim: int | None = None,
                 dens_hidden: int = 64,
                 pool_keep_scale: bool = False, geo_feat: bool = False,
                 rgcn_layers: int = 2, coarse_k: int = 0,
                 dens_recon: bool = False, exit_head: bool = False,
                 exit_cap: bool = False, kin_recon: bool = False,
                 intent_recon: bool = False, compliance_cond: bool = False,
                 exit_cond: bool = False, exit_util: bool = False,
                 dens_occ: bool = False, dens_feedback: bool = False,
                 reward_aux: bool = False, exit_evac: bool = False,
                 exit_arrivals: bool = False, scale_cond: bool = False,
                 scale_film: bool = False, gru_input_norm: bool = False,
                 residual_gru: bool = False, residual_gate_init: float = 0.0,
                 residual_scale_gate: bool = False, cohort_dynamics: bool = False,
                 exit_service_rates=None):
        super().__init__()
        if exit_util and exit_cap:
            raise ValueError("exit_util 与 exit_cap 互斥:两者都给吞吐乘容量,"
                             "叠加会把 cap 乘两次")
        # 方案 4a(2026-10-28):奖励头旁路接收出口头逐出口聚合。reward 是
        # Σthr−Σmin(cap,queue)−CV(util) 的近似对消组合(corr(thr,avail)=0.93),
        # 教师强制也卡 0.47 → 瓶颈在头,不在滚动链;出口头 rel≈0.15(train),
        # 把它的读数显式喂给奖励头,头只需学组合而非从池化 z 里重新猜队列。
        self.reward_aux = bool(reward_aux and exit_head)
        if reward_aux and not exit_head:
            raise ValueError("reward_aux 需要 exit_head:旁路特征来自出口头")
        # 方案9(2026-10-29):出口头第三通道 = 累计疏散占比 evac_frac(0..1,sigmoid)。
        # 三轮诊断证明增量读数累不出水平(校准实验最优解把预测缩到 0.23 倍),
        # 水平量必须被直接监督。
        self.exit_evac = bool(exit_evac and exit_head)
        if exit_evac and not exit_head:
            raise ValueError("exit_evac 需要 exit_head")
        # 方案11(2026-10-30 用户定义):出口头预测 [队列, 到达];吞吐不再由头输出,
        # 改由解析服务层 thr_t=min(q_{t-1}+arr_t, cap) 计算,
        # q_t=q_{t-1}+arr_t-thr_t。容量可取实际吸收速率或旧宽度近似。
        if exit_arrivals and exit_evac:
            raise ValueError("exit_arrivals 与 exit_evac 互斥:两种出口读出语义不能同时开")
        self.exit_arrivals = bool(exit_arrivals and exit_head)
        self.cohort_dynamics = bool(cohort_dynamics)
        if self.cohort_dynamics and not self.exit_arrivals:
            raise ValueError("cohort_dynamics 需要 exit_arrivals")
        if exit_arrivals and not exit_head:
            raise ValueError("exit_arrivals 需要 exit_head")
        rates = ([] if exit_service_rates is None
                 else [float(x) for x in exit_service_rates])
        if rates and not exit_head:
            raise ValueError("exit_service_rates 需要 exit_head")
        import math
        if any(not math.isfinite(x) or x <= 0.0 for x in rates):
            raise ValueError("exit_service_rates 必须为有限正数")
        # 规模条件化: log(max_ped/1000) 默认拼进 GRU 输入;scale_film 开启时
        # 改为归一化后隐状态的仿射调制,不再拼接。max_ped 存 buffer,
        # 训练脚本按数据 meta 填;评估换档时调 set_scale()。
        self.scale_cond = bool(scale_cond)
        self.scale_film = bool(scale_film)
        if self.scale_film and not self.scale_cond:
            raise ValueError("scale_film 需要同时开启 scale_cond")
        self.scale_gru_extra = 1 if self.scale_cond and not self.scale_film else 0
        self.cohort_gru_extra = 2 if self.cohort_dynamics else 0
        self.compliance_cond = bool(compliance_cond)
        # T2:服从率条件轴 = cells_to_graph 追加的最后一列广播节点特征。
        # 2026-09-16 契约收紧:该列**无条件追加**(缺键 = 1.0),节点宽度恒 =
        # cell_node_feat_dim()(已含 +1);compliance_cond 只决定这列是否被
        # 使用,不再改 F_in(与恒宽契约叠加会双计 +1,训练冒烟当场炸出)。
        F_in = node_feat_dim or cell_node_feat_dim(geo=geo_feat)
        self.z_dim, self.c_dim = z_dim, c_dim
        self.pool_keep_scale = bool(pool_keep_scale)
        self.geo_feat = bool(geo_feat)
        self.rgcn_layers = int(rgcn_layers)
        self.coarse_k = int(coarse_k)
        self.dens_recon = bool(dens_recon)
        self.exit_head = bool(exit_head)
        self.exit_cap = bool(exit_cap)
        self.exit_cond = bool(exit_cond)
        self.exit_util = bool(exit_util)
        self.kin_recon = bool(kin_recon)
        self.intent_recon = bool(intent_recon)
        gk = dict(layers=self.rgcn_layers, keep_scale=pool_keep_scale,
                  coarse_k=self.coarse_k)
        self.state_enc = CellRGCN(F_in, z_dim, **gk)
        # ctx 的隐藏宽度取 c_dim//2:两段读出各占一半,拼起来正好 c_dim。
        assert c_dim % 2 == 0, "c_dim 必须是偶数(两段读出各一半)"
        self.ctx_enc = CellRGCN(F_in, c_dim // 2, **gk)
        self.ctx_act_norm = nn.LayerNorm(c_dim // 2)
        self.ctx_lay_norm = nn.LayerNorm(c_dim // 2)
        self.dynamics = nn.GRUCell(
            z_dim + c_dim + self.scale_gru_extra + self.cohort_gru_extra, z_dim)
        self.gru_input_norm = bool(gru_input_norm)
        if self.gru_input_norm:
            self.gru_in_norm = nn.LayerNorm(
                z_dim + c_dim + self.scale_gru_extra + self.cohort_gru_extra)
        self.residual_gru = bool(residual_gru)
        self.residual_gate_init = float(residual_gate_init)
        import math
        if not math.isfinite(self.residual_gate_init):
            raise ValueError("residual_gate_init 必须是有限数")
        if self.residual_gate_init != 0.0 and not self.residual_gru:
            raise ValueError("非零 residual_gate_init 需要 residual_gru=True")
        if self.residual_gru:
            self.residual_gate = nn.Parameter(torch.full(
                (z_dim,), self.residual_gate_init))
        self.residual_scale_gate = bool(residual_scale_gate)
        if self.residual_scale_gate:
            if not self.residual_gru or not self.scale_cond:
                raise ValueError("residual_scale_gate 需要 residual_gru 和 scale_cond")
            self.residual_scale_gate_weight = nn.Parameter(torch.zeros(z_dim))
            self.residual_scale_gate_bias = nn.Parameter(torch.zeros(z_dim))
        if self.scale_cond:
            self.register_buffer("scale_log", torch.zeros(1))
        if self.scale_film:
            self.scale_film_net = nn.Sequential(
                nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 2 * z_dim))
            nn.init.zeros_(self.scale_film_net[-1].weight)
            nn.init.zeros_(self.scale_film_net[-1].bias)
        self.z_norm = nn.LayerNorm(z_dim)
        head = lambda o: nn.Sequential(nn.Linear(z_dim + c_dim, 64), nn.ReLU(),
                                       nn.Linear(64, o))
        if self.reward_aux:
            # 旁路特征见 exit_aux_features:5 维出口聚合,只扩奖励头输入。
            aux_head = lambda o: nn.Sequential(
                nn.Linear(z_dim + c_dim + 5, 64), nn.ReLU(), nn.Linear(64, o))
            self.reward_head = aux_head(1)
        else:
            self.reward_head = head(1)
        self.value_head, self.done_head = head(1), head(1)
        # 逆动力学:双线性打分 <W_s·h_sign + U·Δz , W_e·h_exit>,在本布局的出口
        # 上做 masked softmax。没有 n_actions 输出头,所以出口数可变。
        H = c_dim // 2
        self.inv_sign = nn.Linear(H, H)
        self.inv_exit = nn.Linear(H, H)
        self.inv_dz = nn.Linear(2 * z_dim, H)
        # 3b-2 锚定重建头(F11)。**只有开 flag 才建**:否则 state_dict 多出键,
        # 旧裸 ckpt 会 load 失败。逐格解码 -> 出口数/网格大小可变,不挑场景。
        # 轮 a(2026-09-17):dens 头隐藏层宽度参数化(64 = 旧口径逐位一致;
        # 256 = 表达力扩展,治 localized 高幅场复现不了的结构瓶颈)。
        self.dens_hidden = int(dens_hidden)
        # 轮 12-b(2026-09-17,用户批准 1+2 组合):密度解码重构。
        # dens_occ=True:占用分解头 —— 主干输入 [zz, hn, 上一窗密度反馈],
        #   双输出 = 占用 logit(BCE)+ 条件密度(softplus 非负);
        #   最终密度 = sigmoid(occ) x softplus(dens)(期望分解)。
        #   低幅弥散不再是可接受的局部最优(BCE 重罚全零/低幅),负密度被
        #   softplus 结构性消除。dens_feedback=False 时反馈通道置零。
        self.dens_occ = bool(dens_occ)
        self.dens_feedback = bool(dens_feedback)
        if self.dens_recon and self.dens_occ:
            in_f = z_dim + H + (1 if self.dens_feedback else 0)
            self.dens_trunk = nn.Sequential(nn.Linear(in_f, self.dens_hidden),
                                            nn.ReLU(),
                                            nn.Linear(self.dens_hidden,
                                                      self.dens_hidden))
            self.occ_head = nn.Linear(self.dens_hidden, 1)
            self.dens_val_head = nn.Linear(self.dens_hidden, 1)
        elif self.dens_recon:
            self.dens_head = nn.Sequential(nn.Linear(z_dim + H, self.dens_hidden),
                                           nn.ReLU(),
                                           nn.Linear(self.dens_hidden, 1))
        # F12(2026-08-20):决策相关读数 —— 逐出口 [排队, 吞吐]。同样只有开 flag 才建。
        if self.exit_head:
            # G11 实验 A(exit_cond):输入端显式并入出口静态协变量
            # [x̂, ẑ, ŵ, ĉ](位置/宽度/容量,见 decode_exits),+4 维。
            # 默认关:关闭时输入维度与 G10 逐位一致。
            in_e = z_dim + H + (4 if self.exit_cond else 0)
            self.exit_mlp = nn.Sequential(nn.Linear(in_e, 64), nn.ReLU(),
                                          nn.Linear(64, 3 if self.exit_evac else 2))
            # 归一化用**数据集级**方差,不是单批方差。出口每样本只有 4~5 个值、
            # 吞吐量级 ~0.005,单批方差可以接近 0,`se/var` 会炸(2026-08-20 实测
            # l_exit=7.1 > 1.0,即比猜均值还差 3.5 倍,且抢走梯度把 inv_acc 从
            # 0.69 拖到 0.545)。密度场有几百个格子所以没暴露同一问题。
            # 训练脚本会用整份数据把它填好;默认 1.0 使未设置时退化为原始 MSE。
            self.register_buffer("exit_var", torch.ones(
                3 if (self.exit_evac or self.exit_arrivals) else 2))
            # F13-a:吞吐改成「容量 × softplus」。物理上吞吐由门宽定上限,无界回归
            # 给了模型不该有的自由度(实测预测均值比真实高 42%,而逐点 Pearson 0.919 ——
            # 也就是形状学对了、水位没对)。宽度取自 ctx 图(不被清零),所以反事实
            # 也能用;窗口秒数与人数上限是配置常量,由训练脚本填进 buffer。
            self.register_buffer("window_s", torch.tensor(6.0))
            self.register_buffer("max_ped", torch.tensor(1000.0))
            self.register_buffer("exit_service_rate", torch.tensor(rates))
        # F15(2026-08-22):运动场锚定 —— 逐格 [speed, vx, vz]。「不同密度下行人
        # 怎么动」是第三章的一级对象,此前只锚了「人在哪」。与 F11 同构:只有开
        # flag 才建,旧裸 ckpt 不多出新键、照常 load。
        if self.kin_recon:
            self.kin_head = nn.Sequential(nn.Linear(z_dim + H, 64), nn.ReLU(),
                                          nn.Linear(64, 3))
            # 逐通道**数据集级**方差归一:speed 恒正、vx/vz 有符号且空格全 0,
            # 「整批都疏散完」的单批方差会塌到 0 —— 教训 4 在这里的形状与 F12
            # 完全一样。训练脚本用整份数据填好;默认 1.0 = 退化为原始 MSE。
            self.register_buffer("kin_var", torch.ones(3))
        # F16(2026-08-22):意图场 —— 逐格×逐出口双线性打分,出口数可变(R1/R3),
        # 与逆动力学同一设计。softmax 在损失侧做,占用加权见 unroll_loss。
        if self.intent_recon:
            self.intent_cell = nn.Linear(z_dim + H, H)
            self.intent_exit = nn.Linear(H, H)

    # --- 锚定重建 ---------------------------------------------------------
    def decode_density(self, z, h_nodes, ctx_batch: dict,
                       prev_dens: torch.Tensor | None = None,
                prev_noise: float = 0.0):
        """从 z 逐格解出密度场 -> [B, N]。
        dens_occ 模式:输出 = sigmoid(占用) x softplus(条件密度),物理非负;
        prev_dens = 上一窗密度(归一化)反馈通道(评估时喂模型自身上一窗预测)。
        旧模式( dens_occ=False):dens_head 线性 MLP,行为逐位同旧。
        """
        B = z.shape[0]
        hn = h_nodes.reshape(B, -1, h_nodes.shape[-1])
        zz = z.unsqueeze(1).expand(-1, hn.shape[1], -1)
        if getattr(self, "dens_occ", False) and hasattr(self, "occ_head"):
            feats = [zz, hn]
            if self.dens_feedback:
                feats.append(self._pd(prev_dens, zz, hn))
            # 跳连接:RGCN 逐节点 embedding(U-Net 式,治 64 维 z 瓶颈)
            enc_h = getattr(self, "_last_node_h", None)
            if enc_h is not None:
                feats.append(enc_h.reshape(1, -1, self.state_enc_hidden)
                             .expand(zz.shape[0], -1, -1))
            h = self.dens_trunk(torch.cat(feats, dim=-1))
            occ = torch.sigmoid(self.occ_head(h))
            dens = F.softplus(self.dens_val_head(h))
            return (occ * dens).squeeze(-1)
        # S1(2026-09-19):dens_feedback=True 时 non-occ 路径也拼 prev 密度
        feats = [zz, hn]
        # 空间结构与幅度由上帧免费继承(视频预测标准做法)。
        if prev_dens is not None:
            out = self.dens_head(torch.cat([zz, hn], dim=-1)).squeeze(-1)
            return out + prev_dens.to(out.dtype)
        return self.dens_head(torch.cat([zz, hn], dim=-1)).squeeze(-1)
        """占用概率头(dens_occ 模式)-> [B, N] sigmoid 概率。"""
        B = z.shape[0]
        hn = h_nodes.reshape(B, -1, h_nodes.shape[-1])
        zz = z.unsqueeze(1).expand(-1, hn.shape[1], -1)
        if getattr(self, "dens_occ", False) and hasattr(self, "occ_head"):
            feats = [zz, hn]
            if self.dens_feedback:
                feats.append(self._pd(prev_dens, zz, hn))
            h = self.dens_trunk(torch.cat(feats, dim=-1))
            return torch.sigmoid(self.occ_head(h)).squeeze(-1)
        raise RuntimeError("decode_occ 需要 dens_occ=True")

    def _hn(self, h_nodes):
        """ctx 编码兼容 (B,N,H)/(N,H) 两种来路,统一 3-D。"""
        return h_nodes.unsqueeze(0) if h_nodes.dim() == 2 else h_nodes

    def _pd(self, prev_dens, zz, hn):
        """上一窗密度反馈通道:None = 全零;1-D/2-D/3-D 统一到 (B,N,1)。"""
        if prev_dens is None:
            return torch.zeros(*zz.shape[:-1], 1, device=zz.device,
                               dtype=zz.dtype)
        pd = prev_dens.to(zz.dtype)
        if pd.dim() == 1:
            pd = pd.reshape(1, -1, 1)
        elif pd.dim() == 2:
            pd = pd.unsqueeze(-1)
        return pd

    def decode_kinematics(self, z, h_nodes, ctx_batch: dict):
        """F15:从 z 逐格解出 [speed, vx, vz] -> [B, N, 3]。

        与 decode_density 同构:h 来自 ctx 图(时间变列已清零),逐格静态身份
        由 h 提供、「人怎么动」只能由 z 提供 —— 不存在从输入抄答案的旁路。
        WM 复现基本图(wm_fd_reproduction)的速度场就从这个头读,且必须配
        **滚动 z**,不得 teacher forcing —— 否则测的只是重建不是动力学。
        """
        if not self.kin_recon:
            raise RuntimeError("kin_recon 未开启,没有运动场头")
        B = z.shape[0]
        hn = h_nodes.reshape(B, -1, h_nodes.shape[-1])
        zz = z.unsqueeze(1).expand(-1, hn.shape[1], -1)
        return self.kin_head(torch.cat([zz, hn], dim=-1))

    def intent_logits(self, z, h_nodes, ctx_batch: dict):
        """F16:逐格×逐出口意图打分 -> [B, N, E] logits(softmax 在损失侧)。

        双线性 <W_c·[z,h_cell], W_e·h_exit> 与逆动力学同构 —— 没有固定输出
        维,换出口数不改形状。空格的意图未定义,由损失侧的占用权重处理。
        """
        if not self.intent_recon:
            raise RuntimeError("intent_recon 未开启,没有意图头")
        B = z.shape[0]
        hn = h_nodes.reshape(B, -1, h_nodes.shape[-1])
        zz = z.unsqueeze(1).expand(-1, hn.shape[1], -1)
        ce = self.intent_cell(torch.cat([zz, hn], dim=-1))          # [B,N,H]
        ei = torch.as_tensor(ctx_batch["exit_idx"])
        he = h_nodes.index_select(0, ei.reshape(-1)).reshape(*ei.shape, -1)
        return torch.einsum("bnh,beh->bne", ce, self.intent_exit(he))

    # --- 编码 -------------------------------------------------------------
    def encode_state(self, state_batch: dict) -> torch.Tensor:
        z, _ = self.state_enc(state_batch)
        return self.z_norm(z)

    def encode_ctx(self, ctx_batch: dict):
        """c = [牌/出口读出 ‖ 单元读出]。

        为什么不能只做一次全节点 SUM 池化:动作只占 1448 条边里的 16 条,池化到
        396 个节点上之后,动作带来的变化约 4%,被静态布局彻底稀释 —— 实测
        action_sensitivity 停在 0.004(而同一份数据的逆动力学损失能降到 0.01,
        证明信息在数据里、只是没进 c)。牌/出口节点是动作边的两个端点,从它们
        读出的那一半不被稀释;单元那一半继续承载布局拓扑,两者都不丢。
        """
        h, B, N = self.ctx_enc.nodes(ctx_batch)
        hn = h.reshape(B, N, -1)
        sign_idx = torch.as_tensor(ctx_batch["sign_idx"])
        exit_idx = torch.as_tensor(ctx_batch["exit_idx"])
        sm = torch.as_tensor(ctx_batch["sign_mask"]).unsqueeze(-1)
        em = torch.as_tensor(ctx_batch["exit_mask"]).unsqueeze(-1)
        h_sign = h.index_select(0, sign_idx.reshape(-1)).reshape(*sign_idx.shape, -1)
        h_exit = h.index_select(0, exit_idx.reshape(-1)).reshape(*exit_idx.shape, -1)
        act_part = (h_sign * sm).sum(1) + (h_exit * em).sum(1)
        cell_mask = torch.as_tensor(ctx_batch["cell_mask"]).unsqueeze(-1).to(hn.dtype)
        # F1:保尺度读出自带归一,不再走 ctx_lay_norm(那一层会把节点数抹掉)。
        lay_part = (self.ctx_enc._readout(hn, cell_mask) if self.pool_keep_scale
                    else self.ctx_lay_norm((hn * cell_mask).sum(1)))
        c = torch.cat([self.ctx_act_norm(act_part), lay_part], dim=-1)
        return c, h

    def exit_capacity(self, ctx_batch: dict):
        """逐出口本窗口物理容量 [B,E]，与数据真值同单位。

        配置 exit_service_rates 时直接使用 Godot 的实际吸收速率；否则保留
        宽度×比流量的旧近似。窗口秒数与人数上限由训练脚本填进 buffer。
        """
        ei = torch.as_tensor(ctx_batch["exit_idx"])
        if self.exit_service_rate.numel() > 0:
            if self.exit_service_rate.numel() != ei.shape[-1]:
                raise ValueError("exit_service_rates 与出口数不匹配")
            rate = self.exit_service_rate.reshape(1, -1).expand(*ei.shape)
            return rate * self.window_s / self.max_ped.clamp(min=1.0)
        nodes = torch.as_tensor(ctx_batch["nodes"])
        flat = nodes.reshape(-1, nodes.shape[-1])
        w = (flat.index_select(0, ei.reshape(-1))[:, EXIT_WIDTH_COL]
             * 4.0).reshape(*ei.shape)                      # 列里存的是 width/4
        return w * SPECIFIC_FLOW * self.window_s / self.max_ped.clamp(min=1.0)

    def decode_exits(self, z, h_nodes, ctx_batch: dict):
        """从 z 逐出口解出 [排队, 吞吐] -> [B, E, 2]。

        为什么需要它(plan B1 执行记录):模型内搜索不能用塑形奖励头 ——
        真实累计奖励对真实疏散人数的秩相关只有 0.424(`avail` 依赖策略自己造成的
        排队);也不能用密度总量 —— 那个读数比它声称预测的真值排得还准,是捷径。
        真值里**排队人数**对疏散人数秩相关 −0.788,是最强单一预测量,所以决策读数
        锚在这里。

        与 decode_density 同构:逐出口节点读出 -> 出口数可变,不挑场景(R1)。
        h_nodes 来自 ctx 图(时间变列已清零),所以「排多少队」只能由 z 提供。
        """
        if not self.exit_head:
            raise RuntimeError("exit_head 未开启,没有出口头")
        ei = torch.as_tensor(ctx_batch["exit_idx"])
        he = h_nodes.index_select(0, ei.reshape(-1)).reshape(*ei.shape, -1)
        zz = z.unsqueeze(1).expand(-1, he.shape[1], -1)
        feats = [zz, he]
        if self.exit_cond:
            # G11 实验 A:显式协变量通道。全部取自 ctx **静态**图(static_only
            # 后存活的列):位置 POS_COLS、宽度 EXIT_WIDTH_COL(存 width/4)、
            # 容量 ĉ = width×SPECIFIC_FLOW/10(归一到 O(0.2))。
            # 与 E-exitcap(已证伪)的区别:那次把输出锁成 cap×softplus 的形状、
            # 宽度只乘在输出端;这里不改输出形状,协变量进**输入**端,两个通道
            # (排队/吞吐)同等受条件化,函数形状由监督自由学。
            nodes = torch.as_tensor(ctx_batch["nodes"])
            raw = nodes.reshape(-1, nodes.shape[-1]).index_select(
                0, ei.reshape(-1)).reshape(*ei.shape, -1)
            w4 = raw[..., EXIT_WIDTH_COL]
            cap = w4 * (4.0 * SPECIFIC_FLOW / 10.0)
            feats += [raw[..., POS_COLS[0]:POS_COLS[1] + 1],
                      w4.unsqueeze(-1), cap.unsqueeze(-1)]
        out = self.exit_mlp(torch.cat(feats, dim=-1))
        if self.exit_util:
            # G11 实验 B:头输出是**利用率**(排队/吞吐都以本出口窗口容量为尺,
            # 监督目标在 unroll_loss 里除以同一容量)。读出端统一乘回容量恢复
            # 物理单位 —— 评估/排序/cf 代码零改动,口径始终物理量。
            # 与 E-exitcap(已证伪)的区别:那次锁输出形状 cap×softplus(u)、
            # 目标仍是物理人数;这次容量进损失两侧(残差以容量为尺),输出端
            # 不加任何形状约束,排队通道同样重参数化。
            out = out * self.exit_capacity(ctx_batch).unsqueeze(-1)
        if self.exit_arrivals:
            # 方案11:第 1 通道=到达(softplus 保非负,份额口径);
            # 吞吐不经头输出,由 service_step 解析层计算。
            return torch.stack([out[..., 0], F.softplus(out[..., 1])], dim=-1)
        if not self.exit_cap:
            if self.exit_evac:
                out = torch.stack([out[..., 0], out[..., 1],
                                   torch.sigmoid(out[..., 2])], dim=-1)
            return out
        cap = self.exit_capacity(ctx_batch)
        thr = cap * F.softplus(out[..., 1])
        if self.exit_evac:
            return torch.stack([out[..., 0], thr,
                                torch.sigmoid(out[..., 2])], dim=-1)
        return torch.stack([out[..., 0], thr], dim=-1)

    def service_step(self, queue_prev, arrivals, ctx_batch: dict, remaining=None):
        """到达—服务更新；cohort模式额外约束剩余人数与终止吸收。"""
        cap = self.exit_capacity(ctx_batch)
        load = queue_prev + arrivals
        thr = torch.minimum(load, cap)
        if not self.cohort_dynamics:
            return thr, load - thr
        if remaining is None:
            raise ValueError("cohort_dynamics 的 service_step 需要 remaining")
        remaining = torch.as_tensor(remaining, dtype=load.dtype,
                                    device=load.device).reshape(-1, 1)
        if remaining.shape[0] != load.shape[0]:
            raise ValueError("remaining 批次维度不匹配")
        if not torch.isfinite(remaining).all() or (remaining < 0).any():
            raise ValueError("remaining 必须有限且非负")
        total = thr.sum(dim=-1, keepdim=True)
        scale = torch.minimum(torch.ones_like(total),
                              remaining / total.clamp(min=1e-12))
        thr = thr * scale
        thr = torch.where(remaining > 0, thr, torch.zeros_like(thr))
        queue = (load - thr).clamp(min=0.0)
        remaining_after = (remaining - thr.sum(dim=-1, keepdim=True)).clamp(min=0.0)
        queue_total = queue.sum(dim=-1, keepdim=True)
        queue = queue * torch.minimum(torch.ones_like(queue_total),
                                      remaining_after / queue_total.clamp(min=1e-12))
        queue = torch.where(remaining_after > 0, queue, torch.zeros_like(queue))
        return thr, queue

    # --- 转移 -------------------------------------------------------------
    def dynamics_step(self, z, c, scale_log=None, cohort_state=None):
        """纯 GRU 步进,不读任何头。供只消费 z 的工具(场演化/benchmark)用:
        reward_aux 模型的奖励头需要 h_nodes/ctx,而这些工具根本不用奖励。"""
        gru_in = torch.cat([z, c], dim=-1)
        if self.cohort_dynamics:
            if cohort_state is None:
                cohort_state = torch.tensor([1.0, 0.0], dtype=z.dtype,
                                            device=z.device).expand(z.shape[0], -1)
            cohort_state = torch.as_tensor(cohort_state, dtype=z.dtype,
                                           device=z.device).reshape(z.shape[0], 2)
            if not torch.isfinite(cohort_state).all():
                raise ValueError("cohort_state 必须有限")
            gru_in = torch.cat([gru_in, cohort_state], dim=-1)
        sc = None
        if self.scale_cond:
            sc = (self.scale_log.expand(z.shape[0], -1) if scale_log is None
                  else scale_log.reshape(-1, 1))
            if not self.scale_film:
                gru_in = torch.cat([gru_in, sc], dim=-1)
        if self.gru_input_norm:
            gru_in = self.gru_in_norm(gru_in)
        z_next = self.z_norm(self.dynamics(gru_in, z))
        if self.residual_gru:
            gate = self.residual_gate
            if self.residual_scale_gate:
                gate = gate + torch.tanh(
                    sc * self.residual_scale_gate_weight
                    + self.residual_scale_gate_bias)
            z_next = z + gate * (z_next - z)
        if self.scale_film:
            gamma, beta = self.scale_film_net(sc).chunk(2, dim=-1)
            z_next = z_next * (1.0 + gamma) + beta
        return z_next

    def set_scale(self, max_ped: float) -> None:
        """设置当前场景规模条件(评估换档用);训练脚本按数据 meta 填。"""
        if self.scale_cond:
            import math
            self.scale_log.fill_(math.log(max(max_ped, 1.0) / 1000.0))

    def exit_aux_features(self, z_next, h_nodes, ctx_batch: dict):
        """奖励头旁路特征:出口头在滚动 z 上的逐出口聚合 [Σthr, max thr, Σqueue, max queue, n_exits]。

        reward=Σthr−Σmin(cap,queue)−CV(util):thr/queue 由出口头从 z_next 解码
        (与出口读数同口径),奖励头只需学这 5 维到 reward 的组合。h_nodes 来自
        ctx 图(时变列已清零),时变信息仍只经 z 流动,不引入状态旁路。
        """
        ex = self.decode_exits(z_next, h_nodes, ctx_batch)          # [B,E,2]
        em = torch.as_tensor(ctx_batch["exit_mask"])
        thr = ex[..., 1] * em
        q = ex[..., 0] * em
        return torch.stack([thr.sum(-1), thr.amax(-1),
                            q.sum(-1), q.amax(-1), em.sum(-1)], dim=-1)

    def step(self, z, c, h_nodes=None, ctx_batch: dict | None = None,
             scale_log=None, cohort_state=None):
        z_next = self.dynamics_step(z, c, scale_log, cohort_state)
        hc = torch.cat([z_next, c], dim=-1)
        if self.reward_aux:
            if h_nodes is None or ctx_batch is None:
                raise ValueError("reward_aux 开启时 step 需要 h_nodes 与 ctx_batch"
                                 "构造出口旁路特征;漏传会把奖励头静默降级")
            aux = self.exit_aux_features(z_next, h_nodes, ctx_batch)
            r = self.reward_head(torch.cat([hc, aux], dim=-1)).squeeze(-1)
        else:
            r = self.reward_head(hc).squeeze(-1)
        return (z_next, r,
                self.value_head(hc).squeeze(-1), self.done_head(hc).squeeze(-1))

    # --- 逆动力学 ---------------------------------------------------------
    def inverse_logits(self, z_t, z_next, h_nodes, ctx_batch: dict):
        """-> [B, S, E] 每块牌在每个出口上的分数,填充位置为 -inf。"""
        sign_idx = torch.as_tensor(ctx_batch["sign_idx"])
        exit_idx = torch.as_tensor(ctx_batch["exit_idx"])
        h_sign = h_nodes.index_select(0, sign_idx.reshape(-1)).reshape(
            *sign_idx.shape, -1)                                  # [B,S,H]
        h_exit = h_nodes.index_select(0, exit_idx.reshape(-1)).reshape(
            *exit_idx.shape, -1)                                  # [B,E,H]
        q = self.inv_sign(h_sign) + self.inv_dz(
            torch.cat([z_t, z_next], dim=-1)).unsqueeze(1)         # [B,S,H]
        logits = torch.einsum("bsh,beh->bse", q, self.inv_exit(h_exit))
        em = torch.as_tensor(ctx_batch["exit_mask"]).unsqueeze(1)   # [B,1,E]
        return logits.masked_fill(em <= 0.0, float("-inf"))


def cf_rank_loss(wm, batch_a, batch_b, k: int, true_diff, margin: float = 0.0,
                 target: str = "thr"):
    """F13-c 反事实排序损失:同初始状态、不同动作的一对,预测的累计吞吐必须与真值同序。

    为什么需要它(B1 执行记录 + 干扰项排除)
    ------------------------------------
    F13-a(容量参数化)把系统性符号反转修正了(滚动 z 排序 −0.873 -> +0.227),
    但**拟合损失本身不优化排序**:逐点 Pearson 0.919 的头,臂间排序仍只有 0.23,
    而排序才是决策唯一关心的量。这一项直接优化 B1 度量的那个量。

    数据从哪来:`episode_seeds` 的环境种子公式不含策略项,所以同一 (布局, e, 副本)
    下不同臂**共享同一批人与同一热点圆心**(实测初始栅格逐位相同,304 组 / 6992 对)。
    这是免费的反事实对照组,不需要重采。

    两个 batch 的第 0 步状态必须是同一个 —— 调用方保证(make_cf_batch 会断言)。
    true_diff: [B] 真值的「累计量 A − B」,只用它的**符号**;幅度用来加权,
    幅度太小的对(真值本身分不出高下)权重自然接近 0,不必手工设阈值。

    target(G10 E-target,默认 "thr" 与旧行为逐位一致):
      - "thr":    预测累计**吞吐**(decode_exits 第 1 列),与旧 F13-c 相同;
      - "reward": 预测累计**塑形 reward**(reward 头 r 逐步和,即 roll 分数)。
      - "value":  预测**value 头 h=0 的整窗 return-to-go** —— 这正是 what-if
                  官方排序读数 score_value(reward 分支训的是 roll 链 r 之和,
                  与 value 头是两个量;D1 实测 cf-target=reward 拉起 roll 排序
                  但 value 排序不动)。默认 "thr" 行为与旧版逐位一致。
    """
    zs = wm.encode_state(batch_a["steps"][0][0])          # 两边同一初始状态
    preds = []
    for batch in (batch_a, batch_b):
        z = zs
        tot = 0.0
        for t in range(k):
            _, ctx_b = batch["steps"][t]
            c, h = wm.encode_ctx(ctx_b)
            z, r, v, _ = wm_step(wm, z, c, h, ctx_b)
            if target == "reward":
                tot = tot + r
            elif target == "value":
                # G10 E-cfvalue: what-if 官方排序用 value 头 h=0 的整窗
                # return-to-go 读数(见 bim_wm_case_eval.whatif),所以 cf
                # 配对只取第一步 v(与评测同口径),不逐步累加。
                if t == 0:
                    tot = tot + v
            else:
                e = wm.decode_exits(z, h, ctx_b)          # [B,E,2]
                em = torch.as_tensor(ctx_b["exit_mask"])
                tot = tot + (e[..., 1] * em).sum(-1)
        preds.append(tot)
    diff = preds[0] - preds[1]
    td = torch.as_tensor(true_diff, dtype=diff.dtype)
    w = td.abs()
    w = w / w.sum().clamp(min=1e-8)
    # logistic 排序损失:符号错就罚,幅度越大的对罚得越重
    return (w * F.softplus(margin - diff * torch.sign(td))).sum()


def _variance_hinge(z, eps: float = 1e-4, target: float = 1.0):
    """VICReg 方差铰链。LayerNorm 是逐样本归一,挡不住"所有样本同一个向量";
    这一项要求**跨批**每一维都有方差。"""
    std = torch.sqrt(z.var(dim=0) + eps)
    return F.relu(target - std).mean()


def build_batch(cells_list, actions_list, max_exits=None, geo: bool = False):
    """一批 (cells dict, 联合动作) -> 状态图批 + 上下文图批。

    状态图:全部特征,动作边按传入动作重设。
    上下文图:同一张图但清零所有随时间变的列 —— c 只准看布局与动作。若 c 也能
    看状态,动作对 z' 的因果贡献会被状态旁路稀释,又回到 action_sensitivity≈0。

    geo(F2): 建图时加出口测地距离节点特征。**必须与模型的 geo_feat 一致**,否则
    节点特征维度对不上(会在 Linear 里直接报错,不会静默错算)。
    """
    graphs = []
    for cells, acts in zip(cells_list, actions_list):
        g = cells_to_graph(cells, geo=geo) if "grid" in cells else cells
        graphs.append(set_action_edges(g, acts))
    for g in graphs:
        g["static_nodes"] = static_only_nodes(g)
    return (collate_cell_graphs(graphs, "nodes"),
            collate_cell_graphs(graphs, "static_nodes"))


def build_actionfree_ctx(cells_list, geo: bool = False):
    """逆动力学专用:**没有动作边**的静态图批。

    2026-08-15 实测:原来把 `encode_ctx(ctx_b)` 的节点表示喂给 inverse_logits,而
    ctx_b 的图里带着当前动作边 —— 逆动力学是在读它自己的输入,inv_acc 冲到
    0.998。那既不是 G2("宏观态势能否辨识单牌动作")要测的量,训练时 l_inv 也
    近乎恒零、从没真的逼 z 保留动作信息。
    """
    graphs = []
    for cells in cells_list:
        g = cells_to_graph(cells, geo=geo) if "grid" in cells else cells
        g = set_action_edges(g, None)
        g["static_nodes"] = static_only_nodes(g)
        graphs.append(g)
    return collate_cell_graphs(graphs, "static_nodes")


def load_cell_wm(path: str, z_dim: int = 64, c_dim: int | None = None):
    """按 ckpt 里记录的 flag 重建模型再载权重。

    旧 ckpt 是裸 state_dict(没有 flag),按传入的 z_dim + 全 flag 关闭重建 ——
    与它当时的训练配置一致。新 ckpt 是 dict,flag 从里面读,**不靠调用方传对**。
    """
    import torch as _t
    obj = _t.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "state_dict" in obj:
        wm = CellWorldModel(z_dim=int(obj.get("z_dim", z_dim)),
                            c_dim=int(obj.get("c_dim", obj.get("z_dim", c_dim))),
                            dens_hidden=int(obj.get("dens_hidden", 64)),
                            dens_occ=bool(obj.get("dens_occ", False)),
                            dens_feedback=bool(obj.get("dens_feedback", False)),
                            pool_keep_scale=bool(obj.get("pool_keep_scale", False)),
                            geo_feat=bool(obj.get("geo_feat", False)),
                            rgcn_layers=int(obj.get("rgcn_layers", 2)),
                            coarse_k=int(obj.get("coarse_k", 0)),
                            dens_recon=bool(obj.get("dens_recon", False)),
                            exit_head=bool(obj.get("exit_head", False)),
                            exit_cap=bool(obj.get("exit_cap", False)),
                            exit_cond=bool(obj.get("exit_cond", False)),
                            exit_util=bool(obj.get("exit_util", False)),
                            kin_recon=bool(obj.get("kin_recon", False)),
                            intent_recon=bool(obj.get("intent_recon", False)),
                            compliance_cond=bool(obj.get("compliance_cond",
                                                         False)),
                            reward_aux=bool(obj.get("reward_aux", False)),
                            exit_evac=bool(obj.get("exit_evac", False)),
                            exit_arrivals=bool(obj.get("exit_arrivals", False)),
                            scale_cond=bool(obj.get("scale_cond", False)),
                            scale_film=bool(obj.get("scale_film", False)),
                            gru_input_norm=bool(obj.get("gru_input_norm", False)),
                            residual_gru=bool(obj.get("residual_gru", False)),
                            residual_gate_init=float(obj.get("residual_gate_init", 0.0)),
                            residual_scale_gate=bool(obj.get("residual_scale_gate", False)),
                            cohort_dynamics=bool(obj.get("cohort_dynamics", False)),
                            exit_service_rates=obj.get("exit_service_rates", []))
        # 只允许缺**已知的可选 buffer**(后加的配置常量),权重缺失仍必须报错 ——
        # 直接用 strict=False 会把「层名改了、权重没载上」也静默放过。
        _OPTIONAL = {"window_s", "max_ped", "kin_var", "exit_service_rate"}
        missing, unexpected = wm.load_state_dict(obj["state_dict"], strict=False)
        bad = set(missing) - _OPTIONAL
        if bad or unexpected:
            raise RuntimeError("ckpt 与模型不匹配:缺 %s,多 %s"
                               % (sorted(bad), sorted(unexpected)))
        if missing:
            print("  提示:ckpt 缺 %s,用默认值(旧 ckpt 存于加这些 buffer 之前)"
                  % sorted(missing))
    else:
        wm = CellWorldModel(z_dim=z_dim, c_dim=c_dim or z_dim)
        wm.load_state_dict(obj)
    wm.exit_scale_norm = (bool(obj.get("exit_scale_norm", False))
                          if isinstance(obj, dict) and "state_dict" in obj else False)
    wm.exit_var_by_scale = (dict(obj.get("exit_var_by_scale", {}))
                            if isinstance(obj, dict) and "state_dict" in obj else {})
    wm.exit_scale_cap_global = (bool(obj.get("exit_scale_cap_global", False))
                                if isinstance(obj, dict) and "state_dict" in obj else False)
    wm.eval()
    return wm


def _return_to_go(rewards, dones, gamma: float = 0.99):
    """与 world_model._return_to_go 同语义:done 处截断累积。"""
    rtg = torch.zeros_like(rewards)
    running = torch.zeros(rewards.shape[0], dtype=rewards.dtype)
    for t in reversed(range(rewards.shape[1])):
        running = rewards[:, t] + gamma * running * (1.0 - dones[:, t])
        rtg[:, t] = running
    return rtg


def arrivals_from_states(queue_t, queue_next, thr_next):
    """到达反解恒等式(方案11 数据核验通过): arrivals_t = q_{t+1} - q_t + thr_{t+1}。

    真实数据上残差仅为 float32 存储精度(相对~0.6%),负到达 0.2-0.3% 且幅度≈0;
    该恒等式即服务层递归 q_{t+1}=q_t+arr-thr 的逆形式。
    """
    return queue_next - queue_t + thr_next


def wm_step(wm, z, c, h_nodes, ctx_batch: dict, scale_log=None, cohort_state=None):
    """step 统一入口:reward_aux 模型需要 h_nodes/ctx 构造旁路特征;
    其它模型与测试替身保持旧 (z, c) 签名,鸭子类型不破。"""
    if getattr(wm, "reward_aux", False):
        return wm.step(z, c, h_nodes, ctx_batch, scale_log, cohort_state)
    if getattr(wm, "cohort_dynamics", False):
        return wm.step(z, c, scale_log=scale_log, cohort_state=cohort_state)
    return wm.step(z, c)


def _exit_var_for_scales(batch, n_cols, reference, mapping):
    if mapping is None:
        return None
    if "scale" not in batch:
        raise ValueError("exit_var_by_scale 需要 batch scale")
    lookup = {round(float(key), 6): value for key, value in mapping.items()}
    rows = []
    scales = torch.as_tensor(batch["scale"]).detach().cpu().numpy().reshape(-1)
    for scale in scales:
        key = round(float(scale), 6)
        if key not in lookup:
            raise ValueError(f"未知出口方差 scale: {key}")
        rows.append(lookup[key])
    out = torch.as_tensor(rows, dtype=reference.dtype, device=reference.device)
    if out.shape != (len(rows), n_cols):
        raise ValueError("exit_var_by_scale 列数与出口头不一致")
    if not bool(torch.isfinite(out).all()) or bool((out < 0).any()):
        raise ValueError("exit_var_by_scale 必须有限且非负")
    return out.clamp(min=1e-8)


def unroll_loss(wm: CellWorldModel, batch: dict, k: int, lambdas: dict,
                sched: dict | None = None,
                z_refresh: float = 0.0,
                refresh_z: torch.Tensor | None = None,
                prev_dens: torch.Tensor | None = None,
                prev_noise: float = 0.0,
                exit_var_by_scale=None):
    """k 步想象展开的多任务损失。

    batch: {"steps": [(state_batch, ctx_batch)] × (k+1),
            "actions": [B, k, S] 联合动作, "rewards"/"dones": [B, k]}
    value 目标是内部算的 return-to-go(与旧 world_model 同语义),不用外部传。

    sched(2026-08-23, 滚动修复): {"p": 概率, "sigma": 标准差}。
    - p>0: dens/kin/intent 锚定头以概率 p 在**滚动链上的 z**(而非真值 z)上
      计算 —— 直接优化「decode(roll(z)) ≈ 场」,梯度同时把动力学拉回可解码域。
      背景:l_c 虽已是滚动链且收敛到 0.02-0.08,但 z 空间 MSE 小不等于解码
      空间对(实测 Ok 臂=truth 地板而 roll 臂 FD 崩掉) —— 残差恰好落在解码器
      最敏感的方向上。与 F13-b 的区别:F13-b 给**读数头**(exit)加滚动损失
      有害;这里给**锚定场头**加,监督密度完全不同。
    - sigma>0: 解码器输入加高斯噪声(去噪式鲁棒化),覆盖流形外的残差球。
    训练脚本按进度线性退火后传入;None = 关闭(与旧版逐位一致)。
    """
    if "inv_ctx" not in batch:
        raise ValueError("batch 缺 inv_ctx(无动作边的图):逆动力学不能用带动作边"
                         "的 ctx,那是从输入读答案。用 train_cell_wm.make_batch 造批。")
    zs_true = [wm.encode_state(sb) for sb, _ in batch["steps"]]
    rtg = _return_to_go(batch["rewards"], batch["dones"])
    l_c = l_r = l_v = l_d = l_inv = 0.0
    lam_dens = float(lambdas.get("dens", 0.0))
    lam_exit = float(lambdas.get("exit", 0.0))
    lam_exit_roll = float(lambdas.get("exit_roll", 0.0))
    has_exit = bool(getattr(wm, "exit_head", False))
    want_exit = lam_exit > 0.0 and has_exit
    want_exit_roll = lam_exit_roll > 0.0 and has_exit
    l_exit = torch.zeros((), dtype=torch.float32)
    l_exit_roll = torch.zeros((), dtype=torch.float32)
    want_dens = lam_dens > 0.0 and bool(getattr(wm, "dens_recon", False))
    l_dens = torch.zeros((), dtype=torch.float32)
    lam_mass = float(lambdas.get("mass", 0.0))
    l_mass = torch.zeros((), dtype=torch.float32)
    l_occ = torch.zeros((), dtype=torch.float32)
    lam_kin = float(lambdas.get("kin", 0.0))
    lam_intent = float(lambdas.get("intent", 0.0))
    want_kin = lam_kin > 0.0 and bool(getattr(wm, "kin_recon", False))
    want_intent = lam_intent > 0.0 and bool(getattr(wm, "intent_recon", False))
    l_kin = torch.zeros((), dtype=torch.float32)
    l_intent = torch.zeros((), dtype=torch.float32)
    scale_exit_var = (_exit_var_for_scales(
        batch, wm.exit_var.numel(), wm.exit_var, exit_var_by_scale)
        if has_exit and (want_exit or want_exit_roll)
        and exit_var_by_scale is not None else None)

    def _exit_col_loss(squared, mask, denom, k_col):
        if scale_exit_var is None:
            se = ((squared * mask).sum() / denom)
            return se / wm.exit_var[k_col].clamp(min=1e-8)
        return ((squared * mask / scale_exit_var[:, k_col:k_col + 1]).sum()
                / denom)

    z = zs_true[0]
    cohort_remaining = None
    cohort_initial = None
    cohort_active = None
    for t in range(k):
        if wm.cohort_dynamics and t == 0:
            if "scale" in batch:
                scale = torch.as_tensor(batch["scale"], dtype=wm.max_ped.dtype,
                                        device=wm.max_ped.device).reshape(-1)
                cohort_initial = 1000.0 * torch.exp(scale)
            else:
                cohort_initial = wm.max_ped.expand(z.shape[0]).detach().clone()
            cohort_remaining = cohort_initial.clone()
            cohort_active = torch.ones_like(cohort_remaining)
        cohort_state = None
        if wm.cohort_dynamics:
            fraction = (cohort_remaining / cohort_initial).clamp(0.0, 1.0)
            cohort_state = torch.stack([fraction, 1.0 - fraction], dim=-1)
        sb_t, ctx_b = batch["steps"][t]
        c, h = wm.encode_ctx(ctx_b)
        z_next, r, v, dlogit = wm_step(wm, z, c, h, ctx_b,
                                       batch.get("scale"), cohort_state)
        # 锚定头的解码输入:t=0 时 z 即真值;之后按 sched 概率用滚动链上的 z。
        # 注意 exit 头与逆动力学**保持真值 z**(F13-b 教训 + inv 的设计目的)。
        if sched:
            z_dec = (z if float(torch.rand(())) < float(sched.get("p", 0.0))
                     else zs_true[t])
            sg = float(sched.get("sigma", 0.0))
            if sg > 0.0:
                z_dec = z_dec + sg * torch.randn_like(z_dec)
        else:
            z_dec = zs_true[t]
        # 一致性:目标 detach。配合 z_norm + 方差铰链才不会坍缩/发散。
        l_c = l_c + F.mse_loss(z_next, zs_true[t + 1].detach())
        l_r = l_r + F.mse_loss(r, batch["rewards"][:, t])
        l_v = l_v + F.mse_loss(v, rtg[:, t])
        l_d = l_d + F.binary_cross_entropy_with_logits(dlogit, batch["dones"][:, t])
        # 逆动力学用**编码器真值对**,不用展开出来的 z:否则梯度只训练 dynamics,
        # 而这一项的目的是逼 z 里必须留下能反推动作的信息。
        inv_b = batch["inv_ctx"][t]
        h_free = wm.ctx_enc.nodes(inv_b)[0]
        logits = wm.inverse_logits(zs_true[t], zs_true[t + 1], h_free, inv_b)
        # 牌维对齐(F14 牌数可变后必需):`logits`/`sign_mask` 的牌维 = **批内最大
        # 牌数**(collate 按批内最大填充),而 `actions` 是按 MAX_SIGNS 的定长数组。
        # 牌数恒为 8 时两者恰好相等,可变后会 11 vs 12 直接抛错。以 logits 宽度为准。
        n_sg = logits.shape[1]
        tgt = torch.as_tensor(batch["actions"][:, t])[:, :n_sg]     # [B,S]
        sm = torch.as_tensor(ctx_b["sign_mask"])[:, :n_sg]
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                             tgt.reshape(-1), reduction="none").reshape(tgt.shape)
        l_inv = l_inv + (ce * sm).sum() / sm.sum().clamp(min=1.0)
        if want_dens:
            # F11 锚定重建:z_t 逐格解出**当前**密度场。默认真值 z(治「编码器
            # 不留人群」);sched 开启后概率性换成滚动 z(治「动力学离流形」——
            # 两个病灶分开下药,但同一头可以两用)。
            # 轮 12-b(2026-09-17,用户批准 1+2 组合):dens_occ 模式下目标分解
            # 为 占用概率(BCE,重罚全零/低幅解)+ 乘积期望密度(masked MSE,
            # softplus 保证非负);质量锚与热点权重继续作用于乘积密度。
            tgt_d = torch.as_tensor(sb_t["nodes"])[:, :, DENS_COL]
            cm = torch.as_tensor(sb_t["cell_mask"]).to(tgt_d.dtype)
            prev_d = None
            if getattr(wm, "dens_feedback", False):
                pt = max(t - 1, 0)
                nodes_p = torch.as_tensor(batch["steps"][pt][0]["nodes"])
                prev_d = (nodes_p[:, :, DENS_COL] if nodes_p.ndim == 3
                          else nodes_p[:, DENS_COL])
                if prev_d.dim() == 1:
                    prev_d = prev_d.unsqueeze(0)
                prev_d = prev_d.detach()
                # 闭环鲁棒(轮 15):训练时给反馈通道注入小噪声,模拟闭环滚动
                # 中"上帧是模型自己的预测"的误差,逼模型学会纠偏而非复制。
                pn = float(lambdas.get("prev_noise", 0.0))
                if pn > 0.0:
                    prev_d = prev_d + pn * torch.randn_like(prev_d)
            pred_d = wm.decode_density(z_dec, h, ctx_b,
                                   prev_dens=prev_d)
            # A5(2026-09-17):逐格权重 = 1 + W·(真密度/窗内最大真密度)。
            # 相对误差被大量空格稀释,高密区(人群实际所在)梯度不足;权重
            # detach(常量,不回传)。W=0 走原路径逐位不变。
            hotw = float(lambdas.get("hotspotw", 0.0))
            if hotw > 0.0:
                w_d = cm * (1.0 + hotw * (tgt_d.detach()
                                          / tgt_d.max().clamp(min=1e-8)))
            else:
                w_d = cm
            se = (((pred_d - tgt_d) ** 2) * w_d).sum() / w_d.sum().clamp(min=1.0)
            # 归一化成**相对**误差:密度已经 /5.0,原始 MSE 量级 1e-3,与 l_inv(≈0.7)
            # 差三个数量级,固定 lambda 没法跨数据集复用。除以目标方差后 1.0 = 「和
            # 直接猜均值一样差」,lambda 才有可解释的量纲。
            mu_d = (tgt_d * cm).sum() / cm.sum().clamp(min=1.0)
            var_d = (((tgt_d - mu_d) ** 2 * cm).sum()
                     / cm.sum().clamp(min=1.0)).detach()
            l_dens = l_dens + se / var_d.clamp(min=1e-8)
            # A4(2026-09-17):质量守恒锚 —— 相对误差口径(SSE/方差)对"幅度
            # 整体压缩"不敏感(压到 a 倍仍得 (1-a)² 的可解释分),导致 WM 预测
            # 弥散低幅场(RMSE 14 倍于噪声地板)。绝对口径的质量比项直接锚
            # 总人数:|Σpred - Σtrue| / Σtrue。λ_mass 由 --mass-anchor 传入。
            lam_mass = float(lambdas.get("mass", 0.0))
            if lam_mass > 0.0:
                sum_p = pred_d.sum(dim=1)
                sum_t = tgt_d.sum(dim=1)
                l_mass = l_mass + (lam_mass * ((sum_p - sum_t).abs()
                                / sum_t.clamp(min=1e-4)).mean())
            if getattr(wm, "dens_occ", False):
                # 占用 BCE(轮 12-b):目标 = 归一化密度 > 0.004(≈0.02 人/m²,
                # 有即占用)。BCE 对全零/低幅解重罚,堵死"低幅弥散"局部最优。
                occ_t = (tgt_d > 0.004).to(pred_d.dtype)
                occ_logit = wm.decode_occ(z_dec, h, ctx_b,
                                        prev_dens=prev_d)
                l_occ = l_occ + F.binary_cross_entropy_with_logits(
                    occ_logit, occ_t.type_as(occ_logit), reduction="mean")
                # 乘积期望密度 = sigmoid(占用) x softplus(条件密度),非负。
                # 与 decode_occ 同一输入通路(occ_inputs 兼容 2-D/3-D h)
                hn_d = wm._hn(h)
                zz_d = z_dec.unsqueeze(1).expand(-1, hn_d.shape[1], -1)
                pd_d = wm._pd(prev_d, zz_d, hn_d)
                h_d = wm.dens_trunk(torch.cat([zz_d, hn_d, pd_d], dim=-1))
                pred_d = (torch.sigmoid(occ_logit)
                          * F.softplus(wm.dens_val_head(h_d)).squeeze(-1))
        if want_kin:
            # F15:真值 z 逐格解出 [speed,vx,vz](KIN_COLS)。逐通道按 kin_var
            # (**数据集级**)归一 —— 单批方差在自由流/疏散尾声会塌 0,和 F12
            # 是同一个坑(教训 4),这里不重复踩。
            nodes_k = torch.as_tensor(sb_t["nodes"])
            tgt_k = nodes_k[:, :, list(KIN_COLS)]                   # [B,N,3]
            cm3 = torch.as_tensor(sb_t["cell_mask"]).unsqueeze(-1).to(tgt_k.dtype)
            # B3(2026-09-05):速度/流速在**空格上没有定义**(数据约定记 0)。
            # 不掩码时损失被 ~70% 的空格 0 目标主导,读出头学会「占得越满速度
            # 越大」—— FD 低密段预测反向(人越多越快)的根因(fd_compare.png
            # h=0 纯重建曲线在 ρ<0.4 趴 0,证明与滚动动力学无关)。occ>0 时按
            # 真密度阈值硬掩码,与 F16 意图头同一原则「空格的未定义量不贡献
            # 损失」。occ=0(默认)走原路径,行为逐位不变。
            occ = float(lambdas.get("kin_occ_min_dens", 0.0))
            if occ > 0.0:
                w_k = (nodes_k[:, :, DENS_COL] >= occ / _DENSITY_NORM
                       ).to(tgt_k.dtype).unsqueeze(-1) * cm3
            else:
                w_k = cm3
            pred_k = wm.decode_kinematics(z_dec, h, ctx_b)
            se_k = (((pred_k - tgt_k) ** 2) * w_k).sum((0, 1))
            l_kin = l_kin + (se_k / w_k.sum((0, 1)).clamp(min=1.0)
                             / wm.kin_var.clamp(min=1e-8)).sum()
        if want_intent:
            # F16:意图场。目标 = 节点尾部 MAX_EXITS 列意图块的**前 E 列**
            # (批内出口槽按 exit_idx 宽度对齐;布局各自的无效槽由 exit_mask
            # mask 成 -inf 再 softmax)。占用权重 = 真密度 —— 空格的意图未定义,
            # 不该贡献损失;CE 天然无量纲,直接绕开方差归一坑。
            nodes_i = torch.as_tensor(sb_t["nodes"])
            pred_i = wm.intent_logits(z_dec, h, ctx_b)              # [B,N,E]
            ncol = nodes_i.shape[-1]
            tgt_i = nodes_i[:, :, ncol - MAX_EXITS:][:, :, :pred_i.shape[-1]]
            ev = torch.as_tensor(ctx_b["exit_mask"]).bool()
            # 用有限大负数而不是 -inf:空格的目标全 0,0 × (-inf) = nan 会毒化
            # 整个加权和;-1e9 经 softmax 后概率仍为 0,数值上等价且安全。
            logp = F.log_softmax(
                pred_i.masked_fill(~ev.unsqueeze(1), -1e9), dim=-1)
            ce_i = -(tgt_i * logp).sum(-1)                          # [B,N]
            w = nodes_i[:, :, DENS_COL].detach().clamp(min=0.0)
            l_intent = l_intent + (w * ce_i).sum() / w.sum().clamp(min=1.0)
        if getattr(wm, "exit_arrivals", False) and (want_exit or want_exit_roll):
            # 方案11:通道=[队列_{t+1}, 到达_t](真值 z 监督)+服务层吞吐(滚动 z,
            # 与部署同口径: q^svc 从窗口起点真值队列出发, 递归 min(q+a,cap))。
            nodes_t = torch.as_tensor(sb_t["nodes"])
            sb_next, ctx_next = batch["steps"][t + 1]
            nodes_n = torch.as_tensor(sb_next["nodes"])
            ei = torch.as_tensor(ctx_b["exit_idx"])
            flat_t = nodes_t.reshape(-1, nodes_t.shape[-1])
            flat_n = nodes_n.reshape(-1, nodes_n.shape[-1])
            sel_t = flat_t.index_select(0, ei.reshape(-1)).reshape(*ei.shape, -1)
            sel_n = flat_n.index_select(0, ei.reshape(-1)).reshape(*ei.shape, -1)
            q_t = sel_t[..., EXIT_QUEUE_COL]
            q_n = sel_n[..., EXIT_QUEUE_COL]
            thr_n = sel_n[..., EXIT_THR_COL]
            arr_tgt = arrivals_from_states(q_t, q_n, thr_n)
            em_a = torch.as_tensor(ctx_b["exit_mask"])
            den_a = em_a.sum().clamp(min=1.0)
            if t == 0:
                q_svc = q_t.detach().clone()
            if want_exit:
                pred_e = wm.decode_exits(zs_true[t], h, ctx_b)
                for k_col, tgt in ((0, q_n), (1, arr_tgt)):
                    diff = (pred_e[..., k_col] - tgt) ** 2
                    peak = float(lambdas.get("exit_arrival_peak", 0.0))
                    if k_col == 1 and peak > 0.0:
                        ratio = (tgt / wm.exit_capacity(ctx_b).clamp(min=1e-8)).clamp(min=1.0)
                        diff = diff * (1.0 + peak * (ratio - 1.0))
                    l_exit = l_exit + _exit_col_loss(diff, em_a, den_a, k_col)
            if want_exit_roll:
                pred_r = wm.decode_exits(z_next, h, ctx_b)
                thr_svc, q_svc = wm.service_step(
                    q_svc, pred_r[..., 1], ctx_b, remaining=cohort_remaining)
                if wm.cohort_dynamics:
                    cohort_remaining = (cohort_remaining
                                        - thr_svc.sum(dim=-1)).clamp(min=0.0)
                    cohort_active = cohort_active * (1.0 - batch["dones"][:, t])
                    cohort_remaining = cohort_remaining * cohort_active
                l_exit_roll = l_exit_roll + _exit_col_loss(
                    (thr_svc - thr_n) ** 2, em_a, den_a, 2)
        elif want_exit:
            # F12:逐出口 [排队, 吞吐]。同样用真值 z(治的是读数,不是动力学),
            # 同样按目标方差归一(两列量级差一个数量级,不归一时吞吐会被排队淹没)。
            nodes = torch.as_tensor(sb_t["nodes"])
            ei = torch.as_tensor(ctx_b["exit_idx"])
            flat = nodes.reshape(-1, nodes.shape[-1])
            _cols = ([EXIT_QUEUE_COL, EXIT_THR_COL]
                     + ([EXIT_EVAC_COL] if getattr(wm, "exit_evac", False) else []))
            tgt_e = torch.stack([
                flat.index_select(0, ei.reshape(-1))[:, col] for col in _cols],
                dim=-1).reshape(*ei.shape, len(_cols))
            em = torch.as_tensor(ctx_b["exit_mask"]).unsqueeze(-1).to(tgt_e.dtype)
            pred_e = wm.decode_exits(zs_true[t], h, ctx_b)
            diff_e = pred_e - tgt_e
            if getattr(wm, "exit_util", False):
                # G11 实验 B:残差除以本出口容量 -> 监督目标=利用率(无量纲)。
                # evac 通道是占比,不除容量。
                _ncap = wm.exit_capacity(ctx_b).clamp(min=1e-8).unsqueeze(-1)
                if diff_e.shape[-1] == 3:
                    diff_e = torch.cat([diff_e[..., :2] / _ncap,
                                        diff_e[..., 2:]], dim=-1)
                else:
                    diff_e = diff_e / _ncap
            denom = em.sum().clamp(min=1.0)
            for k_col in range(diff_e.shape[-1]):
                l_exit = l_exit + _exit_col_loss(
                    diff_e[..., k_col] ** 2, em.squeeze(-1), denom, k_col)
        if want_exit_roll and not getattr(wm, "exit_arrivals", False):
            # F13-b:在**想象出来的** z 上也训出口头 —— 它被用在哪就在哪训。
            # 实测同一个头喂真值 z 排序 −0.54、喂滚动 z −0.87,说明分布不匹配在加害。
            sb_n, ctx_n = batch["steps"][t + 1]
            nodes_n = torch.as_tensor(sb_n["nodes"])
            ei_n = torch.as_tensor(ctx_n["exit_idx"])
            flat_n = nodes_n.reshape(-1, nodes_n.shape[-1])
            sel_n = flat_n.index_select(0, ei_n.reshape(-1))
            _ncols = ([EXIT_QUEUE_COL, EXIT_THR_COL]
                      + ([EXIT_EVAC_COL] if getattr(wm, "exit_evac", False) else []))
            tgt_n = torch.stack([sel_n[:, col] for col in _ncols],
                                dim=-1).reshape(*ei_n.shape, len(_ncols))
            em_n = torch.as_tensor(ctx_n["exit_mask"]).to(tgt_n.dtype)
            _, h_n = wm.encode_ctx(ctx_n)
            pred_n = wm.decode_exits(z_next, h_n, ctx_n)
            diff_n = pred_n - tgt_n
            if getattr(wm, "exit_util", False):
                _ncap2 = wm.exit_capacity(ctx_n).clamp(min=1e-8).unsqueeze(-1)
                if diff_n.shape[-1] == 3:
                    diff_n = torch.cat([diff_n[..., :2] / _ncap2,
                                        diff_n[..., 2:]], dim=-1)
                else:
                    diff_n = diff_n / _ncap2
            den_n = em_n.sum().clamp(min=1.0)
            for k_col in range(diff_n.shape[-1]):
                l_exit_roll = l_exit_roll + _exit_col_loss(
                    diff_n[..., k_col] ** 2, em_n, den_n, k_col)
        # 轮 c(2026-09-17):以概率 z_refresh 把滚动 z 重置为**初始窗编码**——
        # 42 窗长滚动中初始 occupancy 信息单调衰减(幅度压缩的候选根因 c);
        # 概率性重注入让"从当前状态滚动"与"初始条件不忘"共存。
        if z_refresh > 0.0 and refresh_z is not None \
                and float(torch.rand(())) < z_refresh:
            z = refresh_z
        z = z_next
    l_var = _variance_hinge(torch.stack(zs_true[:k + 1]).reshape(-1, wm.z_dim))
    loss = (lambdas.get("c", 0.5) * l_c / k + lambdas.get("r", 1.0) * l_r / k
            + lambdas.get("v", 0.5) * l_v / k + lambdas.get("d", 0.1) * l_d / k
            + lambdas.get("inv", 1.0) * l_inv / k
            + lambdas.get("var", 1.0) * l_var
            + lam_dens * l_dens / k
            + lam_exit * l_exit / k
            + lam_exit_roll * l_exit_roll / k
            + lam_kin * l_kin / k
            + lam_intent * l_intent / k
            + lam_mass * l_mass / k
            + lam_dens * l_occ / k)
    return {"loss": loss, "l_c": l_c / k, "l_r": l_r / k, "l_v": l_v / k,
            "l_d": l_d / k, "l_inv": l_inv / k, "l_var": l_var,
            "l_dens": l_dens / k, "l_mass": l_mass / k,
            "l_occ": l_occ / k, "l_exit": l_exit / k,
            "l_exit_roll": l_exit_roll / k,
            "l_kin": l_kin / k, "l_intent": l_intent / k}
