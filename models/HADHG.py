import numpy as np
import torch
from torch import nn
from models import HADHG_conv, HADHG_last_conv, HADHG_center_attention_W, HADHG_center_attention_H, HADHG_center_attention_WH
import torch.nn.functional as F


class HADHG(nn.Module):
    def __init__(self, in_ch, n_class, dis_mat, cfg, HyperEdge_tensor, H):
        global sub_row_index, sub_row_forQ
        super(HADHG, self).__init__()
        self.f4 = None
        self.f3 = None
        self.f2 = None
        self.f1 = None
        self.f0 = None
        n_hid = cfg['n_hid']
        dropout = cfg['drop_out']
        self.K = cfg["K_neigs"][0]
        use_residual = cfg['use_residual']
        HADHG_activate = cfg["HADHG_activate"]
        self.use_selfatt_varW = cfg["use_self_attention_varW"]
        self.use_selfatt_varH = cfg["use_self_attention_varH"]
        use_label_hypertensor = cfg["use_label_hypertensor"]
        use_nei_hypertensor = cfg["use_nei_hypertensor"]
        self.dropout = dropout
        self.dis_mat = dis_mat
        self.H = H

        # ------------------------------------------------  HADHG model set  --------------------------------------- #
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.hgc1 = HADHG_conv(in_ch, n_hid, True, use_residual, HADHG_activate)
        self.hgc2 = HADHG_conv(n_hid, n_hid, True, use_residual, HADHG_activate)
        # self.hgc3 = HADHG_conv(n_hid, n_hid, True, use_residual)
        self.hgc3 = HADHG_last_conv(n_hid, n_class)
        # self.hgc3 = HADHG_classifier(n_hid, n_class)
        # self.hgc4 = HADHG_last_conv(in_ch, n_class)

        # ------------------------------------------------  Data select -------------------------------------------- #
        assert self.use_selfatt_varW or self.use_selfatt_varH  # At least use one of them
        if self.use_selfatt_varW or self.use_selfatt_varH:
            if use_label_hypertensor is True and use_nei_hypertensor is False:
                sub_row_index = np.arange(0, self.K)
                sub_row_forQ = 0
            elif use_label_hypertensor is False and use_nei_hypertensor is True:
                sub_row_index = np.arange(self.K, 2 * self.K)
                sub_row_forQ = self.K
            elif use_label_hypertensor is True and use_nei_hypertensor is True:
                sub_row_index = np.arange(0, 2 * self.K)
                sub_row_forQ = [0, self.K]
            else:
                raise Exception("Please use either label_hypertensor or nei_hypertensor, not all false!")

        # --------------------------------------------  Var model set  ---------------------------------------------- #
        self.bn1 = nn.BatchNorm1d(n_hid)  # 第一层后
        self.bn2 = nn.BatchNorm1d(n_hid)  # 第一层后

        self.HyperEdge_tensor = HyperEdge_tensor.to(device)
        # 注意力Q、K、V隐层数量, change me!
        center_att_hid = cfg["center_att_hid"] # int(sub_row_index.size/ HyperEdge_tensor.shape[1])
        if self.use_selfatt_varW and not self.use_selfatt_varH:
            FC_hidden_W = n_class  # Change me, can not be related with n_class
            self.center_attention_W = HADHG_center_attention_W(n_class, center_att_hid, sub_row_index,
                                                             sub_row_forQ)
            self.FC1_W = nn.Linear(center_att_hid, FC_hidden_W, bias=False)
            if use_label_hypertensor and use_nei_hypertensor:
                self.FC2_W = nn.Linear(2*FC_hidden_W, 1, bias=False)
            else:
                self.FC2_W = nn.Linear(FC_hidden_W, 1, bias=False)
        if self.use_selfatt_varH and not self.use_selfatt_varW:
            FC_hidden_H = self.K  # Change me, can not be related with K_neighs
            if type(dis_mat) != torch.Tensor:
                dis_mat = torch.Tensor(dis_mat).to(device)
            sorted_dis_mat = torch.argsort(dis_mat, dim=0)[: self.K]

            # Change me, can not be related with self.K
            self.center_attention_H = HADHG_center_attention_H(n_class, center_att_hid, sub_row_index,
                                                             sub_row_forQ, sorted_dis_mat)
            if use_label_hypertensor and use_nei_hypertensor:
                self.FC1_H = nn.Linear(2*center_att_hid, FC_hidden_H, bias=False)
            else:
                self.FC1_H = nn.Linear(center_att_hid, FC_hidden_H, bias=False)
            self.FC2_H = nn.Linear(FC_hidden_H, self.K, bias=False)

        if self.use_selfatt_varW and self.use_selfatt_varH:
            FC_hidden_W = n_class  # Change me, can not be related with n_class
            self.FC1_W = nn.Linear(center_att_hid, FC_hidden_W, bias=False)
            if use_label_hypertensor and use_nei_hypertensor:
                self.FC2_W = nn.Linear(2*FC_hidden_W, 1, bias=False)
            else:
                self.FC2_W = nn.Linear(FC_hidden_W, 1, bias=False)

            FC_hidden_H = self.K  # Change me, can not be related with K_neighs
            if type(dis_mat) != torch.Tensor:
                dis_mat = torch.Tensor(dis_mat).to(device)
            sorted_dis_mat = torch.argsort(dis_mat, dim=0)[: self.K]
            if use_label_hypertensor and use_nei_hypertensor:
                self.FC1_H = nn.Linear(2*center_att_hid, FC_hidden_H, bias=False)
            else:
                self.FC1_H = nn.Linear(center_att_hid, FC_hidden_H, bias=False)
            self.FC2_H = nn.Linear(FC_hidden_H, self.K, bias=False)

            self.center_attention_WH = \
                HADHG_center_attention_WH(n_class, center_att_hid, sub_row_index, sub_row_forQ, sorted_dis_mat)

    def forward(self, x, DV2_H, invDE_HT_DV2):
        # 原始特征
        self.f0 = x
        var_W, var_HyperH = None, None

        if self.use_selfatt_varW and not self.use_selfatt_varH:
            var_W = self.center_attention_W(self.HyperEdge_tensor, self.FC1_W, self.FC2_W)

        if self.use_selfatt_varH and not self.use_selfatt_varW:
            DV2_H, invDE_HT_DV2, var_HyperH =\
                self.center_attention_H(self.HyperEdge_tensor, self.FC1_H, self.FC2_H)

        if self.use_selfatt_varW and self.use_selfatt_varH:
            var_W, var_HyperH, DV2_H, invDE_HT_DV2 = \
                self.center_attention_WH(self.HyperEdge_tensor, self.FC1_W, self.FC2_W, self.FC1_H, self.FC2_H)

        # Reconstruct G
        if self.use_selfatt_varW:
            G = torch.sparse.mm(torch.sparse.mm(DV2_H, var_W), invDE_HT_DV2)
        else:
            G = torch.sparse.mm(DV2_H, invDE_HT_DV2)

        # HADHG 第一层特征
        x = F.relu(self.hgc1(x, G))
        # x = self.hgc1(x, G)
        self.f1 = x

        # 卷积层间dropout
        # x = F.dropout(x, self.dropout)  # 卷积层间dropout
        x = self.bn1(x)  # 添加BN层

        # HADHG 第二层特征
        x = F.relu(self.hgc2(x, G))
        # x = self.hgc2(x, G)
        self.f2 = x

        x = self.bn2(x)  # 添加BN层

        # HADHG 第三层特征
        # x = F.relu(self.hgc3(x, G))
        # self.f3 = x

        # 全连接
        x = self.hgc3(x)
        self.f3 = x

        return x, var_W, var_HyperH


    def get_fea(self):
        return [self.f0, self.f1, self.f2, self.f3]
        # return [self.f0, self.f1, self.f2, self.f3, self.f4]
