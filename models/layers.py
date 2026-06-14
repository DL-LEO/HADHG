import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import numpy as np
from torch.nn import init


# from torch_geometric.nn.inits import zeros

class HADHG_conv(nn.Module):
    # *后为命名关键字参数
    def __init__(self, in_ft, out_ft, bias, use_residual, HADHG_activate):
        super(HADHG_conv, self).__init__()
        self.use_residual = use_residual
        self.HADHG_activate = HADHG_activate
        self.weight1 = Parameter(torch.Tensor(in_ft, out_ft))
        self.weight2 = Parameter(torch.Tensor(out_ft, out_ft))
        if bias:
            self.bias = Parameter(torch.Tensor(out_ft))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        r""" Initialization methods
        reference https://pytorch.org/docs/stable/nn.init.html
        torch.manual_seed(10000)
        nn.init.kaiming_normal_(self.weight.data)
        nn.init.uniform_(self.weight.data)
        nn.init.normal_(self.weight.data)
        nn.init.constant_(self.weight.data, 0.3)
        nn.init.ones_(self.weight.data)
        nn.init.zeros_(self.weight.data)
        nn.init.eye_(self.weight.data)
        nn.init.xavier_uniform_(self.weight.data, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_normal_(self.weight.data)
        nn.init.kaiming_uniform_(self.weight.data, mode='fan_in', nonlinearity='relu')
        nn.init.kaiming_normal_(self.weight.data, mode='fan_out', nonlinearity='relu')
        nn.init.trunc_normal_(self.weight.data)
        nn.init.orthogonal_(self.weight.data)
        """
        stdv = 1. / math.sqrt(self.weight1.size(1))
        self.weight1.data.uniform_(-stdv, stdv)
        self.weight2.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)
            # nn.init.kaiming_normal_(self.bias.data)
            # nn.init.normal_(self.bias.data)
            # nn.init.uniform_(self.bias.data)

    def forward(self, x, G):
        x = x.matmul(self.weight1)
        if self.bias is not None:
            x = x + self.bias
        if self.HADHG_activate:
            x = F.relu(x)
            x = x.matmul(self.weight2)

        if self.use_residual:
            x = torch.sparse.mm(G, x) + x
        else:
            x = torch.sparse.mm(G, x)
        return x


class HADHG_fc(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(HADHG_fc, self).__init__()
        self.fc = nn.Linear(in_ch, out_ch)

    def forward(self, x):
        return self.fc(x)


class HADHG_embedding(nn.Module):
    def __init__(self, in_ch, n_hid, dropout=0.5):
        super(HADHG_embedding, self).__init__()
        self.dropout = dropout
        self.hgc1 = HADHG_conv(in_ch, n_hid)
        self.hgc2 = HADHG_conv(n_hid, n_hid)

    def forward(self, x, G):
        x = F.relu(self.hgc1(x, G))
        x = F.dropout(x, self.dropout)
        x = F.relu(self.hgc2(x, G))
        return x


class HADHG_classifier(nn.Module):
    def __init__(self, n_hid, n_class):
        super(HADHG_classifier, self).__init__()
        self.fc1 = nn.Linear(n_hid, n_class)

    def forward(self, x):
        x = self.fc1(x)
        return x


class HADHG_last_conv(nn.Module):
    def __init__(self, in_ft, out_ft, bias=False):
        super(HADHG_last_conv, self).__init__()
        self.weight = Parameter(torch.Tensor(in_ft, out_ft))
        if bias:
            self.bias = Parameter(torch.Tensor(out_ft))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        r""" Initialization methods
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        nn.init.kaiming_normal_(self.weight.data)
        nn.init.uniform_(self.weight.data)
        nn.init.normal_(self.weight.data)
        nn.init.constant_(self.weight.data, 0.3)
        nn.init.ones_(self.weight.data)
        nn.init.zeros_(self.weight.data)
        nn.init.eye_(self.weight.data)
        nn.init.xavier_uniform_(self.weight.data, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_normal_(self.weight.data)
        nn.init.kaiming_uniform_(self.weight.data, mode='fan_in', nonlinearity='relu')
        nn.init.kaiming_normal_(self.weight.data, mode='fan_out', nonlinearity='relu')
        nn.init.trunc_normal_(self.weight.data)
        """
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x: torch.Tensor):
        x = x.matmul(self.weight)
        if self.bias is not None:
            x = x + self.bias

        return x


class HADHG_center_attention_W(nn.Module):
    def __init__(self, n_class, center_att_hid, sub_row_index, sub_row_forQ):
        super(HADHG_center_attention_W, self).__init__()
        self.sub_row_index = sub_row_index
        self.sub_row_forQ = sub_row_forQ
        self.weight_qkv_tensor = Parameter(torch.empty((3, n_class, int(center_att_hid))))  # (3: Wq|Wk|Wv, n_class, hidden)
        self.reset_parameters()

    def reset_parameters(self):
        """
        Setting a=sqrt(5) in kaiming_uniform is the same as initializing with
        uniform(-1/sqrt(in_features), 1/sqrt(in_features)). For details, see
        https://github.com/pytorch/pytorch/issues/57109
        init.kaiming_uniform_(self.weight_qkv_tensor, a=math.sqrt(5))
        stdv = 1. / math.sqrt(self.weight_qkv_tensor.size(2))
        self.weight_qkv_tensor.data.uniform_(-stdv, stdv)
        """
        init.ones_(self.weight_qkv_tensor.data)

    # def forward(self, HyperEdge_tensor, FC1_W, FC2_W):  # HyperEdge_tensor -> (|E| * 2K * n_class)
    #     device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    #     var_HyperEdge = torch.zeros((HyperEdge_tensor.shape[0], HyperEdge_tensor.shape[0])).to(device)
    #
    #     for i in range(HyperEdge_tensor.shape[0]):  # (2K * n_class)
    #         Q = torch.matmul(HyperEdge_tensor[i, self.sub_row_forQ, :],
    #                          self.weight_qkv_tensor[0, :, :])  # (2 * center_att_hid)
    #         if len(Q.size()) == 1:
    #             Q = Q.unsqueeze(0)
    #         K = torch.matmul(HyperEdge_tensor[i, self.sub_row_index, :],
    #                          self.weight_qkv_tensor[1, :, :])  # (2K_nei * center_att_hid)
    #         V = torch.matmul(HyperEdge_tensor[i, self.sub_row_index, :],
    #                          self.weight_qkv_tensor[2, :, :])  # (2K_nei * center_att_hid)
    #         this_tranformed_label_tensor = torch.matmul(F.softmax(torch.matmul(Q, K.T) / np.sqrt(K.shape[1]), dim=1), V)  # (2 * center_att_hid)
    #         hidden1 = F.relu(FC1_W(this_tranformed_label_tensor))  # (2 * center_att_hid) * (center_att_hid * n_class)
    #         this_edge_att_scar = FC2_W(hidden1.view(-1))  # (1 * 2n_class) * (2n_class * 1)
    #         var_HyperEdge[i, i] = this_edge_att_scar
    #
    #     return var_HyperEdge

    def forward(self, HyperEdge_tensor, FC1_W, FC2_W):
        # 利用广播机制，投影计算得到 Q: [|E|, 1, hidden], K: [|E|, K, hidden], Q: [|E|, K, hidden]
        Q = torch.matmul(HyperEdge_tensor[:, [self.sub_row_forQ]],  # [|E|, 1, n_class]
                         self.weight_qkv_tensor[0])  # [n_class, hidden]
        K = torch.matmul(HyperEdge_tensor[:, self.sub_row_index],  # [|E|, K, n_class]
                         self.weight_qkv_tensor[1])   # [n_class, hidden]
        V = torch.matmul(HyperEdge_tensor[:, self.sub_row_index],   # [|E|, K, n_class]
                         self.weight_qkv_tensor[2])   # [n_class, hidden]

        # 利用批量乘计算注意力（保持批量维度）
        attn_scores = torch.bmm(Q, K.transpose(1, 2))  # [|E|, 1, K]
        attn_scores = attn_scores / np.sqrt(K.size(-1))
        attn_weights = F.softmax(attn_scores, dim=-1)  # 沿邻居维度归一化

        # 上下文向量计算
        context = torch.bmm(attn_weights, V)

        # 全连接处理（保持维度一致性）
        hidden = F.relu(FC1_W(context.squeeze()))  # 压缩查询维度 [|E|, hidden]
        diag_values = FC2_W(hidden).squeeze(-1)

        return torch.diag_embed(diag_values).to_sparse_coo()


class HADHG_center_attention_H(nn.Module):
    def __init__(self, n_class, center_att_hid, sub_row_index, sub_row_forQ, sorted_dis_mat):
        super(HADHG_center_attention_H, self).__init__()
        self.sub_row_index = sub_row_index
        self.sub_row_forQ = sub_row_forQ
        self.sorted_dis_mat = sorted_dis_mat
        self.weight_qkv_tensor = Parameter(torch.empty((3, n_class, center_att_hid)))

        self.reset_parameters()

    def reset_parameters(self):
        """
        Setting a=sqrt(5) in kaiming_uniform is the same as initializing with
        uniform(-1/sqrt(in_features), 1/sqrt(in_features)). For details, see
        https://github.com/pytorch/pytorch/issues/57109
        init.kaiming_uniform_(self.weight_qkv_tensor, a=math.sqrt(5))
        stdv = 1. / math.sqrt(self.weight_qkv_tensor.size(2))
        self.weight_qkv_tensor.data.uniform_(-stdv, stdv)
        """
        init.ones_(self.weight_qkv_tensor.data)

    def forward(self, HyperEdge_tensor, FC1_H, FC2_H):
        # 利用广播机制，投影计算得到 Q: [|E|, 1, hidden], K: [|E|, K, hidden], Q: [|E|, K, hidden]
        Q = torch.matmul(HyperEdge_tensor[:, [self.sub_row_forQ]],  # [|E|, 1, n_class]
                         self.weight_qkv_tensor[0])  # [n_class, hidden]
        K = torch.matmul(HyperEdge_tensor[:, self.sub_row_index],  # [|E|, K, n_class]
                         self.weight_qkv_tensor[1])  # [n_class, hidden]
        V = torch.matmul(HyperEdge_tensor[:, self.sub_row_index],  # [|E|, K, n_class]
                         self.weight_qkv_tensor[2])  # [n_class, hidden]

        # 注意力计算（保持批量维度）
        # 此处利用批量乘计算注意力
        attn_scores = torch.bmm(Q, K.transpose(1, 2))  # [|E|, 1, K]
        attn_scores = attn_scores / np.sqrt(K.size(-1))
        attn_weights = F.softmax(attn_scores, dim=-1)  # 沿邻居维度归一化

        # 上下文向量计算
        context = torch.bmm(attn_weights, V)

        # 全连接处理（保持维度一致性）
        hidden = F.relu(FC1_H(context.squeeze()))  # 压缩查询维度 [|E|, hidden]
        edge_att_vecs = F.softmax(FC2_H(hidden), dim=1)

        # 构建稀疏矩阵
        n_edges = HyperEdge_tensor.size(0)
        var_HyperH = torch.zeros((n_edges, n_edges), device=HyperEdge_tensor.device)
        # 使用批量索引填充
        rows = self.sorted_dis_mat.T.reshape(-1)  # 转置后展开为 [|E|*K_nei]
        cols = torch.arange(n_edges, device=HyperEdge_tensor.device).repeat_interleave(self.sorted_dis_mat.size(0))
        values = edge_att_vecs.reshape(-1)  # 展开为 [|E|*K_nei]

        var_HyperH[rows, cols] = values

        DV2_H = torch.nn.functional.normalize(var_HyperH, p=1, dim=1).to_sparse_coo()
        invDE_HT_DV2 = torch.nn.functional.normalize(var_HyperH, p=1, dim=0).T.to_sparse_coo()

        return DV2_H, invDE_HT_DV2, var_HyperH

    # def forward(self, HyperEdge_tensor, FC1_H, FC2_H, dis_mat, H, K_nei):  # HyperEdge_tensor -> (|E| * 2K * n_class)
    #     device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    #     if type(H) != torch.Tensor:
    #         H = torch.Tensor(H).to(device)
    #     if type(dis_mat) != torch.Tensor:
    #         dis_mat = torch.Tensor(dis_mat).to(device)
    #     # dis_mat_index = torch.where(H > 0, dis_mat, torch.inf)
    #     # sorted_dis_mat = torch.argsort(dis_mat_index, dim=0)[:K_nei]
    #     sorted_dis_mat = torch.argsort(dis_mat, dim=0)[:K_nei]
    #     var_HyperH = torch.zeros((HyperEdge_tensor.shape[0], HyperEdge_tensor.shape[0])).to(device)
    #     for i in range(HyperEdge_tensor.shape[0]):  # (2K * n_class)
    #         Q = torch.matmul(HyperEdge_tensor[i, self.sub_row_forQ, :],
    #                          self.weight_qkv_tensor[0, :, :])  # (2 * center_att_hid)
    #         if len(Q.size()) == 1:
    #             Q = Q.unsqueeze(0)
    #         K = torch.matmul(HyperEdge_tensor[i, self.sub_row_index, :], self.weight_qkv_tensor[1, :, :])  # (2K_nei * center_att_hid)
    #         V = torch.matmul(HyperEdge_tensor[i, self.sub_row_index, :], self.weight_qkv_tensor[2, :, :])  # (2K_nei * center_att_hid)
    #         this_transformed_label_tensor = torch.matmul(F.softmax(torch.matmul(Q, K.T) / np.sqrt(Q.shape[1]), dim=1), V)  # (2 * center_att_hid)
    #         hidden1 = F.relu(FC1_H(this_transformed_label_tensor.view(-1)))  # (1 * 2center_att_hid) * (2center_att_hid * K_nei)
    #         this_edge_att_vec = FC2_H(hidden1)  # (1 * K_nei) * (K_nei * K_nei)
    #         var_HyperH[sorted_dis_mat[:, i], i] = F.softmax(this_edge_att_vec)  # 防止出现负数，后续torch.nn.functional.normalize不能是负
    #
    #     DV2_H = torch.nn.functional.normalize(var_HyperH, p=1, dim=1).to_sparse_coo()
    #     invDE_HT_DV2 = torch.nn.functional.normalize(var_HyperH, p=1, dim=0).T.to_sparse_coo()
    #
    #     return DV2_H, invDE_HT_DV2, var_HyperH

class HADHG_center_attention_WH(nn.Module):
    def __init__(self, n_class, center_att_hid, sub_row_index, sub_row_forQ, sorted_dis_mat):
        super(HADHG_center_attention_WH, self).__init__()
        self.sub_row_index = sub_row_index
        self.sub_row_forQ = sub_row_forQ
        self.weight_qkv_tensor = Parameter(torch.empty((3, n_class, center_att_hid)))  # (3: Wq|Wk|Wv, n_class, hidden)
        self.sorted_dis_mat = sorted_dis_mat
        self.reset_parameters()

    def reset_parameters(self):
        init.ones_(self.weight_qkv_tensor.data)

    def forward(self, HyperEdge_tensor, FC1_W, FC2_W, FC1_H, FC2_H):
        Q = torch.matmul(HyperEdge_tensor[:, [self.sub_row_forQ]],  # [|E|, 1, n_class]
                         self.weight_qkv_tensor[0])  # [n_class, hidden]
        K = torch.matmul(HyperEdge_tensor[:, self.sub_row_index],  # [|E|, K, n_class]
                         self.weight_qkv_tensor[1])  # [n_class, hidden]
        V = torch.matmul(HyperEdge_tensor[:, self.sub_row_index],  # [|E|, K, n_class]
                         self.weight_qkv_tensor[2])  # [n_class, hidden]

        # 注意力计算（保持批量维度）
        attn_scores = torch.bmm(Q, K.transpose(1, 2))  # [|E|, 1, K]
        attn_scores = attn_scores / np.sqrt(K.size(-1))
        attn_weights = F.softmax(attn_scores, dim=-1)  # 沿邻居维度归一化

        # 上下文向量计算
        context = torch.bmm(attn_weights, V)

        # var_W
        hidden1 = F.relu(FC1_W(context.squeeze()))  # 压缩查询维度 [|E|, hidden]
        diag_values = FC2_W(hidden1).squeeze(-1)
        var_W = torch.diag_embed(diag_values).to_sparse_coo()

        # var_H
        # 全连接处理（保持维度一致性）
        hidden2 = F.relu(FC1_H(context.squeeze()))  # 压缩查询维度 [|E|, hidden]
        edge_att_vecs = F.softmax(FC2_H(hidden2), dim=1)
        # 构建稀疏矩阵
        n_edges = HyperEdge_tensor.size(0)
        var_HyperH = torch.zeros((n_edges, n_edges), device=HyperEdge_tensor.device)
        # 使用批量索引填充
        rows = self.sorted_dis_mat.T.reshape(-1)  # 转置后展开为 [|E|*K_nei]
        cols = torch.arange(n_edges, device=HyperEdge_tensor.device).repeat_interleave(self.sorted_dis_mat.size(0))
        values = edge_att_vecs.reshape(-1)  # 展开为 [|E|*K_nei]

        var_HyperH[rows, cols] = values

        DV2_H = torch.nn.functional.normalize(var_HyperH, p=1, dim=1).to_sparse_coo()
        invDE_HT_DV2 = torch.nn.functional.normalize(var_HyperH, p=1, dim=0).T.to_sparse_coo()

        return var_W, var_HyperH, DV2_H, invDE_HT_DV2


