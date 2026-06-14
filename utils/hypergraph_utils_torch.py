"""
Utility functions for Hypergraph
Author: Yifan Feng
Modified by Shaojun Liang @ Huazhong university of sci and tec
Modified data: November 2023
"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn import preprocessing
from scipy.sparse import csr_matrix


def Eu_dis(x):
    """
    Calculate the distance among each raw of x
    :param x: N X D
                N: the object number
                D: Dimension of the feature
    :return: N X N distance matrix
    """
    x = np.mat(x)
    aa = np.sum(np.multiply(x, x), 1)
    ab = x * x.T
    dist_mat = aa + aa.T - 2 * ab
    dist_mat[dist_mat < 0] = 0
    dist_mat = np.sqrt(dist_mat)
    dist_mat = np.maximum(dist_mat, dist_mat.T)
    return dist_mat


def feature_concat(*F_list, normal_col=False):
    """
    Concatenate multiple modality feature. If the dimension of a feature matrix is more than two,
    the function will reduce it into two dimension(using the last dimension as the feature dimension,
    the other dimension will be fused as the object dimension)
    :param F_list: Feature matrix list
    :param normal_col: normalize each column of the feature
    :return: Fused feature matrix
    """
    features = None
    for f in F_list:
        if f is not None and f != []:
            # deal with the dimension that more than two
            if len(f.shape) > 2:
                f = f.reshape(-1, f.shape[-1])
            # normal each column
            if normal_col:
                f_max = np.max(np.abs(f), axis=0)
                f = f / f_max
            # facing the first feature matrix appended to fused feature matrix
            if features is None:
                features = f
            else:
                features = np.hstack((features, f))
    if normal_col:
        features_max = np.max(np.abs(features), axis=0)
        features = features / features_max
    return features


def hyperedge_concat(*H_list):
    """
    Concatenate hyperedge group in H_list
    :param H_list: Hyperedge groups which contain two or more hypergraph incidence matrix
    :return: Fused hypergraph incidence matrix
    """
    H = None
    for h in H_list:
        if h is not None and h != []:
            # for the first H appended to fused hypergraph incidence matrix
            if H is None:
                H = h
            else:
                if type(h) != list:
                    H = np.hstack((H, h))
                else:
                    tmp = []
                    for a, b in zip(H, h):
                        tmp.append(np.hstack((a, b)))
                    H = tmp
    return H


def generate_G_from_H(H, variable_weight=False):
    """
    calculate G from hypgraph incidence matrix H
    :param H: hypergraph incidence matrix H
    :param variable_weight: whether the weight of hyperedge is variable
    :return: G
    """
    if type(H) != list:
        return _generate_G_from_H(H, variable_weight)
    else:
        G = []
        for sub_H in H:
            G.append(generate_G_from_H(sub_H, variable_weight))
        return G


def _generate_G_from_H(H, variable_weight=False):
    """
    calculate G from hypgraph incidence matrix H
    :param H: hypergraph incidence matrix H
    :param variable_weight: whether the weight of hyperedge is variable
    :return: G
    """
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    H = torch.Tensor(H).to(device)  # H = np.array(H)

    # n_edge = H.size(1)  # n_edge = H.shape[1]

    # the weight of the hyperedge
    W = torch.ones(H.size(1))  # W = np.ones(n_edge)
    W = torch.Tensor(W).to(device)

    # the degree of the node
    DV = torch.sum(H, axis=1)  # DV = np.sum(H * W, axis=1)

    # the degree of the hyperedge
    DE = torch.sum(H, axis=0)  # DE = np.sum(torch.mm(H, W), axis=0)

    invDE = torch.diag(DE.pow(-1))  # invDE = np.mat(np.diag(np.power(DE, -1)))
    DV2 = torch.diag(DV.pow(-0.5))  # DV2 = np.mat(np.diag(np.power(DV, -0.5)))
    W = torch.diag(W)  # W = np.mat(np.diag(W))
    # H = np.mat(H)
    HT = H.t()  # HT = H.T

    if variable_weight:
        DV2_H = torch.mm(DV2, H)  # DV2_H = DV2 * H
        invDE_HT_DV2 = torch.mm(torch.mm(invDE, HT), DV2)  # invDE_HT_DV2 = invDE * HT * DV2
        return DV2_H, W, invDE_HT_DV2
    else:
        # G = DV2 * H * W * invDE * HT * DV2
        G = torch.mm(torch.mm(torch.mm(torch.mm(torch.mm(DV2, H), W), invDE), HT), DV2)
        # G = torch.mm(torch.mm(torch.mm(torch.mm(DV2, H), invDE), HT), DV2)
        return G


def generate_G_from_H_my(H):
    """
    calculate G from hypgraph incidence matrix H
    :param strengthen_W: strengthen W
    :param H: hypergraph incidence matrix H
    :param variable_weight: whether the weight of hyperedge is variable
    :return: G
    """
    if type(H) != list:
        return _generate_G_from_H_my(H)
    else:
        G = []
        for sub_H in H:
            G.append(generate_G_from_H_my(sub_H))
        return G


def _generate_G_from_H_my(H):
    """
    calculate G from hypgraph incidence matrix H
    :param H: hypergraph incidence matrix H
    :param variable_weight: whether the weight of hyperedge is variable
    :return: G
    """
    # device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    # if type(H) != torch.Tensor:
    #     H = torch.Tensor(H)
    # if H.is_sparse != True:
    #     H = H.to_sparse_coo()# H = np.array(H)
    # if H.is_cuda == False:
    #     H = H.to(device)
    #
    # # the weight of the hyperedge
    # W = torch.ones(H.size(1))  # W = np.ones(n_edge)
    # W = torch.diag(W).to_sparse_coo().to(device)  # W = np.mat(np.diag(W))
    # # the degree of the node
    # DV = torch.sparse.sum(H, dim=[1])  # DV = np.sum(H * W, axis=1)
    # # the degree of the hyperedge
    # DE = torch.sparse.sum(H, dim=[0])  # DE(i) == K_neigs, DE = np.sum(torch.mm(H, W), axis=0)
    # invDE = torch.diag(DE.to_dense().pow(-1)).to_sparse_coo()  # invDE = np.mat(np.diag(np.power(DE, -1)))
    # DV2 = torch.diag(DV.to_dense().pow(-0.5)).to_sparse_coo()  # DV2 = np.mat(np.diag(np.power(DV, -0.5)))
    # DV2_H = torch.sparse.mm(DV2, H)
    # invDE_HT_DV2 = torch.sparse.mm(torch.sparse.mm(invDE, H.t()), DV2)

    # =============================================================================================================== #
    # G = DV^(-1) * H * W * ( (H * DE^(-1)).T )
    # device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    device = torch.device('cuda:0')
    # device = "cpu"
    if type(H) != torch.Tensor:
        H = torch.Tensor(H)
    if H.is_sparse:
        H = H.to_dense()  # H = np.array(H)
    if not H.is_cuda:
        H = H.to(device)

    W = torch.ones(H.size(1))  # W = np.ones(n_edge)
    W = torch.diag(W).to_sparse_coo().to(device)  # W = np.mat(np.diag(W))

    DV2_H = torch.nn.functional.normalize(H, p=1, dim=1).to_sparse_coo().to(
        device)  # DV^(-1)*H, i.e. normalize H along row

    # ( H*DE^(-1) ).T, i.e. normalize H along col, then transpose.
    invDE_HT_DV2 = torch.nn.functional.normalize(H, p=1, dim=0).T.to_sparse_coo().to(device)

    # ================================================================================================================ #
    # HT = H.t()  # HT = H.T
    # if variable_weight:
    #     DV2_H = torch.sparse.mm(DV2, H)  # DV2_H = DV2 * H
    #     invDE_HT_DV2 = torch.sparse.mm(torch.sparse.mm(invDE, HT), DV2)  # invDE_HT_DV2 = invDE * HT * DV2
    #     return DV2_H, W, invDE_HT_DV2
    # else:  # static weight
    #     # G = DV2 * H * W * invDE * HT * DV2
    #     G = torch.sparse.mm(torch.sparse.mm(torch.sparse.mm(torch.sparse.mm(torch.sparse.mm(DV2, H), W), invDE), HT), DV2)
    #     # G = torch.mm(torch.mm(torch.mm(torch.mm(DV2, H), invDE), HT), DV2)
    #     return G
    # ================================================================================================================ #

    return DV2_H, W, invDE_HT_DV2


def construct_H_with_KNN_from_distance(dis_mat, k_neig, is_probH=False, m_prob=1):
    """
    construct hypregraph incidence matrix from hypergraph node distance matrix
    :param dis_mat: node distance matrix
    :param k_neig: K nearest neighbor
    :param is_probH: prob Vertex-Edge matrix or binary
    :param m_prob: prob
    :return: N_object X N_hyperedge
    """
    n_obj = dis_mat.shape[0]
    # construct hyperedge from the central feature space of each node
    n_edge = n_obj
    H = np.zeros((n_obj, n_edge))
    for center_idx in range(n_obj):
        dis_mat[center_idx, center_idx] = 0
        dis_vec = dis_mat[center_idx]
        nearest_idx = np.array(np.argsort(dis_vec)).squeeze()
        avg_dis = np.average(dis_vec)
        if not np.any(nearest_idx[:k_neig] == center_idx):
            nearest_idx[k_neig - 1] = center_idx

        for node_idx in nearest_idx[:k_neig]:
            if is_probH:
                H[node_idx, center_idx] = np.exp(-dis_vec[0, node_idx] ** 2 / (m_prob * avg_dis) ** 2)
            else:
                H[node_idx, center_idx] = 1.0
    return H


def construct_H_with_KNN(X, K_neigs=[10], split_diff_scale=False, is_probH=False, m_prob=1):
    """
    init multi-scale hypergraph Vertex-Edge matrix from original node feature matrix
    :param X: N_object x feature_number
    :param K_neigs: the number of neighbor expansion
    :param split_diff_scale: whether split hyperedge group at different neighbor scale
    :param is_probH: prob Vertex-Edge matrix or binary
    :param m_prob: prob
    :return: N_object x N_hyperedge
    """
    if len(X.shape) != 2:
        X = X.reshape(-1, X.shape[-1])

    if type(K_neigs) == list:  # int to list
        K_neigs = K_neigs[0]

    dis_mat = Eu_dis(X)  # Calculate the distance among each raw of x
    H = construct_H_with_KNN_from_distance(dis_mat, K_neigs, is_probH, m_prob)
    return H, dis_mat


def construct_H_with_eps(X, eps=1, is_probH=True, m_prob=1):
    if len(X.shape) != 2:
        X = X.reshape(-1, X.shape[-1])
    dis_mat = Eu_dis(X)
    n_obj = dis_mat.shape[0]
    # construct hyperedge from the central feature space of each node
    n_edge = n_obj
    H = np.zeros((n_obj, n_edge))
    for center_idx in range(n_obj):
        dis_mat[center_idx, center_idx] = 0
        dis_vec = dis_mat[center_idx]
        nearest_idx = np.argwhere((np.array(dis_vec).squeeze()) <= eps).squeeze()
        avg_dis = np.average(dis_vec)
        if not np.any(nearest_idx == center_idx):  # in the situation of eps_based, this step is useless.
            nearest_idx[-1] = center_idx
        if nearest_idx.size != 1:
            for node_idx in nearest_idx:
                if is_probH:
                    H[node_idx, center_idx] = np.exp(-dis_vec[0, node_idx] ** 2 / (m_prob * avg_dis) ** 2)
                else:
                    H[node_idx, center_idx] = 1.0
        else:  # eps is too small that only center_idx is the nearest neighbor of center_idx itself.
            H[center_idx, center_idx] = 1.0
            nearest_idx_knn = np.array(np.argsort(dis_vec)).squeeze()
            node_idx = nearest_idx_knn[1]
            if is_probH:
                H[node_idx, center_idx] = np.exp(-dis_vec[0, node_idx] ** 2 / (m_prob * avg_dis) ** 2)
            else:
                H[node_idx, center_idx] = 1.0
            print(f"Warning!!!, there is not any other node except itself around center_idx within eps "
                  f"distance, may be eps is to small.")

    return H


# -------------------------------------------------------------------------------------------------------------------- #
def self_attention_var_HyperEdge(Wq, Wk, Wv, Sita1, Sita2, HyperEdge_tensor):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    var_HyperEdge = torch.zeros((HyperEdge_tensor.shape[0], HyperEdge_tensor.shape[0])).to(device)
    for i in range(HyperEdge_tensor.shape[0]):  # (K * C)
        # By setting Q, transforming self attention to self attention.
        Q = Wq(HyperEdge_tensor[i, 0, :])  # (1 * C) @ (C * self_att_hid) -> (1 * self_att_hid)
        K = Wk(HyperEdge_tensor[i, :, :])  # (K * C) @ (C * self_att_hid) -> (K * self_att_hid)
        V = Wv(HyperEdge_tensor[i, :, :])  # (K * C) @ (C * self_att_hid) -> (K * self_att_hid)
        # (1 * self_att_hid) @ (self_att_hid * K) @ (K * self_att_hid) -> (1 * self_att_hid)
        att = torch.matmul(F.softmax(torch.matmul(Q, K.T) / np.sqrt(Q.shape[0]), dim=0), V)
        hidden1 = F.leaky_relu(Sita1(att))
        this_edge_att_scar = Sita2(hidden1)
        var_HyperEdge[i, i] = this_edge_att_scar

    return var_HyperEdge


def construct_HyperEdge_tensor(H, lbls, idx_test, idx_train, dis_mat, DV2_H, invDE_HT_DV2, cfg):
    if type(dis_mat) == np.matrix:
        dis_mat = dis_mat.A
    G_static = torch.sparse.mm(DV2_H, invDE_HT_DV2).to_dense().to("cpu")
    if type(G_static) == torch.Tensor:
        G_static = G_static.numpy()

    K = np.sum(H[:, 0]).astype(int)  # 设置的k近邻数
    train_lbls = lbls[idx_train].squeeze()  # 训练数据类标
    train_lbls_set = np.unique(train_lbls)  # 训练数据工况/故障类别集合（去重）

    # ----------------------------------- Label propagation processes ----------------------------------------- #
    # 更高效的方法在 evaluate_label_propagation_times.py 中, 这里由于lp只运行一次，数据不大的话可以直接采用该方法。
    one_hot = preprocessing.OneHotEncoder()  # preprocessing.OneHotEncoder(sparse=False)  # onehot pseudo label
    onehot_matrix = one_hot.fit_transform(lbls)  # preprocessing.OrdinalEncoder()
    # 判断如果onehot_matrix是csr_matrix则将其转为numpy
    if isinstance(onehot_matrix, csr_matrix):
        onehot_matrix = onehot_matrix.toarray()
    onehot_matrix[idx_test, :] = 0

    if cfg["use_G_label_propagation_residual"]:  # use residual
        propagated_lbls = np.matmul(G_static, onehot_matrix) + onehot_matrix
    else:
        propagated_lbls = np.matmul(G_static, onehot_matrix)
    if cfg["dynamic_label_propagation"]:
        # Evaluate the effect of label propagation, help to choose the best propagation iteration.
        label_propagation_sore = propagated_score(G_static, onehot_matrix, idx_train, train_lbls)
        propagated_lbls[idx_train, :] = onehot_matrix[idx_train, :]  # 训练数据标签初始化
        propagated_lbls = np.matmul(G_static, propagated_lbls)
        propagated_lbls[idx_train, :] = onehot_matrix[idx_train, :]   # 训练数据标签初始化
        propagated_lbls = np.matmul(G_static, propagated_lbls)
        # Do not reset the label of training data as last iteration

    # ------------------------------- End of label propagation processes ------------------------------------- #

    # 初始化超边Tensor(|E| * 2K ([ [label], [nei] ]) * |C|)
    if cfg["use_nei_hypertensor"]:
        HyperEdge_tensor = torch.Tensor(H.shape[1], 2*K, train_lbls_set.shape[0])
    else:
        HyperEdge_tensor = torch.Tensor(H.shape[1], K, train_lbls_set.shape[0])
    PE = position_encoder(K, onehot_matrix.shape[1])  # (K * C)

    # Prepare for Neighbor_based attention
    if cfg["use_nei_hypertensor"]:
        H2 = np.matmul(H, H.T)
        condition_matrix = np.empty((H.shape[0], 0))  # .astype(int)  # initialization
        invDc = np.empty((1, 0))  # initialization
        # Get invDc_matrix and condition matrix
        for condition, this_train_lbl in enumerate(train_lbls_set):  # 遍历工况/故障类别
            this_condition_train_indices = idx_train[train_lbls == this_train_lbl]  # 当下类别训练数据全局索引
            this_condition_vec = np.sum(H2[:, this_condition_train_indices], axis=1, keepdims=True)
            condition_matrix = np.concatenate((condition_matrix, this_condition_vec), axis=1)
            invDc = np.append(invDc, 1 / np.sum(np.sum(H[this_condition_train_indices, :], axis=1)))  # 当下工况所有训练数据节点的度的和的倒数
        invDc_matrix = np.diag(invDc)  # Will be used for neighbor matrix normalization

    for i in range(H.shape[1]):
        this_edge_k_neighbor_index = np.argwhere(H[:, i] > 0).squeeze()  # 当前超边K近邻全局索引，即每个节点相邻的K个近邻
        sorted_nearest_index = np.argsort(dis_mat[this_edge_k_neighbor_index, i])

        # edge_i_sub_matrix_fea = fts[this_edge_k_neighbor_index, :]  # (K *d)
        edge_i_sub_matrix_lbl = propagated_lbls[this_edge_k_neighbor_index, :]  # (K * C)
        if cfg["use_nei_hypertensor"]:
            edge_i_sub_matrix_nei = condition_matrix[this_edge_k_neighbor_index, :]  # (K * C)

        # sorted_edge_i_sub_matrix_fea = edge_i_sub_matrix_fea[sorted_nearest_index, :]  # fea_based按近邻情况从近到远排序
        sorted_edge_i_sub_matrix_lbl = edge_i_sub_matrix_lbl[sorted_nearest_index, :]  # label_based按近邻情况从近到远排序
        if cfg["use_nei_hypertensor"]:
            sorted_edge_i_sub_matrix_nei = edge_i_sub_matrix_nei[sorted_nearest_index, :]  # neighbor_based按近邻情况从近到远排序
            nor_edge_i_sub_matrix_nei = np.matmul(sorted_edge_i_sub_matrix_nei, invDc_matrix)  # neighbor_based按维度/列 归一化

        # final_edge_i_sub_matrix_fea = sorted_edge_i_sub_matrix_fea + PE
        final_edge_i_sub_matrix_lbl = sorted_edge_i_sub_matrix_lbl + PE  # label_based attention 添加位置编码 (K *d)
        if cfg["use_nei_hypertensor"]:
            final_edge_i_sub_matrix_nei = nor_edge_i_sub_matrix_nei + PE  # neighbor_based attention 添加位置编码 (K *d)
            catted_edge_i_sub_matrix = np.concatenate((final_edge_i_sub_matrix_lbl, final_edge_i_sub_matrix_nei), axis=0)
        else:
            catted_edge_i_sub_matrix = final_edge_i_sub_matrix_lbl
        # HyperEdge_tensor[i, 0, :] = torch.Tensor(final_edge_i_sub_matrix_fea)  # (i * 0 * K * d)  # fea_based matrix
        HyperEdge_tensor[i, :, :] = torch.Tensor(catted_edge_i_sub_matrix)  # (i * 2K * C)  # label_based matrix

    return HyperEdge_tensor


def propagated_score(G_static, onehot_matrix, idx_train, train_lbls):
    pp_score = np.zeros((7, 1))
    for pp_iter in range(7):
        onehot_matrix = np.matmul(G_static, onehot_matrix)
        condition_pp_score = 0
        for condition, this_train_lbl in enumerate(np.unique(train_lbls).astype(int)):  # 遍历工况/故障类别
            this_condition_train_indices = idx_train[train_lbls == this_train_lbl]  # 当下类别训练数据全局索引
            this_percent = this_condition_train_indices.shape[0] / train_lbls.shape[0]
            condition_pp_score = condition_pp_score + this_percent * np.mean(
                onehot_matrix[this_condition_train_indices, :][:, this_train_lbl] \
                / np.sum(onehot_matrix[this_condition_train_indices, :], axis=1))
        pp_score[pp_iter, :] = condition_pp_score  # / np.unique(train_lbls).size
    print(f"Label propagation score is: {pp_score}")
    return pp_score


def construct_HyperEdge_tensor_0(H, lbls, idx_train, dis_mat):
    if type(dis_mat) == np.matrix:
        dis_mat = dis_mat.A
    K = np.sum(H[:, 0]).astype(int)  # 设置的k近邻数
    train_lbls = lbls[idx_train].squeeze()  # 训练数据类标
    train_lbls_set = np.unique(train_lbls)  # 训练数据工况/故障类别集合（去重）
    H2 = np.matmul(H, H.T)
    condition_matrix = np.empty((H.shape[0], 0))  # .astype(int)  # 初始化
    invDc = np.empty((1, 0))
    for condition, this_train_lbl in enumerate(train_lbls_set):  # 遍历工况/故障类别
        this_condition_train_indices = idx_train[train_lbls == this_train_lbl]  # 当下类别训练数据全局索引
        this_condition_vec = np.sum(H2[:, this_condition_train_indices], axis=1, keepdims=True)
        condition_matrix = np.concatenate((condition_matrix, this_condition_vec), axis=1)
        invDc = np.append(invDc, 1 / np.sum(np.sum(H[this_condition_train_indices, :], axis=1)))  # 当下工况所有训练数据节点的度的和的倒数
    invDc_matrix = np.diag(invDc)
    # 按H中各个边的索引取出描述各个边特点的“超边矩阵”
    HyperEdge_tensor = torch.Tensor(H.shape[1], K, train_lbls_set.shape[0])  # 初始化超边Tensor
    PE = position_encoder(K, train_lbls_set.shape[0])  # (K * C)
    for i in range(H.shape[0]):
        this_edge_k_neighbor_index = np.argwhere(H[:, i] > 0).squeeze()  # 当前边K近邻全局索引
        edge_i_sub_matrix = condition_matrix[this_edge_k_neighbor_index, :]
        sorted_neartest_index = np.argsort(dis_mat[this_edge_k_neighbor_index, i])
        sorted_edge_i_sub_matrix = edge_i_sub_matrix[sorted_neartest_index, :]  # 按近邻情况从近到远排序
        nor_edge_i_sub_matrix = np.matmul(sorted_edge_i_sub_matrix, invDc_matrix)  # 按维度/列 归一化
        nor_edge_i_sub_matrix = nor_edge_i_sub_matrix + PE  # 添加位置编码
        HyperEdge_tensor[i, :, :] = torch.Tensor(nor_edge_i_sub_matrix)

    return HyperEdge_tensor


def position_encoder(token_num, dim_num):
    PE = np.zeros((token_num, dim_num))
    for i in range(token_num):
        for j in range(dim_num):
            if (j + 1) % 2 == 0:
                PE[i, j] = np.sin((i + 1) / np.power(10000, (j + 1) / dim_num))
            else:
                PE[i, j] = np.cos((i + 1) / np.power(10000, j / dim_num))
    return PE


# def dynamic_label_propagation():
#     hyperEdge_pseudoLabel = np.matmul(invDE_HT_DV2, onehot_matrix)
#     DV2_H[idx_test, :] = 0
#     H_hat = H
#     H_hat[idx_test, :] = 0
#     test_pseudoLabel = np.matmul(DV2_H, hyperEdge_pseudoLabel)
#
#     np.matmul(H_hat, test_pseudoLabel) + hyperEdge_pseudoLabel

# -------------------------------------------------------------------------------------------------------------------- #
def Hyper_Group(H, lbls, idx_train, dis_mat):
    K = np.sum(H[:, 0])  # 设置的k近邻数
    train_lbls = lbls[idx_train].squeeze()  # 训练数据类标
    train_lbls_set = np.unique(train_lbls)  # 训练数据工况/故障类别集合（去重）
    # added_H_cols = np.empty((H.shape[0], 0))  # 预设需添加的邻接矩阵列，列为零。
    group_keys = []
    Groups = []
    for condition, this_train_lbl in enumerate(train_lbls_set):  # 遍历工况/故障类别
        global_edge_indices = idx_train[train_lbls == this_train_lbl]  # 当下工况训练数据全局索引
        this_train_H = H[global_edge_indices, :][:, global_edge_indices]  # 取出当下故障下训练数据所在的边在H中所在列组成的子邻接矩阵
        # this_train_H = H[global_edge_indices, :]
        # 当下故障下找到的超团中边索引, 及各子团关键点索引
        this_Groups, this_subgroup_keys = find_hyper_group(this_train_H, global_edge_indices, K)
        # if len(this_Groups) > 1:
        H = reconstruct_H(H, this_Groups, K, dis_mat)
        group_keys.insert(condition, this_subgroup_keys)
        Groups.insert(condition, this_Groups)

    return H, group_keys, Groups


def reconstruct_H(H, this_Groups, K, dis_mat):
    # 根据团中子团的数量情况改变近邻数量
    for sub_group in range(len(this_Groups)):  # 遍历当下故障/工况所有子团
        temp_selected_subgroup_nodes = this_Groups[sub_group]
        len_subgroup = len(temp_selected_subgroup_nodes)  # 子团中节点的数量
        if len_subgroup == 1:  # 微团中节点数量为1个
            this_subgroup_nei = len_subgroup  # ceil取整
            for sub_node_index in temp_selected_subgroup_nodes:  # 遍历微团中的每个节点
                node_dis_vec = dis_mat[sub_node_index]  # 当下节点距离向量
                node_nei_idx = np.array(np.argsort(node_dis_vec)).squeeze()[:this_subgroup_nei + 1]  # 取除自己外最近邻连接
                H[:, sub_node_index] = 0
                H[node_nei_idx, sub_node_index] = 1

        else:  # 微团中节点数量大于等于K个
            # H_selected_matrix = H[temp_selected_subgroup_nodes, :][:, temp_selected_subgroup_nodes]
            H2_selected_matrix = np.matmul(H[temp_selected_subgroup_nodes, :], H[temp_selected_subgroup_nodes, :].T)
            H_selected_matrix = H2_selected_matrix - np.diag(np.diag(H2_selected_matrix))

            eigvalue, eigvector = np.linalg.eig(H_selected_matrix)  # 利用子矩阵特征向量中心性度量数据分布
            selected_eigvector = eigvector[:, np.argmax(np.real(eigvalue))]  # 特征值最大值对应的特征向量即为特征向量中心性
            mineig = selected_eigvector.min(axis=None, keepdims=True)
            maxeig = selected_eigvector.max(axis=None, keepdims=True)
            norm_selected_eigvector = (selected_eigvector - mineig) / (maxeig - mineig + np.exp(-10))
            this_subgroup_nei_vec = np.ceil(K * (1 + (norm_selected_eigvector)))  # 调整后超团中每个节点应该的近邻数

            for index, sub_node_index in enumerate(temp_selected_subgroup_nodes):  # 遍历超团中的每个节点
                node_dis_vec = dis_mat[sub_node_index]  # 当下节点距离向量
                node_nei_idx = np.array(np.argsort(node_dis_vec)).squeeze()[:int(this_subgroup_nei_vec[index])]  # 动态近邻
                H[:, sub_node_index] = 0
                H[node_nei_idx, sub_node_index] = 1

    return H


def find_hyper_group(H_row, global_edge_indices, K):  # 在某一故障/工况下寻找超团
    H2 = np.matmul(H_row, H_row.T)  # 当下工况训练数据通过所有数据可到达当下工况数据的矩阵
    norm_H2 = H2 - np.diag(np.diag(H2))
    mask_H2 = np.sign(H2)  # 0-1化
    norm_mask_H2 = mask_H2 - np.diag(np.diag(mask_H2))  # 去对角线
    # edge_indices = np.arange(H.shape[1])  # 当下故障训练集边的索引全集[0 ~ |e_this_train |-1 ]
    edge_indices = np.arange(H_row.shape[0])

    Groups = []  # 存放所有超团索引
    this_subgroup_keys = []  # 本类故障类训练数据中各子团关键节点索引，后续将连接本故障类所有关键节点作为额外超边。
    Group_amount = 0
    # for edge_index in edge_indices:
    while True:
        if edge_indices.shape[0] > 0:  # 若还有未处理的当下故障训练数据，则继续寻找超图（可能有多个），否则此故障下训练数据全部处理完毕。
            edge_index = edge_indices[0]  # 选取剩余未遍历训练数据的边（第一个）
            group = np.array([edge_index])  # 将第一个边的索引放入超团集合
            nei_edge_indices = np.argwhere(norm_mask_H2[edge_index, :] == 1).squeeze(1)  # 找到第一个边的一阶邻边, 此处非全局索引

            # 迭代寻找新邻边，更新超团
            this_group_ac_amount = 1  # 此子团新增的数量
            while this_group_ac_amount > 0:  # 若新发现的邻边数量不再增长，则说明一个超团的闭集已找到。
                new_group, found_new_nei_indices = iter_find_nei(group, nei_edge_indices, norm_mask_H2)
                group = new_group
                nei_edge_indices = found_new_nei_indices
                this_group_ac_amount = found_new_nei_indices.shape[0]
            # 选当下故障类当下子团中在本类训练数据中一阶邻居最多的节点作为关键节点。
            this_subgroup_key = global_edge_indices[
                new_group[np.argsort(np.sum(norm_H2[new_group, :], 1).astype(int))[int(-K):]]]
            # this_subgroup_key = global_edge_indices[new_group[np.argmax(np.sum(norm_mask_H2[new_group, :], 1))]]
            this_subgroup_keys.insert(Group_amount, this_subgroup_key.tolist())
            Groups.insert(Group_amount, global_edge_indices[new_group].tolist())  # 改用全局索引并存入总Groups
            Group_amount += 1
            edge_indices = np.setdiff1d(edge_indices, new_group)  # 更新未处理的当下故障训练数据集
        else:
            break
    return Groups, this_subgroup_keys


def iter_find_nei(group, nei_edge_indices, norm_mask_H2):
    second_nei_indices = np.empty((1, 0)).astype(int)  # 初始化二阶邻居
    new_group = np.unique(np.append(group, nei_edge_indices))  # 先将发现的一阶邻居存入子团
    for nei_edge_index in nei_edge_indices:  # 遍历一阶邻边，寻找二阶邻边
        temp = np.argwhere(norm_mask_H2[int(nei_edge_index), :] == 1).squeeze()
        second_nei_indices = np.unique(np.append(second_nei_indices, temp))
    # new_group = np.unique(np.append(group, second_nei_indices))
    found_new_nei_indices = np.setdiff1d(second_nei_indices, new_group)  # 拓展找到的新的邻居, 即二阶邻居与一阶邻居的差集
    return new_group, found_new_nei_indices
