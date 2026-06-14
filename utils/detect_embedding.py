import torch
from sklearn.manifold import TSNE
import numpy as np
from matplotlib import pyplot as plt, font_manager
from torch import Tensor


def between_class_detect(G, train_label, percent=0.01, plot_between_class_embedding=False, *, raw_data):
    # raw data dimension reduction using TSNE incorporated with PCA
    global max_label_final, min_label_final, propagated_label_final
    if plot_between_class_embedding:
        tsne = TSNE(n_components=2, init='pca')
        dimension_reductioned_data = tsne.fit_transform(np.array(raw_data))
    else:
        dimension_reductioned_data = None
    # transfer data to cuda
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if type(G) != torch.Tensor:
        G = torch.Tensor(G).to(device)
    train_label = torch.Tensor(train_label).to(device)

# =================================================================================================================== #
    # Method 1: Auto Label propagation
    # ========= 此处注意，如果训练数据过少，传播不充分则会导致标签为0，以至于min_label=max_label=0,exp_sorted_result=nan ======= #
    # ======================= 由于训练数据量未知，所以需要迭代进行标签传播，直到未被传播标签数不再改变或为0。====================== #
    LP_times = 0
    not_propagated_vertices_last = G.size(0)
    while True:
        propagated_label = G.matmul(train_label)
        # propagated_label = G.matmul(train_label)
        # propagated labels 0-1 normalization
        min_label, _ = torch.min(propagated_label, dim=1, keepdim=True)
        max_label, _ = torch.max(propagated_label, dim=1, keepdim=True)
        not_propagated_vertices_this: Tensor = torch.sum((min_label + max_label) == 0)
        # 设置能够容忍的未传播标签的数据的量
        tolerance_num = G.size(0) * 0.005  # G.size(0)*0.005
        if not_propagated_vertices_last - not_propagated_vertices_this > tolerance_num:  # 只取>0 或=0, 不会取<0
            # >0 说明本次标签传播到更多的节点
            train_label = propagated_label
            not_propagated_vertices_last = not_propagated_vertices_this
            propagated_label_final = propagated_label
            min_label_final = min_label
            max_label_final = max_label
            LP_times += 1
        else:  # =0 说明标签已经无法传播到更多的节点，即节点存在独立簇，或者未传播标签数小于tolerance num，可以退出。

            # 用于 select between class vertices method 1 ~ method 4
            if not_propagated_vertices_last > 0:  # 节点存在独立簇,训练数据类标永远无法传播到, 或不值得再传播一次
                #  防止未被传播到的独立簇被选中为类间节点
                max_label_final[max_label_final == 0] = torch.exp(torch.from_numpy(np.array(3)))
            scaled_label = (propagated_label_final - min_label_final) / (max_label_final - min_label_final)

            # 用于 select between class vertices method 5
            # scaled_label = torch.where(propagated_label_final == 0, torch.inf, propagated_label_final)
            print("-" * 60)
            print(f"The number of times the label propagated is {int(LP_times)} !")

            break

    #  Method 2: Fixed Label propagation
    # propagated_label = G.matmul(train_label) + train_label
    # propagated_label = G.matmul(propagated_label) + propagated_label
    # min_label, _ = torch.min(propagated_label, dim=1, keepdim=True)
    # max_label, _ = torch.max(propagated_label, dim=1, keepdim=True)
    # scaled_label = (propagated_label - min_label) / (max_label - min_label)
# ================================================================================================================== #

    # Select between class vertices
    # method 1
    sumed_coff = torch.sum(scaled_label, dim=1)

    # same_class_indices = torch.argwhere(torch.sum(torch.sign(propagated_label_final), dim=1) == 1)
    # sumed_coff[same_class_indices] = 0
    # 上两行与下一行效果一样
    # method 1.1： 类标为单类的数据完全置零
    sumed_coff = torch.sign(torch.sum(torch.sign(propagated_label_final), dim=1) - 1) * sumed_coff
    sum_sorted_result, indices = torch.sort(sumed_coff, descending=True)
    # method 1.2： 类标按照类标数量取倒数，descending=True 时筛选距离同类近且类标又纯的数据，=False时筛选边缘的类间数据。
    # sumed_coff = torch.exp(- torch.sum(torch.sign(propagated_label_final), dim=1)) * sumed_coff
    # sum_sorted_result, indices = torch.sort(sumed_coff, descending=True)

    # method 2
    # std_coff = torch.std(scaled_label, dim=1)
    # std_sorted_result, indices = torch.sort(std_coff, descending=True)

    # method 3
    # target_vec = torch.tensor([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=torch.float).to(device)
    # target = target_vec.repeat(scaled_label.shape[0], 1)
    # cross_entropy = torch.nn.CrossEntropyLoss(reduction="none")
    # CE_coff = cross_entropy(scaled_label, target)
    # sorted_result, indices = torch.sort(CE_coff, descending=False)

    # method 4
    # exp_coff = torch.sum(torch.exp(scaled_label), dim=1)
    # exp_sorted_result, indices = torch.sort(exp_coff, descending=True)

    # method 5
    # exp_coff = torch.sum(torch.exp(-scaled_label), dim=1)
    # 去除单类数据方式1，肯定不是边界点
    # same_class_indices = torch.argwhere(torch.sum(torch.sign(propagated_label_final), dim=1) == 1)
    # exp_coff[same_class_indices] = 0
    # 去除单类数据方式2，肯定不是边界点
    # exp_coff = (torch.sum(torch.sign(propagated_label_final), dim=1) - 1) * exp_coff
    # std_sorted_result, indices = torch.sort(exp_coff, descending=True)
    # =============================================================================================================== #

    # Select between class indices
    choosen_percent = percent
    slice_end = np.floor(indices.cpu().numpy().shape[0] * choosen_percent)
    selected_indices = indices.cpu().numpy()[:int(slice_end)]
    # sumed_label.cpu().numpy()
    # label_var = torch.var(propagated_label_2, dim=1, unbiased=False)
    print(f"The detected amount of between-class-indices is {int(slice_end)}!")
    return dimension_reductioned_data, selected_indices, propagated_label

# =================================================================================================================== #

def plot_between_class_embedding(data, selected_indices, label, classes_amount):
    x_min, x_max = np.min(data, 0), np.max(data, 0)
    data = (data - x_min) / (x_max - x_min)

    fig = plt.figure(figsize=(5, 4))
    # fig = plt.figure()

    plt.rcParams['xtick.direction'] = 'in'  # 将x周的刻度线方向设置向内
    plt.rcParams['ytick.direction'] = 'in'  # 将y轴的刻度方向设置向内`

    ax = plt.subplot(111)
    # 创建局部变量存放Plot以绘制相应的legend
    fig_leg = []
    list(map(lambda x: fig_leg.append(x), range(classes_amount)))
    marker = ['o', '^', 'p', 'P', '*', 's', 'x', 'X', '+', 'd', 'D', '>', 'H', 'h', '<', '1', '2']
    if type(label) == torch.Tensor:
        if label.device.type == "cuda":  # label.is_cuda == True
            label = label.to("cpu")
        if label.ndim == 1:
            label = label.unsqueeze(1)
        label = np.array(label)

    for i in range(data.shape[0]):
        if i in selected_indices:
            fig_leg[int(label[i])] = plt.plot(data[i, 0], data[i, 1], linestyle='', marker=marker[int(label[i])],
                                              markersize=4, color="k")
        else:
            fig_leg[int(label[i])] = plt.plot(data[i, 0], data[i, 1], linestyle='', marker=marker[int(label[i])],
                                              markersize=3, color=plt.cm.tab20(label[i] / 20.))
    my_font = font_manager.FontProperties(family='Times New Roman', size=8)

    hand = list(map(lambda x: x[0], fig_leg))
    plt.legend(loc='right', ncol=1, frameon=True, labelspacing=0.8, columnspacing=0.4, handletextpad=0.4,
               prop=my_font, handlelength=1, bbox_to_anchor=(1.12, 0.5),
               handles=hand, labels=list(range(classes_amount)))

    # plt.xticks(fontproperties=font_manager.FontProperties(family='Times New Roman',size=8))
    # plt.yticks(fontproperties=font_manager.FontProperties(family='Times New Roman',size=8))
    plt.xticks([])
    plt.yticks([])
    plt.xlim([data[:, 0].min() - 0.05, data[:, 0].max() + 0.05])
    plt.ylim([data[:, 1].min() - 0.05, data[:, 1].max() + 0.05])

    return fig

# =================================================================================================================== #

def between_class_edge_detect(onehot_fts_train, percent, G_static, plot_between_class_embedding, raw_data, H):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dim_r_data, selected_indices, propagated_label \
        = between_class_detect(G_static.to(device), onehot_fts_train.to(device), percent,
                               plot_between_class_embedding=plot_between_class_embedding, raw_data=raw_data)
    edge_indices = []
    for temp_index, temp_data in enumerate(selected_indices):
        selected_vertex = H[temp_data, :]  # 选中的目标边界点,取出其所在的H矩阵行向量
        temp_results = np.argwhere(selected_vertex != 0).squeeze(1)  # 挑出目标边界点所在的边索引
        results_index = list(np.arange(temp_results.size))
        for x in results_index:
            edge_indices.append(list(temp_results)[x].tolist())
    final_edge_indices = np.unique(edge_indices)

    print(f"The detected final hyper edges amount of between-class-indices is {final_edge_indices.size}!")
    print("-" * 60)
    return final_edge_indices, dim_r_data, selected_indices

# =================================================================================================================== #

def reconstruct_H(onehot_fts_train, percent, G_static, plot_between_class_embedding, raw_data, H):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    dim_r_data, selected_indices, propagated_label \
        = between_class_detect(G_static.to(device), onehot_fts_train.to(device), percent,
                               plot_between_class_embedding=plot_between_class_embedding, raw_data=raw_data)

    for temp_index, temp_data in enumerate(selected_indices):
        selected_vertex = H.to_dense()[temp_data, :].to(device)  # 选中的目标边界点,取出其所在的H矩阵行向量
        edge_simi_vec = torch.empty((0,), device=device)  # 存储选中的目标边界点传播后标签与其所在的各个边上节点传播后标签的总相似度，1*n向量，n为目标边界点连接的超边数量。
        # selected_edge_index = []  # 存储目标边界点所在的各个超边的索引，等于temp_results
        temp_results = torch.argwhere(torch.tensor(selected_vertex) != 0).squeeze(1).to(device)  # 挑出目标边界点所在的边索引
        # for _, temp_edge_index in enumerate(temp_results):
        for temp_edge_index in temp_results:  # 遍历此边索引，逐次取出目标边界点所在的各个边索引
            bool_index = (H.to_dense()[:, temp_edge_index] != 0).to(device)
            # bool_index = (H.to_dense()[:, temp_edge_index].long() == 1).to(device)  # 此边连接的节点的索引
            sub_edge_vertex_labels = propagated_label[bool_index, :]  # 取出此边所连接节点传播后的标签
            target_vertex_label = propagated_label[temp_data, :]  # 目标边界点传播后的标签
            simi_vec = torch.empty((0,), device=device)  # 准备存储目标边界点与选出的同一条边上所有节点的余弦相似性
            for i in range(sub_edge_vertex_labels.size(0)):  # 遍历选出的边上的每一个节点标签，并与目标边界点的标签计算相似度
                simi_score = torch.cosine_similarity(sub_edge_vertex_labels[i, :].view(1, -1),
                                                     target_vertex_label.view(1, -1))
                simi_vec = torch.cat((simi_vec, simi_score.unsqueeze(0)), 1)
            edge_simi_score = torch.sum(simi_vec, dim=1, keepdim=True) - 1  # 该条选出的边上与目标边界点总的相似度，若减去1，则不考虑目标点在当前边上的自相似性
            edge_simi_vec = torch.cat((edge_simi_vec, edge_simi_score), 1)  # 存储选出的边上节点与目标边界点的总相似度
            # selected_edge_index.append(temp_edge_index)  # 存储当前遍历的目标边界点所在的超边的索引
        edge_simi_weight = torch.Tensor(edge_simi_vec) / torch.sum(torch.Tensor(edge_simi_vec))  # 各个边总相似性归一化

        #  赋值方式1，用torch.index_put
        # part_index = torch.LongTensor(np.repeat(np.array(temp_data), temp_results.shape[0])).to(device)
        # full_index = (part_index, temp_results)
        # temp_value = (edge_simi_weight * edge_simi_weight.size(1)).squeeze()
        # H.to(device).to_dense().index_put(full_index, temp_value)

        # 赋值方式2，用tensor 广播,考虑到了多个边缘点在一个超边上，使用了乘法。
        H = H.to(device).to_dense()
        H[temp_data, temp_results] *= (edge_simi_weight * edge_simi_weight.size(1)).squeeze()  # 重构H中与选中边界点向量的边的值

    return H, dim_r_data, selected_indices


if __name__ == '__main__':
    # use this in test folder
    G = np.load("../test/G.npy", allow_pickle=True)
    raw_data = np.load("../test/x.npy", allow_pickle=True)
    labels = np.load("../test/labels.npy", allow_pickle=True)
    train_label = np.load("../test/one_hot_train_label.npy", allow_pickle=True)
    PE = False  # PE = cfg["plot_between_class_embedding"]
    dimension_reductioned_data, selected_indices, propagated_label_2 \
        = between_class_detect(G, train_label, percent=0.1, plot_between_class_embedding=PE, raw_data=raw_data)
    if PE:
        fig = plot_between_class_embedding(dimension_reductioned_data, selected_indices, labels, classes_amount=10)
        plt.show()
