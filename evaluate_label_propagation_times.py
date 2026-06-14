import utils.hypergraph_utils_torch as hgut
from scipy.sparse import csr_matrix
from sklearn import preprocessing
from datasets import load_ft
import pandas as pd
import torch
import time
import os



def prepare_lp_data(use_data, K_neigs):
    if use_data == "UAV_data_ft":
        data_dir = "datasets/rwUAVdata_zc_10_20mm_9C_7200.mat"
        feature_name = 'UAV'
    elif use_data == "UoC_data_ft":
        data_dir = "datasets/UoC_pca_9full.mat"
        feature_name = 'UoC'
    else:
        raise Exception("Please choose dataset correctly!")

    fts, lbls, idx_train, idx_test, idx_unknown = load_ft(data_dir, 3, feature_name=feature_name)
    H, _ = hgut.construct_H_with_KNN(fts, K_neigs=K_neigs,
                                     split_diff_scale=False,
                                     is_probH=False, m_prob=1.0)
    DV2_H, W, invDE_HT_DV2 = hgut.generate_G_from_H_my(H)
    G_static = torch.sparse.mm(DV2_H, invDE_HT_DV2).to_dense().to("cpu")
    if type(G_static) == torch.Tensor:
        G_static = G_static.numpy()

    # 直接转换为稀疏矩阵
    G_static = csr_matrix(G_static)
    return G_static, lbls, idx_test, idx_train


def label_propagation(G_static, lbls, idx_test, idx_train, lp_iter):
    assert lp_iter >= 1, "Please input a positive integer for lp_iter!"

    start_time = time.time()

    # OneHot编码优化
    one_hot = preprocessing.OneHotEncoder(sparse_output=False)
    onehot_matrix = one_hot.fit_transform(lbls.reshape(-1, 1))

    # 设置测试集标签为0
    onehot_matrix[idx_test, :] = 0

    # 保存训练集的初始标签用于每次迭代的重置
    train_labels = onehot_matrix[idx_train, :].copy()

    # 标签传播迭代
    for iter in range(lp_iter):
        # 使用稀疏矩阵乘法
        propagated_lbls = G_static.dot(onehot_matrix)

        # 重置训练数据标签
        propagated_lbls[idx_train, :] = train_labels  # 训练数据标签初始化

        # 更新onehot_matrix用于下一次迭代
        if iter == lp_iter - 1:
            break
        onehot_matrix = propagated_lbls

    end_time = time.time()
    elapsed_time = end_time - start_time
    return elapsed_time


if __name__ == '__main__':
    data_list = ["UoC_data_ft", "UAV_data_ft"]
    K_list = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
    lp_iter_list = [1, 2, 3, 4, 5, 6, 7]

    # 运行5次实验
    for run in range(9, 10):
        print(f"开始第 {run} 次运行...")

        # 用于存储结果的列表
        results = []

        for used_data in data_list:
            for K_neigs in K_list:
                G_static, lbls, idx_test, idx_train = prepare_lp_data(used_data, K_neigs)
                for lp_iter in lp_iter_list:
                    elapsed_time = label_propagation(G_static, lbls, idx_test, idx_train, lp_iter)
                    # 将结果添加到列表中
                    results.append({
                        'dataset': used_data,
                        'K_neigs': K_neigs,
                        'lp_iter': lp_iter,
                        'elapsed_time': elapsed_time
                    })
                    print(f"used_data:{used_data}, K_neigs:{K_neigs}, lp_iter:{lp_iter}, elapsed_time:{elapsed_time}")

        # 创建DataFrame并保存为CSV文件，文件名包含运行次数
        df = pd.DataFrame(results)
        filename = f'label_propagation_times_{run}th.csv'
        df.to_csv(filename, index=False)
        print(f"第 {run} 次运行结果已保存到 '{filename}' 文件中")

    # os.system("shutdown -s -t 10")
