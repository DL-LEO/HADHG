from datasets import load_ft
from utils import hypergraph_utils_torch as hgut
import numpy as np


def load_feature_construct_H(data_dir, cfg, split_diff_scale=False):
    global dis_mat
    m_prob = cfg['m_prob']
    K_neigs = cfg['K_neigs']
    is_probH = cfg['is_probH']
    use_UAV_feature = cfg["use_UAV_feature"]
    use_UoC_feature = cfg["use_UoC_feature"]
    use_UAV_feature_for_structure = cfg["use_UAV_feature_for_structure"]
    use_UoC_feature_for_structure = cfg["use_UoC_feature_for_structure"]
    train_data_percent = cfg["train_data_percent"]
    use_eps_construct_H = cfg["use_eps_construct_H"]
    use_KNN_construct_H = cfg["use_KNN_construct_H"]
    eps = cfg["eps"]

    # init feature
    if use_UoC_feature or use_UoC_feature_for_structure:
        feature_name = 'UoC'
    elif use_UAV_feature or use_UAV_feature_for_structure:
        feature_name = 'UAV'
    else:
        raise Exception("Please choose feature name correctly!")

    fts, lbls, idx_train, idx_test, idx_unknown = load_ft(data_dir, train_data_percent, feature_name=feature_name)

    if 'use_UAV_feature' not in dir() and 'use_gvcnn_feature' not in dir() and 'use_mvcnn_feature' not in dir():
        raise Exception('None feature initialized')

    # construct hypergraph incidence matrix
    print('Constructing hypergraph incidence matrix! \n(It may take several minutes! Please wait patiently!)')
    if use_UAV_feature_for_structure or use_UoC_feature_for_structure:
        pass
    else:
        raise Exception(f"None feature used to construct structure!")
    if use_KNN_construct_H:
        if use_UAV_feature and K_neigs[0] == 10 and \
                is_probH == False and data_dir == './datasets\\rwUAVdata_5_10mm_8C.mat':
            H = np.load("./datasets/rwUAV_tmp_full.npy")
            dis_mat = np.load("./datasets/rwUAV_dismat_full.npy")
        elif use_UoC_feature and K_neigs[0] == 10 and is_probH == False and data_dir == './datasets\\UoC_9full.mat':
            H = np.load("./datasets/UoC_tmp_full.npy")
            dis_mat = np.load("./datasets/UoC_dis_mat_full.npy")
        else:
            H, dis_mat = hgut.construct_H_with_KNN(fts, K_neigs=K_neigs,
                                                     split_diff_scale=split_diff_scale,
                                                     is_probH=is_probH, m_prob=m_prob)
            # np.save("./datasets/rwUAV_tmp_full.npy", tmp)
    elif use_eps_construct_H:
        H = hgut.construct_H_with_eps(fts, eps=eps,
                                        is_probH=is_probH, m_prob=m_prob)
    else:
        raise Exception(F'Please specipy the way to construct H, with KNN or eps!')

    return fts, lbls, idx_train, idx_test, H, dis_mat