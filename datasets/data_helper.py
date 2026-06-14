import scipy.io as scio
import numpy as np
from sklearn import preprocessing


def load_ft(data_dir, train_data_percent=3, feature_name='UAV'):
    data = scio.loadmat(data_dir)
    lbls = data['Y']  # .astype(np.long)  # labels of all data
    if lbls.min() == 1:  # labels begin with 0
        lbls = lbls - 1
    if feature_name == "UAV" or feature_name == "UoC":
        idx = data['indices'][train_data_percent][0]
    else:
        idx = data['indices'].item()  # train and test data index

    if feature_name == 'MVCNN':
        fts = data['X'][0].item().astype(np.float32)
    elif feature_name == 'GVCNN':  # extract features of data
        fts = data['X'][1].item().astype(np.float32)
    elif feature_name == 'UAV' or feature_name == "UoC":  # extract features of data
        fts = data['X'][0].item().astype(np.float32)
    else:
        raise Exception(f'wrong feature name{feature_name}!')
    # segment data index with idx to construct train index and test index
    idx_train = np.where(idx == 1)[0]
    idx_test = np.where(idx == 0)[0]
    if feature_name == 'UAV' or feature_name == "UoC":
        idx_unknown = np.where(idx == -1)[0]  # data with unknown labels
        return fts, lbls, idx_train, idx_test, idx_unknown
    else:
        return fts, lbls, idx_train, idx_test


