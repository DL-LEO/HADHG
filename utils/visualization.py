from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix
from utils.confusion import confusion
from sklearn.manifold import TSNE
import numpy as np
from utils.tsne import plot_embedding


def visualization_confusion(test_label, prediction):
    confusion_data = confusion_matrix(test_label, prediction)
    # 使用魔法函数，绘制混淆矩阵
    confusion(confusion_matrix=confusion_data)
    plt.show()


def visualization_layer_fea(layer_fea, all_label, test_index, output_dim=9, parts="only_test"):
    for num, fea in enumerate(layer_fea):
        if parts == "all":
            use_label = all_label
            use_fea = fea
        elif parts == "only_test":
            use_label = all_label[test_index]
            use_fea = np.array(fea)[test_index, :]
        else:
            print("Please choose the part to visualize, only_test or all!")
        if len(parts) != 0:
            tsne = TSNE(n_components=2, init='pca')
            result = tsne.fit_transform(np.array(use_fea))  # 对特征进行降维
            fig = plot_embedding(result, use_label, classes=output_dim)

    plt.show()
