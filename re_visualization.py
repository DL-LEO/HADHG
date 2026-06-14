import numpy as np
from matplotlib import pyplot as plt
from utils.confusion import confusion
import networkx as nx

# Choose data and file name
from utils.tsne import plot_embedding

changing_data = "hypergraph_UAV_data_ft"  # change me, hypergraph_UAV_data_ft or hypergraph_UoC_data_ft !
changing_name = "TrainP_0.7-VarH_True-VarW_True-VisualPart_all---5th"  # change me !
loaded_model_data = np.load("./results/" + changing_data + "/" +changing_name + ".npy", allow_pickle=True).item()

# Revisualization confusion matrix
confusion_data = loaded_model_data.confusion_data_for_visual
confusion(confusion_matrix=confusion_data)

# Revisualization graph topology confusion matrix (G)
# confusion_data = loaded_model_data.best_var_topology[:5, :][:, :5]
# confusion(confusion_matrix=confusion_data)

# Revisualization hidden features
# change me! If false then plot all data with different colours,
# and true then plot training data with red and test data with gray using specific fault condition.
use_condition_plot = False
condition_num = 5   # Plot fault conditon, Only useful when use_condition_plot is true, 0 ~ 8
features_data = loaded_model_data.hidden_feature_for_visual
class_amount = loaded_model_data.class_amount
labels_all = loaded_model_data.labels_all
idx_train = loaded_model_data.idx_train
if use_condition_plot:
    all_condition_indices = np.argwhere(labels_all == condition_num)[:, 0]
    train_condition_indices = np.intersect1d(idx_train, all_condition_indices)
    for num in range(len(features_data)):
        result = features_data[num][0]
        use_label = features_data[num][1]
        fig = plot_embedding(result, use_label, class_amount, "use_condition_plot",
                             all_condition_indices=all_condition_indices,
                             train_condition_indices=train_condition_indices)
else:
    for num in range(len(features_data)):
        result = features_data[num][0]
        use_label = features_data[num][1]
        fig = plot_embedding(result, use_label, class_amount, "None")

# Plot training ACC and training Loss in each iteration
train_acc = loaded_model_data.train_acc
train_loss = loaded_model_data.train_loss
fig = plt.figure(figsize=(5, 4))
label = ["Train ACC", "Train Loss"]
plt.plot(train_acc)
plt.plot(train_loss)
plt.legend(label, loc=0, ncol=1)
plt.ylabel('ACC\Loss', fontsize=13)
plt.xlabel('Epoch', fontsize=13)

# Plot testing ACC and testing Loss in each iteration
test_acc = loaded_model_data.test_acc
test_loss = loaded_model_data.test_loss
fig = plt.figure(figsize=(5, 4))
label = ["Test ACC", "Test Loss"]
plt.plot(test_acc)
plt.plot(test_loss)
plt.legend(label, loc=0, ncol=1)
plt.ylabel('ACC\Loss', fontsize=13)
plt.xlabel('Epoch', fontsize=13)

# Print test results
test_accuracy = loaded_model_data.best_acc
macro_precision_value = loaded_model_data.best_macro_precision
micro_precision_value = loaded_model_data.best_micro_precision
macro_recall_value = loaded_model_data.best_macro_recall
micro_recall_value = loaded_model_data.best_micro_recall
macro_F1 = loaded_model_data.best_macro_F1
print(f' test Acc: {test_accuracy:.6f}')
print(f' macro_precision: {macro_precision_value:.6f}')
# print(f' micro_precision: {micro_precision_value:.6f}')
print(f' macro_recall: {macro_recall_value:.6f}')
# print(f' micro_recall: {micro_recall_value:.6f}')
print(f' macro_F1: {macro_F1:.6f}')


def network_plot(loaded_model_data, sita):
    if loaded_model_data.config["on_dataset"] == "UoC_data_ft":    # UAV_data_ft  or UoC_data_ft
        chosen_condition = [1, 5, 6]
        target_condition = 6
        labels_all = loaded_model_data.labels_all
        idx_train = loaded_model_data.idx_train
        all_condition_indices = np.argwhere(labels_all == any(chosen_condition))[:, 0]
        train_condition_indices = np.intersect1d(idx_train, all_condition_indices)
        target_all_condition_indices = np.argwhere(labels_all == chosen_condition)[:, 0]
        target_train_condition_indices = np.intersect1d(idx_train, target_all_condition_indices)
        r""" Python 保存为mat文件
        import scipy.io as sio
        sio.savemat("a.mat", {"x":x, "y", y})     
        """
        used_all_data = loaded_model_data.hidden_feature_for_visual[3][0]

    elif loaded_model_data.config["on_dataset"] == "UAV_data_ft":
        pass
    else:
        raise Exception("Please choose on_dataset correctly!")
    G = nx.MultiDiGraph()
    nodes = list(range(loaded_model_data.labels_all.size))
    coordinates = loaded_model_data.hidden_feature_for_visual[3][0]
    pos = dict(zip(nodes, coordinates))
    nx.draw(G, pos, with_labels=True)
    # A = np.where(loaded_model_data.best_var_topology > sita, 1, 0)  # sita can be changed
    # A = loaded_model_data.best_var_topology


if __name__ == '__main__':
    # sita = 0.05
    # network_plot(loaded_model_data, sita)
    plt.show()