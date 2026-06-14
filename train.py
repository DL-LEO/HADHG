import copy
import os
import time
import torch
from torchmetrics.classification import Accuracy, Precision, Recall
import numpy as np
import torch.optim as optim
from matplotlib import pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix

from utils.confusion import confusion
from utils.tsne import plot_embedding
# choose utils.hypergraph_utils_np or utils.hypergraph_utils_torch, last use pytorch
import utils.hypergraph_utils_torch as hgut
from config import get_config
from datasets import load_feature_construct_H
from models import HADHG

# ===============================================  Train & Test ===================================================== #
def train_model(train_use_data):
    global best_macro_precision, best_micro_precision, best_macro_recall, best_micro_recall, best_macro_F1, best_micro_F1
    model, criterion, optimizer, scheduler, num_epochs, print_freq, lbls, idx_train, idx_test, fts, \
        = train_use_data["model"], train_use_data["criterion"], train_use_data["optimizer"], train_use_data["schedular"],\
                      train_use_data["num_epochs"], train_use_data["print_freq"], train_use_data["lbls"], \
                      train_use_data["idx_train"], train_use_data["idx_test"], train_use_data["fts"], \

    DV2_H, invDE_HT_DV2, n_class, save_item, K_neig = train_use_data["DV2_H"], train_use_data["invDE_HT_DV2"],\
                      train_use_data["n_class"], train_use_data["save_item"], train_use_data["K_neig"]
    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc, train_loss, train_acc, test_loss, test_acc, lamda, train_lbls = 0.0, [], [], [], [], 0.5, lbls[idx_train]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    for epoch in range(num_epochs):
        if epoch % print_freq == 0:
            print(f'Epoch {epoch + 1}/{num_epochs}')
        # Each epoch has a training and validation phase
        for phase in ['train', 'val']:
            if phase == 'train':
                scheduler.step()
                model.train()  # Set model to training mode
            else:
                model.eval()  # Set model to evaluate mode
            idx = idx_train if phase == 'train' else idx_test
            optimizer.zero_grad()
            with torch.set_grad_enabled(phase == 'train'):
                outputs, var_W, var_H = model(fts, DV2_H, invDE_HT_DV2)  # 卷积后的特征分布
                # if cfg["use_self_attention_varW"] and cfg["use_self_attention_varH"]:
                #     loss1 = criterion(outputs[idx], lbls[idx])
                #     # loss2 = torch.mean(torch.diag(var_topology) / ((torch.sum(var_topology, dim=0) - torch.diag(var_topology)) / (cfg["K_neigs"][0] - 1)))
                #     # loss2 = (torch.sum(var_topology[idx_train, :][:, idx_train])
                #     #          / torch.sum(var_topology[idx_train, :][:, idx_test])) * (
                #     #                 idx_test.size(0) / idx_train.size(0))
                #     train_condition_sum = 0
                #     for condition, this_train_lbl in enumerate(train_lbls_set):  # 遍历工况/故障类别
                #         this_condition_train_indices = idx_train[train_lbls == this_train_lbl]  # 当下类别训练数据全局索引
                #         train_condition_sum = train_condition_sum\
                #                               + torch.linalg.matrix_norm(var_topology[this_condition_train_indices, :]
                #                                                          [:, this_condition_train_indices]) \
                #                               / this_condition_train_indices.size(0)
                #     # loss2 = (torch.linalg.matrix_norm(var_topology[idx_train, :][:, idx_test])
                #     #                    + torch.linalg.matrix_norm(var_topology[idx_test, :][:, idx_train])) / 2
                #     #
                #     loss2 = train_condition_sum / train_lbls_set.size(0)
                #     loss = lamda * loss1 + (1 - lamda) * loss2
                # else:
                loss = criterion(outputs[idx], lbls[idx])  # 分类损失

                if phase == 'train':  # backward + optimize only if in training phase
                    # loss.backward(retain_graph=True)
                    loss.backward()
                    optimizer.step()
                _, preds = torch.max(outputs, 1)
            epoch_loss = loss.item()
            # ---------------------------------------------- Evaluation ---------------------------------------------- #
            accuracy = Accuracy(task="multiclass", num_classes=n_class).to(device)
            ACC = accuracy(preds[idx], lbls.data[idx])
            # Precision
            macro_precision = Precision(task="multiclass", average="macro", num_classes=n_class).to(device)
            macro_precision_value = macro_precision(preds[idx], lbls.data[idx])
            micro_precision = Precision(task="multiclass", average="micro", num_classes=n_class).to(device)
            micro_precision_value = micro_precision(preds[idx], lbls.data[idx])
            # Recall
            macro_recall = Recall(task="multiclass", average="macro", num_classes=n_class).to(device)
            macro_recall_value = macro_recall(preds[idx], lbls.data[idx])
            micro_recall = Recall(task="multiclass", average="micro", num_classes=n_class).to(device)
            micro_recall_value = micro_recall(preds[idx], lbls.data[idx])
            # F1
            macro_F1 = 2 * macro_precision_value * macro_recall_value / (macro_precision_value + macro_recall_value)
            micro_F1 = 2 * micro_precision_value * micro_recall_value / (micro_precision_value + micro_recall_value)
            # ------------------------------------------------------------------------------------------------------- #
            if phase == 'train':
                train_loss.append(epoch_loss)
                train_acc.append(ACC.cpu().numpy().item())
            else:
                test_loss.append(epoch_loss)
                test_acc.append(ACC.cpu().numpy().item())

            # print epoch_loss & epoch_acc
            if epoch % print_freq == 0:
                print(f'{phase}  Loss: {epoch_loss:.6f}')
                print(f'{phase}  ACC: {ACC:.6f}')
                print(
                    f'{phase}  macro_precision: {macro_precision_value:.4f}, micro_precision: {micro_precision_value:.4f}')
                print(f'{phase}  macro_recall: {macro_recall_value:.4f}, micro_recall: {micro_recall_value:.4f}')
                print(f'{phase}  macro_F1: {macro_F1:.4f}, micro_F1: {micro_F1:.4f}')
                if phase == "train":
                    print('-' * 10)

            # update the test_acc and model parameters if in the val phase
            if phase == 'val' and ACC > best_acc:
                best_acc = ACC
                best_macro_precision = macro_precision_value
                best_micro_precision = micro_precision_value
                best_macro_recall = macro_recall_value
                best_micro_recall = micro_recall_value
                best_macro_F1 = macro_F1
                best_micro_F1 = micro_F1
                best_var_W = var_W
                best_var_H = var_H

                # best_model_all = copy.deepcopy(model)
                best_model_wts = copy.deepcopy(model.state_dict())
                best_model_fea = copy.deepcopy(model.get_fea())
                best_preds = preds

        if epoch % print_freq == 0:
            print('-' * 10)
            print(f'Best val Acc: {best_acc:6f} ')
            print(f'Best macro_precision: {best_macro_precision:6f} ')
            print(f'Best micro_precision: {best_micro_precision:6f} ')
            print(f'Best macro_recall: {best_macro_recall:6f} ')
            print(f'Best micro_recall: {best_micro_recall:6f} ')
            print(f'Best macro_F1: {best_macro_F1:6f} ')
            print(f'Best micro_F1: {best_micro_F1:6f} ')
            print('-' * 40)
    # ------------------------------------------- Save results ------------------------------------------------------- #
    save_item.train_loss = train_loss
    save_item.train_acc = train_acc
    save_item.test_loss = test_loss
    save_item.test_acc = test_acc
    save_item.best_acc = best_acc.cpu().numpy().item()
    save_item.best_macro_precision = best_macro_precision.cpu().numpy()
    save_item.best_micro_precision = best_micro_precision.cpu().numpy()
    save_item.best_macro_recall = best_macro_recall.cpu().numpy()
    save_item.best_micro_recall = best_micro_recall.cpu().numpy()
    save_item.best_macro_F1 = best_macro_F1.cpu().numpy()
    save_item.best_micro_F1 = best_micro_F1.cpu().numpy()
    # save_item.best_model_wts = best_model_wts
    # save_item.best_preds = best_preds
    # load best model weights
    # model.load_state_dict(best_model_wts)
    # save_item.best_model_hiddenlayer_fea = best_model_fea
    # save_item.best_model_all = best_model_all
    if best_var_W is not None and K_neig == 10:
        save_item.best_var_W = best_var_W.detach().to_dense().cpu().numpy()
    if best_var_H is not None and K_neig == 10:
        save_item.best_var_H = best_var_H.detach().cpu().numpy()
    # ------------------------------------------------------------------------------------------------------- #
    time_elapsed = time.time() - since
    print(f'\nTraining complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc------>   {best_acc:6f} !')
    print(f'Best val macro_precision------>  {best_macro_precision:6f} !')
    # print(f'Best val micro_precision--------->  {best_micro_precision:6f} !')
    print(f'Best val macro_recall--------->  {best_macro_recall:6f} !')
    # print(f'Best val micro_recall------->   {best_micro_recall:6f} !')
    print(f'Best val macro_F1-------->  {best_macro_F1:6f} !')
    # print(f'Best val micro_F1------>  {best_micro_F1:6f} !')

    return best_model_fea, best_model_wts, best_preds, save_item

# ================================================== Main ============================================================ #
def process(cfg, th, save_item):
    # save configuration
    save_item.config = cfg
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # initialize data
    if cfg['on_dataset'] == "UAV_data_ft":
        data_dir = cfg['UAV_data_ft']
    elif cfg['on_dataset'] == "UoC_data_ft":
        data_dir = cfg['UoC_data_ft']
    else:
        raise Exception("Please choose dataset correctly!")

    # 抽取数据、总标签、训练与测试标签，构建邻接矩阵
    fts, lbls, idx_train, idx_test, H, dis_mat = \
        load_feature_construct_H(data_dir, cfg, split_diff_scale=False)

    # Generate static G  #
    DV2_H, W, invDE_HT_DV2 = hgut.generate_G_from_H_my(H)  # G = DV2 * H * W * invDE * HT * DV2

    # Construct hypertensor, prepare for varW and varH
    if cfg['use_self_attention_varW'] or cfg["use_self_attention_varH"]:
        HyperEdge_tensor = hgut.construct_HyperEdge_tensor(H, lbls, idx_test, idx_train, dis_mat, DV2_H, invDE_HT_DV2,
                                                           cfg)
        Groups = []
    else:
        HyperEdge_tensor = []
        Groups = []

    # save_item.fts = fts, save_item.H = H
    n_class = int(lbls.max()) + 1
    save_item.labels_all, save_item.idx_train, save_item.idx_test, save_item.class_amount \
        = lbls, idx_train, idx_test, n_class

    # transform data to device
    fts, lbls = torch.Tensor(fts).to(device), torch.Tensor(lbls).squeeze().long().to(device)
    idx_train, idx_test = torch.Tensor(idx_train).long().to(device), torch.Tensor(idx_test).long().to(device)

    #  ===================================  Define model structure  =========================================  #
    # train_lbls_size = np.unique(lbls.cpu()[idx_train]).shape[0]
    model_ft = HADHG(in_ch=fts.shape[1], n_class=n_class, dis_mat=dis_mat, cfg=cfg, HyperEdge_tensor=HyperEdge_tensor,
                    H=H)
    model_ft = model_ft.to(device)

    # ===================================== Prepare to train model ===================================== #
    optimizer = optim.Adam(model_ft.parameters(), lr=cfg['lr'],
                           weight_decay=cfg['weight_decay'])
    # optimizer = optim.SGD(model_ft.parameters(), lr=0.01, weight_decay=cfg['weight_decay)
    schedular = optim.lr_scheduler.MultiStepLR(optimizer,
                                               milestones=cfg['milestones'],
                                               gamma=cfg['gamma'])
    criterion = torch.nn.CrossEntropyLoss()  # CrossEntropyLoss()=log_softmax() + torch.nn.NLLLoss()

    train_use_data = {"model": model_ft, "criterion": criterion, "optimizer": optimizer, "schedular": schedular,
                      "num_epochs": cfg['max_epoch'], "print_freq": cfg['print_freq'], "lbls": lbls,
                      "idx_train": idx_train, "idx_test": idx_test, "fts": fts, "DV2_H": DV2_H,
                      "invDE_HT_DV2": invDE_HT_DV2, "n_class": n_class, "save_item": save_item,
                      "K_neig": cfg["K_neigs"][0]}
    best_model_fea, best_model_wts, best_preds, save_item = train_model(train_use_data)

    # ================================================ visualization ================================================= #
    if cfg["K_neigs"][0] == 10:
        if cfg['save_visual_data'] or cfg["visualization"]:
            # ------------------------------- confusion matrix visualization ----------------------------------------------#
            test_index = idx_test.cpu().numpy()
            train_index = idx_train.cpu().numpy()
            prediction = best_preds.cpu().numpy()[test_index]
            test_label = lbls.cpu().numpy()[test_index]
            confusion_data = confusion_matrix(test_label, prediction)
            if cfg['save_visual_data']:
                save_item.confusion_data_for_visual = confusion_data
                print("confusion matrix data are saved.")
                if not cfg["visualization"]:
                    print("confusion matrix data are saved but not visualized.")
                print("=" * 60)
            if cfg["visualization"]:
                confusion(confusion_matrix=confusion_data)
                print("confusion matrix are visualizing...")
                if not cfg['save_visual_data']:
                    print("confusion matrix data are visualized, but not saved.")

            # ------------------------------------- features visualization ------------------------------------------------#
            if cfg['use_UAV_feature'] or cfg["use_UoC_feature"]:
                y_fea = best_model_fea
                saved_visual_data = [[i for i in np.zeros(2)] for j in range(len(y_fea))]
                for idx1, fea1 in enumerate(y_fea):
                    if cfg['parts'] == "all":
                        use_label = lbls.cpu().numpy()
                        use_fea = fea1.cpu().numpy()
                    elif cfg['parts'] == "only_test":
                        use_label = lbls.cpu().numpy()[test_index]
                        use_fea = fea1.cpu().numpy()[test_index]
                    elif cfg['parts'] == "only_train":
                        use_label = lbls.cpu().numpy()[train_index]
                        use_fea = fea1.cpu().numpy()[train_index]
                    else:
                        raise Exception("Please choose the part to visualize, only_test \ only_train \ all !")
                    if cfg["use_condition_plot"]:
                        use_label = lbls.cpu().numpy()
                        use_fea = fea1.cpu().numpy()
                        condition_num = cfg["condition_num"]
                        save_item.condition_num = condition_num
                        all_condition_indices = np.argwhere(use_label == condition_num).squeeze()
                        train_condition_indices = np.intersect1d(idx_train.cpu().numpy(), all_condition_indices)

                    tsne = TSNE(n_components=2, init='pca')
                    result = tsne.fit_transform(np.array(use_fea))  # 对特征进行降维
                    if cfg['save_visual_data']:
                        saved_visual_data[idx1][0] = result
                        saved_visual_data[idx1][1] = use_label
                        save_item.hidden_feature_for_visual = saved_visual_data
                        if cfg["use_condition_plot"]:
                            save_item.all_condition_indices = all_condition_indices
                            save_item.train_condition_indices = train_condition_indices
                            if cfg["plot_conditional_HyperGroup"] and cfg["use_HyperGroup"]:
                                save_item.this_condition_groups = Groups[condition_num]

                        print(f"{idx1 + 1}th hidden features are saved.")
                        if not cfg["visualization"]:
                            print(f"{idx1 + 1}th hidden features are saved, but not visualized.")

                    if cfg["visualization"]:
                        classes_num = n_class
                        if cfg["use_condition_plot"]:
                            if cfg["plot_conditional_HyperGroup"] and cfg["use_HyperGroup"]:
                                fig = plot_embedding(result, use_label, classes_num, "plot_conditional_HyperGroup",
                                                     all_condition_indices=all_condition_indices,
                                                     train_condition_indices=train_condition_indices,
                                                     this_condition_groups=Groups[condition_num])

                            else:
                                fig = plot_embedding(result, use_label, classes_num, "use_condition_plot",
                                                     all_condition_indices=all_condition_indices,
                                                     train_condition_indices=train_condition_indices)
                        else:
                            fig = plot_embedding(result, use_label, classes_num, "None")

                        print(f"{idx1 + 1}th hidden features are visualizing...")
                        if not cfg['save_visual_data']:
                            print(f"__{idx1 + 1}th hidden features are visualized, but not saved.")

                print("All hidden features are processed.")
            else:
                print("The latent features visualization procedure is not coded for this data, yet.")

            # if cfg["visualization"]:
            #     plt.show()
        else:
            print("=" * 80)
            print("Attention, confusion matrix data and hidden features are not saved or visualized!!! ")
    else:
        print("The loss, acc, precision, recall, f1 value are saved, but the features of confusion and tsne are not saved.")
    # =======================================  save_item in specific folder  =================================== #
    Percent_dict = {0: 1, 1: 0.9, 2: 0.8, 3: 0.7, 4: 0.6, 5: 0.5, 6: 0.4, 7: 0.3, 8: 0.2, 9: 0.1, 10: 0.09, 11: 0.08,
                    12: 0.07, 13: 0.06, 14: 0.05, 15: 0.04, 16: 0.03, 17: 0.02, 18: 0.01, 19: 0.009, 20: 0.008,
                    21: 0.007, 22: 0.006, 23: 0.005, 24: 0.004, 25: 0.003, 26: 0.002, 27: 0.001}
    TrainP = Percent_dict[cfg["train_data_percent"]]
    if cfg['save_visual_data']:
        VarH = cfg["use_self_attention_varH"]
        VarW = cfg["use_self_attention_varW"]
        # visualPart = cfg["parts"]
        center_att_hid =cfg["center_att_hid"]
        # conPlot = cfg["use_condition_plot"]
        # conNum = cfg["condition_num"]
        # ===================== Change me！ i_th saved data for the same configuration ========================= #
        # th = "---10th"
        changing_name = f"TrainP_{TrainP}-VarH_{VarH}-VarW_{VarW}-K_{cfg['K_neigs'][0]}-CenAttH_{center_att_hid}"
        if cfg["use_UAV_feature"]:
            folder_name = "results/hypergraph_UAV_data_ft/" + changing_name + th
        elif cfg["use_UoC_feature"]:
            folder_name = "results/hypergraph_UoC_data_ft/" + changing_name + th
        else:
            raise Exception("The visual data is only useful for UAV data or Uoc Data!")
        np.save(folder_name, save_item)
        # loaded_model_data = np.load(folder_name+".npy", allow_pickle=True).item()

    # ===========================================  Main configuration review  ======================================= #
    print("=" * 60)
    print(f"Main configuration review:")
    print(f"Classification on {cfg['on_dataset']} dataset, and class number: {n_class}")
    print(f"train_data_percent --->  {TrainP}")
    print(f"use_self_attention_varW --->  {cfg['use_self_attention_varW']}")
    print(f"use_self_attention_varH --->  {cfg['use_self_attention_varH']}")
    print(f"use_label_hypertensor --->  {cfg['use_label_hypertensor']}")
    print(f"use_nei_hypertensor --->  {cfg['use_nei_hypertensor']}")

    print('-' * 50)
    print(f"use_residual: {cfg['use_residual']}")
    print(f"K_neigs: {cfg['K_neigs']}")
    print(f"hidden layer dimension: {cfg['n_hid']}")
    print('-' * 50)
    print(f"visualization: {cfg['visualization']}")
    if cfg["visualization"]:
        print(f"visualization percent: {cfg['parts']}")
    print(f"save_visual_data: {cfg['save_visual_data']}")
    if cfg['save_visual_data']:
        print(f"i_th saved data for the same configuration: {th}")
    print(f"use_condition_plot: {cfg['use_condition_plot']}")
    if cfg["use_condition_plot"]:
        print(f"plot condition num: {cfg['condition_num']}")
        if cfg["use_HyperGroup"]:
            print(f"plot_conditional_HyperGroup: {cfg['plot_conditional_HyperGroup']}")
    print("=" * 60)


# ============================================= self_main  =========================================== #
if __name__ == '__main__':
    cfg = get_config('config/config.yaml')
    th = "---0th"
    from utils.save_item import save_item
    save_item = save_item()
    process(cfg, th, save_item)
    # plt.show()
