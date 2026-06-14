from config import get_config
import train as train

import os
def reset_config(data, K, center_att_hid):
    cfg = get_config('config/config.yaml')
    cfg["use_self_attention_varW"] = True
    cfg["use_self_attention_varH"] = True
    cfg["save_visual_data"] = False

    cfg["K_neigs"] = K
    cfg["center_att_hid"] = center_att_hid

    if data == "UAV_data_ft":
        cfg["on_dataset"] = "UAV_data_ft"
        cfg["use_UAV_feature"], cfg["use_UAV_feature_for_structure"] = True, True
        cfg["use_UoC_feature"], cfg["use_UoC_feature_for_structure"] = False, False
    elif data == "UoC_data_ft":
        cfg["on_dataset"] = "UoC_data_ft"
        cfg["use_UAV_feature"], cfg["use_UAV_feature_for_structure"] = False, False
        cfg["use_UoC_feature"], cfg["use_UoC_feature_for_structure"] = True, True
    else:
        raise ValueError("data must be UAV_data_ft or UoC_data_ft")
    return cfg


if __name__ == '__main__':
    data_list = ["UAV_data_ft"] #  ["UoC_data_ft", "UAV_data_ft"]
    used_best_K = False  # LPHGNN是否使用当均值F1最大时的最优K值，UoC: best_K = 5, UAV: best_K = 20
    K_list = [[50]]  # [[5], [10], [15], [20], [25], [30], [35], [40], [45], [50]]
    center_att_hid_list = [64]  # [8, 16, 32, 64, 128, 256, 512]  # 注意力Q、K、V隐层数量
    th_list = [0]  # [1, 2, 3, 4, 5]

    for used_data in data_list:
        if used_best_K:  # 重置K_list
            K_list = [[5]] if used_data == "UoC_data_ft" else [[20]]
        for used_K in K_list:
            for used_center_att_hid in center_att_hid_list:
                cfg = reset_config(used_data, used_K, used_center_att_hid)
                for used_th in th_list:
                    th = f"---{used_th}th"
                    from utils.save_item import save_item
                    save_item = save_item()
                    train.process(cfg, th, save_item)

    # os.system("shutdown -s -t 10")
