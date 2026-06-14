import numpy as np
from matplotlib import pyplot as plt, font_manager, rcParams

# 设置全局字体及大小，设置公式字体
config = {
    "font.family":'serif',        # 衬线字体
    "font.size": 12,              # 相当于小四大小
    "mathtext.fontset":'stix',    # matplotlib渲染数学字体时使用的字体，和Times New Roman差别不大
    "font.serif": ['SimSun'],     # 宋体SimSun
    "axes.unicode_minus": False,  # 用来正常显示负号
    "xtick.direction":'in',       # 横坐标轴的刻度设置向内(in)或向外(out)
    "ytick.direction":'in',       # 纵坐标轴的刻度设置向内(in)或向外(out)
}
rcParams.update(config)

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.sans-serif'] = ['SimSun']  #显示中文

def plot_embedding(data, label, classes_num, condition_plot, *,
                   all_condition_indices=None, train_condition_indices=None, this_condition_groups=None):
    x_min, x_max = np.min(data, 0), np.max(data, 0)
    data = (data - x_min) / (x_max - x_min)  # 归一化

    fig = plt.figure(figsize=(5, 4))
    # fig = plt.figure()

    plt.rcParams['xtick.direction'] = 'in'  # 将x周的刻度线方向设置向内
    plt.rcParams['ytick.direction'] = 'in'  # 将y轴的刻度方向设置向内

    ax = plt.subplot(111)
    # 创建局部变量存放Plot以绘制相应的legend
    fig_leg = []
    list(map(lambda x: fig_leg.append(x), range(classes_num)))
    # marker = ['p', 'o', '^', 'P', '*', 'x', 's', '+', 'd', 'X', 'D', '>', 'H', '1', 'h', '<', '2'] * 4
    marker = ['o', '^', 'p', 'P', '*', 's', 'x', 'X', '+', 'd', 'D', '>', 'H', 'h', '<', '1', '2']
    cm = plt.cm.get_cmap("tab20")
    if condition_plot == "use_condition_plot" or condition_plot == "plot_conditional_HyperGroup":
        for i in range(data.shape[0]):
            if i in all_condition_indices:  # 数据属于当下工况数据
                if i in train_condition_indices:  # 数据属于当前工况训练数据
                    if condition_plot == "plot_conditional_HyperGroup":  # 如果要对当下工况训练数据各子团绘制不同颜色
                        for j in range(len(this_condition_groups)):  # 遍历子团，找到数据属于哪个子团
                            if i in this_condition_groups[j]:
                                color = cm.colors[j % 20]  # 注意20个子团以上颜色会重复
                                break  # 找到即跳出
                    else:  # 不对当下工况训练数据各子团绘制不同颜色
                        color = "Red"
                else:  # 数据属于当下工况测试数据
                    color = "Black"
                fig_leg[int(label[i])] = plt.plot(data[i, 0], data[i, 1], linestyle='', marker=marker[int(label[i])],
                                                  markersize=3, color=color)
            else:  # 数据不属于当下工况数据
                color = "Gray"
                fig_leg[int(label[i])] = plt.plot(data[i, 0], data[i, 1], linestyle='', marker=marker[int(label[i])],
                                                  markersize=1, color=color)

    else:
        for i in range(data.shape[0]):
            fig_leg[int(label[i])] = plt.plot(data[i, 0], data[i, 1], linestyle='', marker=marker[int(label[i])],
                                              markersize=3, color=plt.cm.tab20(label[i] % 20))
            #  here "% 20." means using tab20 (20 colors total) iteratively
    my_font = font_manager.FontProperties(family='Times New Roman', size=10)

    hand = list(map(lambda x: x[0], fig_leg))
    plt.legend(loc='right', ncol=1, frameon=True, labelspacing=0.5, columnspacing=0.4, handletextpad=0.2,
               prop=my_font, handlelength=1, bbox_to_anchor=(1.12, 0.5),
               handles=hand, labels=list(range(1, classes_num+1, 1)))

    plt.xticks(weight="bold")
    plt.yticks(weight="bold")
    # ax.set_xlim(0, 1)
    # ax.set_ylim(0, 1)
    ax.set_xlabel("Dimension 1", weight="bold")
    ax.set_ylabel("Dimension 2", weight="bold")
    #
    # plt.xticks([])
    # plt.yticks([])

    # plt.xlim([data[:, 0].min() - 0.05, data[:, 0].max() + 0.05])
    # plt.ylim([data[:, 1].min() - 0.05, data[:, 1].max() + 0.05])

    return fig
