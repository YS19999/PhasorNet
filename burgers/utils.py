import datetime
import copy
import json
import math
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from matplotlib import pyplot as plt
from termcolor import colored
from sklearn.metrics import explained_variance_score, max_error, mean_absolute_error, mean_squared_error


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # 设置Python哈希种子（对于使用哈希的操作）
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def to_tensor(array_list, device):
    new_list = []
    for data in array_list:
        new_list.append(torch.tensor(data, dtype=torch.float32, requires_grad=True).to(device))
    return new_list


def to_tensor_dict(array_dict, device):
    new_dict = {}
    for key, item in array_dict.items():
        grad = True
        if "_ic" in key:
            grad = False
        new_dict[key] = torch.tensor(item, dtype=torch.float32, requires_grad=grad).to(device)
    return new_dict


def to_tensor_train(array_dict, device):
    new_dict = {}
    for key, item in array_dict.items():
        new_dict[key] = {}
        for key1, item1 in item.items():
            grad = True
            if "_ic" in key:
                grad = False
            new_dict[key][key1] = torch.tensor(item1, dtype=torch.float32, requires_grad=grad).to(device)
    return new_dict


def rprint(ep, Rel_L2, RMSE, MAE, L2_error, MSE, Max_err, Ex_var_score):
    print(
        "{}, Epoch {}, {:s} {:>7.7}, {:s} {:>7.7}, {:s} {:>7.7}, {:s} {:>7.7}, {:s} {:>7.7}, {:s} {:>7.7}, {:s} {:>7.7}".format(
            datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S'), colored(ep, "green"),
            colored("L2 loss:", "blue"), L2_error,
            colored("Rel L2:", "blue"), Rel_L2,
            colored("RMSE:", "blue"), RMSE,
            colored("MAE:", "blue"), MAE,
            colored("MSE:", "blue"), MSE,
            colored("MAX Err:", "blue"), Max_err,
            colored("Exp Var:", "blue"), Ex_var_score), flush=True)


def make_result_dict(Rel_L2, RMSE, MAE, Max_err, Ex_var_score, train_Rel_L2, train_RMSE, train_MAE,
                                   train_Max_err, train_Ex_var_score, seed, pinn_type):

    return {
        "test_rel_l2": round(float(Rel_L2), 4),
        "test_rmse": round(float(RMSE), 4),
        "test_mae": round(float(MAE), 4),
        "test_max_err": round(float(Max_err), 4),
        "test_exp_var": round(float(Ex_var_score), 4),
        "train_l2_rel": round(float(train_Rel_L2), 4),
        "train_rmse": round(float(train_RMSE), 4),
        "train_mae": round(float(train_MAE), 4),
        "train_max_err": round(float(train_Max_err), 4),
        "train_exp_var": round(float(train_Ex_var_score), 4),
        "seed": seed,
        "method": pinn_type,
    }


def make_time_sequence(src, num_step=5, step=1e-4):
    dim = num_step
    src = np.repeat(np.expand_dims(src, axis=1), dim, axis=1)  # (N, L, 2)
    for i in range(num_step):
        src[:,i,-1] += step*i
    return src


def compute_metrics(pred, true):
    pred = pred.detach().cpu().numpy().flatten()
    true = true.detach().cpu().numpy().flatten()

    L2_error = np.mean((true - pred)**2)

    norm_true = np.linalg.norm(true)
    Rel_L2 = np.linalg.norm(true - pred) / norm_true

    MAE = mean_absolute_error(true, pred)
    MSE = mean_squared_error(true, pred)
    RMSE = np.sqrt(MSE)

    Max_err = max_error(true, pred)
    Ex_var_score = explained_variance_score(true, pred)

    return Rel_L2, RMSE, MAE, L2_error, MSE, Max_err, Ex_var_score


def make_result_file(result_dict, add_dict=None):

    if add_dict is not None:
        result_dict.update(add_dict)

    results_path = "result_Burgers.jsonl"
    with open(results_path, "a", encoding='UTF-8') as f:
        result_dict = json.dumps(result_dict, ensure_ascii=False)
        f.writelines(result_dict + '\n')


def plot_single_result(x, t, solution, title="PDE", cmap='rainbow'):
    font_size = 14
    plt.rcParams['font.size'] = font_size  # 基础字体大小
    plt.rcParams['axes.titlesize'] = font_size  # 坐标轴标题大小
    plt.rcParams['axes.labelsize'] = font_size  # 坐标轴标签大小
    plt.rcParams['xtick.labelsize'] = font_size  # x轴刻度标签大小
    plt.rcParams['ytick.labelsize'] = font_size  # y轴刻度标签大小
    plt.rcParams['legend.fontsize'] = font_size  # 图例字体大小
    plt.rcParams['figure.titlesize'] = font_size  # 图形标题大小
    """绘制单个结果"""
    plt.figure()
    im = plt.pcolormesh(t, x, solution.T, cmap=cmap, shading='auto')
    plt.title(title, fontweight='bold')
    plt.xlabel('t')
    plt.ylabel('x')
    # plt.colorbar(im, label='Solution Value')
    plt.colorbar()
    plt.tight_layout()
    # plt.savefig("introduction_burgers.pdf", dpi=450)
    plt.show()

def plot_curve(x, u0):
    plt.figure(figsize=(8, 4))
    plt.plot(x, u0, 'b-', linewidth=2, label=r'$u_0$')
    plt.xlabel('x')
    plt.ylabel('u')
    plt.title('Initial condition (PINN training data at t=0)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


class ResDataset(torch.utils.data.Dataset):
    def __init__(self, x_res, t_res):
        self.x_res, self.t_res = x_res, t_res

    def __len__(self):
        return len(self.x_res)

    def __getitem__(self, item):
        return self.x_res[item], self.t_res[item]


def res_dataloader(x, t, args):
    res_data = ResDataset(x, t)
    return torch.utils.data.DataLoader(res_data, batch_size=args.res_size, shuffle=True)


class ResDataset_mamba(torch.utils.data.Dataset):
    def __init__(self, x_res, t_res):
        self.x_res, self.t_res = x_res.reshape(512, 100, -1, 1), t_res.reshape(512, 100, -1, 1)

    def __len__(self):
        return self.x_res.shape[0]

    def __getitem__(self, item):
        x, t = self.x_res[item].reshape(100, -1, 1), self.t_res[item].reshape(100, -1, 1)
        return x, t


def res_dataloader_mamba(x, t, args):
    res_data = ResDataset_mamba(x, t)
    return torch.utils.data.DataLoader(res_data, batch_size=args.res_size, shuffle=False)
