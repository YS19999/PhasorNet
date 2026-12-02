import argparse
import datetime
import json
import os
import random

import numpy as np
import scipy
import torch
import matplotlib.pyplot as plt
from termcolor import colored
from torch import nn

from utils import make_time_sequence, rprint, compute_metrics, to_tensor, plot_single_result, set_seed, make_result_dict, make_result_file, res_dataloader
from utils_transformer import Transformer


def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.01)


class allencahn:
    def __init__(self):
        super().__init__()
        self.D = 0.0001
        self.K = 5
        self.ic_func = lambda x: (x ** 2) * np.cos(np.pi * x)

    def Equation(self, x, t, u):
        u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), retain_graph=True, create_graph=True)[0]
        u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), retain_graph=True, create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), retain_graph=True, create_graph=True)[0]
        f = u_t - self.D * u_xx + self.K * (u ** 3) - self.K * u
        loss_f = torch.mean(f ** 2)
        return loss_f

    def compute_boundary(self, x_lb, x_ub, u_lb, u_ub):
        u_x_lb = torch.autograd.grad(u_lb, x_lb, grad_outputs=torch.ones_like(u_lb), retain_graph=True, create_graph=True)[0]
        u_x_ub = torch.autograd.grad(u_ub, x_ub, grad_outputs=torch.ones_like(u_ub), retain_graph=True, create_graph=True)[0]
        loss_bc1 = torch.mean((u_lb - u_ub) ** 2)
        loss_bc2 = torch.mean((u_x_lb - u_x_ub) ** 2)
        return loss_bc1 + loss_bc2

    def Load_train_data(self):

        data = scipy.io.loadmat(f'AllenCahn_D_0.0001_k_5.mat')
        t = (data['t'].T).reshape(-1, 1)  # (512)
        x = data["x"].reshape(-1, 1)  # (201)
        x_mesh, t_mesh = np.meshgrid(x, t)  # (201, 512), (201, 512)
        x_mesh = x_mesh[:101, :]
        t_mesh = t_mesh[:101, :]
        u_ic = self.ic_func(x_mesh[0, :]).reshape(-1, 1)

        data = np.concatenate((np.expand_dims(x_mesh, -1), np.expand_dims(t_mesh, -1)), axis=-1)
        b_left = data[0, :, :]
        b_right = data[-1, :, :]
        b_upper = data[:, -1, :]
        b_lower = data[:, 0, :]
        res = data.reshape(-1, 2)
        return res, b_left, b_right, b_upper, b_lower, u_ic

    def Load_ground_truth(self):

        data = scipy.io.loadmat(f'AllenCahn_D_0.0001_k_5.mat')
        t = (data['t'].T).reshape(-1, 1)
        x = data["x"].reshape(-1, 1)
        u = data["usol"]

        X, T = np.meshgrid(x, t)

        x_train = X[:101].reshape(-1, 1)
        t_train = T[:101].reshape(-1, 1)
        u_train = u[:101].reshape(-1, 1)

        x_test = X.reshape(-1, 1)
        t_test = T.reshape(-1, 1)
        u_test = u.reshape(-1, 1)

        return x_train, t_train, u_train, x_test, t_test, u_test

    def evaluation(self, model, x, t, u):
        model.eval()
        with torch.no_grad():
            pred_u = model(x, t)[:, 0:1].reshape(-1, 1)
            Rel_L2, RMSE, MAE, L2_error, MSE, Max_err, Ex_var_score = compute_metrics(pred_u, u)
            return Rel_L2, RMSE, MAE, L2_error, MSE, Max_err, Ex_var_score

    def test(self, model, x, t, u, len_train, args):
        model.eval()
        with torch.no_grad():
            pred_u = model(x, t)[:, 0:1].reshape(-1, 1)
            train_L2RE, train_RMSE, train_MAE, train_L2, train_MSE, train_Max_err, train_ExVar_score = compute_metrics(
                pred_u[:len_train], u[:len_train])
            test_L2RE, test_RMSE, test_MAE, test_L2, test_MSE, test_Max_err, test_ExVar_score = compute_metrics(
                pred_u[len_train:], u[len_train:])

            rprint("Train", train_L2RE, train_RMSE, train_MAE, train_L2, train_MSE, train_Max_err, train_ExVar_score)
            rprint("test", test_L2RE, test_RMSE, test_MAE, test_L2, test_MSE, test_Max_err, test_ExVar_score)

            result_dict = make_result_dict(test_L2RE, test_RMSE, test_MAE, test_Max_err, test_ExVar_score, train_L2RE,
                                           train_RMSE,
                                           train_MAE, train_Max_err, train_ExVar_score, args.seed, "PINNsFormer")

            # 保存结果
            make_result_file(result_dict)

def train(model, pde, device, args, x_train, t_train, u_train):

    res, b_left, b_right, b_upper, b_lower, u_ic = pde.Load_train_data()
    res = make_time_sequence(res, num_step=args.num_step, step=args.step_size)
    b_left = make_time_sequence(b_left, num_step=args.num_step, step=args.step_size)
    b_right = make_time_sequence(b_right, num_step=args.num_step, step=args.step_size)
    b_upper = make_time_sequence(b_upper, num_step=args.num_step, step=args.step_size)
    b_lower = make_time_sequence(b_lower, num_step=args.num_step, step=args.step_size)

    res, b_left, b_right, b_upper, b_lower, u_ic = to_tensor([res, b_left, b_right, b_upper, b_lower, u_ic], device)
    x_res, t_res = res[:, ..., 0:1], res[:, ..., 1:2]
    x_left, t_left = b_left[:, ..., 0:1], b_left[:, ..., 1:2]
    x_upper, t_upper = b_upper[:, ..., 0:1], b_upper[:, ..., 1:2]
    x_lower, t_lower = b_lower[:, ..., 0:1], b_lower[:, ..., 1:2]
    optim = torch.optim.LBFGS(model.parameters(), line_search_fn='strong_wolfe')

    print("{}, Start to train {}".format(datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S'), "PINNsFormer"),
          flush=True)
    output_path = os.path.abspath(os.path.join(os.path.curdir, f"result_runs/pinnformer/"))
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    best_rel_l2 = 10000
    patience = 0
    res_loader = res_dataloader(x_res, t_res, args)
    nan_flag = False
    for ep in range(int(args.epochs // 20)):
        model.train()
        for x_res, t_res in res_loader:
            def closure():
                nonlocal nan_flag
                pred_res = model(x_res, t_res)
                pred_left = model(x_left, t_left)
                pred_upper = model(x_upper, t_upper)
                pred_lower = model(x_lower, t_lower)

                loss_res = pde.Equation(x_res, t_res, pred_res)
                loss_bc = pde.compute_boundary(x_lower, x_upper, pred_lower, pred_upper)
                loss_ic = torch.mean((pred_left[:, 0] - u_ic) ** 2)
                loss = loss_res + loss_bc + loss_ic
                if torch.isnan(loss):
                    nan_flag = True
                    return torch.tensor(0.0, requires_grad=True)
                optim.zero_grad()
                loss.backward()
                print("{}, {:s} {:>7.4f}".format(datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S'),
                                                colored("total loss", "yellow"), loss.item()))
                return loss

            optim.step(closure)
            if nan_flag:
                break

            Rel_L2, RMSE, MAE, L2_error, MSE, Max_err, Ex_var_score = pde.evaluation(model, x_train, t_train, u_train)
            rprint(ep, Rel_L2, RMSE, MAE, L2_error, MSE, Max_err, Ex_var_score)

            if Rel_L2 < best_rel_l2:
                best_rel_l2 = Rel_L2
                torch.save(model.state_dict(), output_path + f'/best_model_{args.seed}.pt')
                print("{}, {}".format(
                    datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S'),
                    colored("saving the best model state", "red")), flush=True)
                patience = 0
            else:
                patience += 1

            if patience >= args.patience:
                break

        if nan_flag or patience >= args.patience:
            break

    print("{}, End of training. Restore the best weights".format(
        datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S')), flush=True)
    model.load_state_dict(torch.load(output_path + f'/best_model_{args.seed}.pt', weights_only=True))


def main_pinnformer(args):

    set_seed(args.seed)
    device = f"cuda:{args.cuda}" if args.cuda != -1 else "cpu"

    pde = allencahn()
    x_train, t_train, u_train, x_test, t_test, u_test = pde.Load_ground_truth()
    X = np.concatenate([x_train, t_train], axis=1)
    X = make_time_sequence(X, num_step=args.num_step, step=args.step_size)
    x_train = X[:, :, 0:1]
    t_train = X[:, :, 1:2]
    X = np.concatenate([x_test, t_test], axis=1)
    X = make_time_sequence(X, num_step=args.num_step, step=args.step_size)
    x_test = X[:, :, 0:1]
    t_test = X[:, :, 1:2]
    x_train, t_train, u_train, x_test, t_test, u_test = to_tensor([x_train, t_train, u_train, x_test, t_test, u_test], device)

    model = Transformer().to(device)
    model.apply(init_weights)

    train(model, pde, device, args, x_train, t_train, u_train)

    if args.checkpoint:
        output_path = os.path.abspath(
            os.path.join(os.path.curdir, f"result_runs/pinnformer/"))
        model.load_state_dict(torch.load(output_path + f'/best_model_{args.seed}.pt', map_location=device, weights_only=True))

    pde.test(model, x_test, t_test, u_test, len(u_train), args)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--step_size", type=float, default=1e-4)
    parser.add_argument("--num_step", type=int, default=5)
    parser.add_argument("--res_size", type=int, default=6464)

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=20000)
    parser.add_argument("--checkpoint", type=bool, default=False)
    args = parser.parse_args()
    # main_pinnformer(args)
    for seed in range(1, 6):
        setattr(args, 'seed', seed)
        main_pinnformer(args)