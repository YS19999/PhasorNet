import datetime
import json
import math
import os
import random
import time
import scipy
import argparse
from termcolor import colored

import numpy as np
import torch
import torch.nn as nn
import torch.nn.init as init
from torchdiffeq import odeint
from typing import Optional, Dict, Union, Callable

from utils import rprint, compute_metrics, to_tensor, make_result_dict, plot_single_result, set_seed, make_result_file

torch.cuda.init()


class NeuralNet(nn.Module):
    def __init__(self, in_features=5, hidden_dim=64, out_dim=1, mlp_layer=6):
        super().__init__()

        layers = nn.ModuleList()
        layers.append(nn.Linear(in_features, hidden_dim))
        layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.Tanh())

        for i in range(mlp_layer - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.Tanh())

        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(50.0))

    def embedding_x(self, x, t):

        ### 傅里叶特征工程
        cos_vals = torch.cos(self.alpha * x) * torch.sin(self.beta * t)  # 形状: (batch_size, 10)
        sin_vals = torch.sin(self.alpha * x) * torch.cos(self.beta * t)  # 形状: (batch_size, 10)

        ### 域特定知识
        d_knowledge = 1/2+1/2*torch.sin(x)
        
        ### 常数偏置项，形状与 x 相同，通常为 (batch_size, 1)
        ones = torch.ones_like(x)

        H = torch.cat([t, ones, cos_vals, sin_vals, d_knowledge], dim=1)  # (batch_size, 5)
        return H

    def forward(self, x, t):
        X = self.embedding_x(x, t)  # [batch_size, 5]
        u = self.net(X)
        return u


class cdr:
    def __init__(self):
        super().__init__()
        self.beta = 50
        self.nu = 2
        self.rho = 5
        # x0 = np.pi
        # sigma = np.pi / 4
        # self.ic_func = lambda x: np.exp(-np.power((x - x0) / sigma, 2.) / 2.)
        self.ic_func = lambda x: 1/2+1/2*np.sin(x)

    def Equation(self, x, t, u):

        u_x = torch.autograd.grad(
            u, x,
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True)[0]

        u_xx = torch.autograd.grad(
            u_x, x,
            grad_outputs=torch.ones_like(u_x),
            retain_graph=True,
            create_graph=True)[0]

        u_t = torch.autograd.grad(
            u, t,
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True)[0]
        f = (self.beta * u_x) - (self.nu * u_xx) - (self.rho * u * (1 - u)) + u_t

        loss_f = torch.mean(f**2)
        return loss_f

    def compute_boundary(self, u_lb, u_ub):
        loss_bc1 = torch.mean((u_lb - u_ub) ** 2)
        return loss_bc1

    def Load_train_data(self):

        x_range = (0, 2 * np.pi)
        t_range = (0, 1)
        number_x = 256
        number_t = 201
        x = np.linspace(x_range[0], x_range[1], number_x)
        t = np.linspace(t_range[0], t_range[1], number_t).reshape(-1, 1)
        X, T = np.meshgrid(x, t)

        x_mesh = X[:101, :]  # (101, 201)
        t_mesh = T[:101, :]  # (101, 201) 0~0.5

        x_f = x_mesh.reshape(-1, 1)
        t_f = t_mesh.reshape(-1, 1)

        x_ic = x_mesh[0, :].reshape(-1, 1)
        t_ic = t_mesh[0, :].reshape(-1, 1)
        u_ic = self.ic_func(x_ic)

        x_lb = x_mesh[:, 0].reshape(-1, 1)  # x = -1
        t_lb = t_mesh[:, 0].reshape(-1, 1)  # 时间 t
        x_ub = x_mesh[:, -1].reshape(-1, 1)  # x = 1
        t_ub = t_mesh[:, -1].reshape(-1, 1)  # 相同的时间 t

        return t_f, x_f, t_ic, x_ic, u_ic, t_lb, x_lb, t_ub, x_ub

    def reaction(self, u, rho, dt):
        factor_1 = u * np.exp(rho * dt)
        factor_2 = (1 - u)
        u = factor_1 / (factor_2 + factor_1)
        return u

    def convection_diffusion(self, u, beta, nu, dt, IKX, IKX2):
        """ du/dt = -beta*du/dx + nu*d2u/dx2
        """
        factor = np.exp(nu * IKX2 * dt - beta * IKX * dt)
        u_hat = np.fft.fft(u)
        u_hat *= factor
        u = np.real(np.fft.ifft(u_hat))
        return u

    def Load_ground_truth(self):

        x_range = (0, 2 * np.pi)
        t_range = (0, 1)

        number_x = 256
        number_t = 201
        x = np.linspace(x_range[0], x_range[1], number_x)
        t = np.linspace(t_range[0], t_range[1], number_t).reshape(-1, 1)
        X, T = np.meshgrid(x, t)  # (101, 256), (101, 256)

        dt = t_range[1] / (number_t - 1)
        u = np.zeros((number_x, number_t))
        IKX_pos = 1j * np.arange(0, number_x / 2 + 1, 1)
        IKX_neg = 1j * np.arange(-number_x / 2 + 1, 0, 1)
        IKX = np.concatenate((IKX_pos, IKX_neg))
        IKX2 = IKX * IKX
        u0 = self.ic_func(x)
        u[:, 0] = u0
        u_ = u0
        for i in range(number_t - 1):
            u_ = self.reaction(u_, self.rho, dt)
            u_ = self.convection_diffusion(u_, self.beta, self.nu, dt, IKX, IKX2)
            u[:, i + 1] = u_
        u = u.T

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
            pred_u = model(x, t)
            Rel_L2, RMSE, MAE, L2_error, MSE, Max_err, Ex_var_score = compute_metrics(pred_u, u)
            return Rel_L2, RMSE, MAE, L2_error, MSE, Max_err, Ex_var_score

    def test(self, model, x, t, u, len_train, args):
        model.eval()
        with torch.no_grad():
            pred_u = model(x, t)
            train_L2RE, train_RMSE, train_MAE, train_L2, train_MSE, train_Max_err, train_ExVar_score = compute_metrics(
                pred_u[:len_train], u[:len_train])
            test_L2RE, test_RMSE, test_MAE, test_L2, test_MSE, test_Max_err, test_ExVar_score = compute_metrics(
                pred_u[len_train:], u[len_train:])

            rprint("Train", train_L2RE, train_RMSE, train_MAE, train_L2, train_MSE, train_Max_err, train_ExVar_score)
            rprint("test", test_L2RE, test_RMSE, test_MAE, test_L2, test_MSE, test_Max_err, test_ExVar_score)

            result_dict = make_result_dict(test_L2RE, test_RMSE, test_MAE, test_Max_err, test_ExVar_score, train_L2RE,
                                           train_RMSE,
                                           train_MAE, train_Max_err, train_ExVar_score, args.seed, "NEW")

            # 保存结果
            make_result_file(result_dict)


def train(model, pde, device, args, x_train, t_train, u_train):
    t_f, x_f, t_ic, x_ic, u_ic, t_lb, x_lb, t_ub, x_ub = pde.Load_train_data()
    t_f, x_f, t_ic, x_ic, u_ic, t_lb, x_lb, t_ub, x_ub = to_tensor([t_f, x_f, t_ic, x_ic, u_ic, t_lb, x_lb, t_ub, x_ub],
                                                                   device)
    adam_optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(adam_optim, gamma=0.9)
    optim = torch.optim.LBFGS(
        model.parameters(),
        max_iter=10000,
        max_eval=10000,
        tolerance_grad=1e-5,
        tolerance_change=1.0 * np.finfo(float).eps,
        line_search_fn="strong_wolfe"  # can be "strong_wolfe"
    )

    print("{}, Start to train {}".format(datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S'), "NEW"), flush=True)
    output_path = os.path.abspath(os.path.join(os.path.curdir, f"result_runs/new/"))
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    best_rel_l2 = 10000
    patience = 0
    for ep in range(args.epochs):
        model.train()
        pred_f = model(x_f, t_f)
        loss_f = pde.Equation(x_f, t_f, pred_f)
        pred_u = model(x_ic, t_ic)
        loss_ic = torch.mean((pred_u - u_ic) ** 2)
        pred_lb = model(x_lb, t_lb)
        pred_ub = model(x_ub, t_ub)
        loss_bc = pde.compute_boundary(pred_lb, pred_ub)
        loss = loss_f + loss_bc + loss_ic

        adam_optim.zero_grad()
        loss.backward()
        adam_optim.step()
        scheduler.step()

        Rel_L2, RMSE, MAE, L2_error, MSE, Max_err, Ex_var_score = pde.evaluation(model, x_train, t_train, u_train)
        rprint(ep, Rel_L2, RMSE, MAE, L2_error, MSE, Max_err, Ex_var_score)
        print("{}, {:s} {:>7.7}, {:s} {:>7.7}, {:s} {:>7.7}".format(
            datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S'),
            colored("PDE loss:", "yellow"), loss_f.item(),
            colored("IC loss:", "yellow"), loss_ic.item(),
            colored("BC loss:", "yellow"), loss_bc.item(),), flush=True)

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

    print("{}, End of Adam training. Restore the best weights for L-BFGS.".format(
        datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S')), flush=True)
    model.load_state_dict(torch.load(output_path + f'/best_model_{args.seed}.pt', weights_only=True))
    time.sleep(1)
    iter_num = 1

    def closure():
        nonlocal iter_num
        pred_f = model(x_f, t_f)
        loss_f = pde.Equation(x_f, t_f, pred_f)
        pred_u = model(x_ic, t_ic)
        loss_ic = torch.mean((pred_u - u_ic) ** 2)
        pred_lb = model(x_lb, t_lb)
        pred_ub = model(x_ub, t_ub)
        loss_bc = pde.compute_boundary(pred_lb, pred_ub)
        loss = loss_f + loss_bc + loss_ic
        optim.zero_grad()
        loss.backward()
        print("{}, Epoch {}, {:s} {:>7.7}, {:s} {:>7.7}, {:s} {:>7.7}".format(
            datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S'), colored(iter_num, "green"),
            colored("PDE loss:", "blue"), loss_f.item(),
            colored("IC loss:", "blue"), loss_ic.item(),
            colored("BC loss:", "blue"), loss_bc.item(),), flush=True)
        iter_num += 1
        return loss

    optim.step(closure)
    torch.save(model.state_dict(), output_path + f'/best_model_{args.seed}.pt')
    print("{}, End of training. Restore the best weights".format(
        datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S')), flush=True)


def main(args):
    set_seed(args.seed)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    pde = cdr()

    x_train, t_train, u_train, x_all, t_all, u_test = pde.Load_ground_truth()
    x_train, t_train, u_train, x_all, t_all, u_test = to_tensor([x_train, t_train, u_train, x_all, t_all, u_test],
                                                                device)

    model = NeuralNet().to(device)
    train(model, pde, device, args, x_train, t_train, u_train)

    if args.checkpoint:
        output_path = os.path.abspath(
            os.path.join(os.path.curdir, f"result_runs/new/"))
        model.load_state_dict(
            torch.load(output_path + f'/best_model_{args.seed}.pt', map_location=device, weights_only=True))

    pde.test(model, x_all, t_all, u_test, len(u_train), args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--adapt_epoch", type=int, default=10000)
    parser.add_argument("--checkpoint", type=bool, default=False)
    args = parser.parse_args()
    # main(args)
    for seed in range(1, 6):
        setattr(args, 'seed', seed)
        main(args)