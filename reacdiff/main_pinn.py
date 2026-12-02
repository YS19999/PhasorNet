import datetime
import json
import os
import random
import time

import scipy
import argparse

import numpy as np
import torch
torch.cuda.init()
import torch.nn as nn
from termcolor import colored

from utils import rprint, compute_metrics, to_tensor, make_result_dict, plot_single_result, set_seed, make_result_file


class MLP(nn.Module):
    def __init__(self, in_dim=2, hidden_dim=128, out_dim=1, mlp_layers=6):
        super().__init__()

        layers = nn.ModuleList()
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(nn.Tanh())

        for i in range(mlp_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        X = torch.cat([x, t], dim=-1)
        u = self.net(X)
        return u


class reactiondiffusion:
    def __init__(self):
        super().__init__()
        self.nu = 2
        self.rho = 5
        # self.ic_func = lambda x: np.exp(-((x-np.pi)**2/(2*(np.pi/4)**2)))

    def ic_func(self, x):
        y = x - np.pi
        return 0.3 + 0.4 * np.cos(y) + 0.2 * np.cos(2 * y) + 0.08 * np.cos(3 * y) + 0.02 * np.cos(4 * y)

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

        f = u_t - (self.nu * u_xx) - (self.rho * u * (1 - u))
        loss_f = torch.mean(f ** 2)
        return loss_f

    def compute_boundary(self, x_lb, x_ub, u_lb, u_ub):
        u_x_lb = torch.autograd.grad(u_lb, x_lb, grad_outputs=torch.ones_like(u_lb), retain_graph=True, create_graph=True)[0]
        u_x_ub = torch.autograd.grad(u_ub, x_ub, grad_outputs=torch.ones_like(u_ub), retain_graph=True, create_graph=True)[0]
        loss_bc1 = torch.mean((u_lb - u_ub) ** 2)
        loss_bc2 = torch.mean((u_x_lb - u_x_ub) ** 2)
        return loss_bc1 + loss_bc2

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
        A = u * np.exp(rho * dt)
        B = (1 - u)
        u = A / (A+B)
        return u

    def diffusion(self, u, nu, dt, complex2):
        A = np.exp(nu * complex2 * dt)
        u_hat = np.fft.fft(u)
        u_hat *= A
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
        dt = t_range[1] / number_t
        u = np.zeros((number_x, number_t))
        complex_pos = 1j * np.arange(0, number_x / 2 + 1, 1)
        complex_neg = 1j * np.arange(-number_x / 2 + 1, 0, 1)
        complex = np.concatenate((complex_pos, complex_neg))
        complex2 = complex * complex
        # call u0 this way so array is (n, ), so each row of u should also be (n, )
        initial_u = self.ic_func(x)
        u[:, 0] = initial_u
        u_ = initial_u
        for i in range(number_t - 1):
            u_ = self.reaction(u_, self.rho, dt)
            u_ = self.diffusion(u_, self.nu, dt, complex2)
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
                                           train_MAE, train_Max_err, train_ExVar_score, args.seed, "PINN")

            # 保存结果
            make_result_file(result_dict)


def trainer(model, pde, device, args, x_train, t_train, u_train):

    # 加载训练数据
    t_f, x_f, t_ic, x_ic, u_ic, t_lb, x_lb, t_ub, x_ub = pde.Load_train_data()
    t_f, x_f, t_ic, x_ic, u_ic, t_lb, x_lb, t_ub, x_ub = to_tensor([t_f, x_f, t_ic, x_ic, u_ic, t_lb, x_lb, t_ub, x_ub],
                                                                   device)
                                                                   
    adam_optim = torch.optim.Adam(model.parameters())
    optim = torch.optim.LBFGS(
        model.parameters(),
        max_iter=10000,
        max_eval=10000,
        tolerance_grad=1e-5,
        tolerance_change=1.0 * np.finfo(float).eps,
        line_search_fn="strong_wolfe"  # can be "strong_wolfe"
    )

    print("{}, Start to train {}".format(datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S'), "PINN"), flush=True)
    output_path = os.path.abspath(os.path.join(os.path.curdir, f"result_runs/pinn/"))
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
        loss_bc = pde.compute_boundary(x_lb, x_ub, pred_lb, pred_ub)
        loss = loss_f + loss_bc + loss_ic

        adam_optim.zero_grad()
        loss.backward()
        adam_optim.step()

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

    print("{}, End of Adam training. Restore the best weights for L-BFGS.".format(
        datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S')), flush=True)
    model.load_state_dict(torch.load(output_path + f'/best_model_{args.seed}.pt', weights_only=True))
    time.sleep(3)

    def closure():
        pred_f = model(x_f, t_f)
        loss_f = pde.Equation(x_f, t_f, pred_f)
        pred_u = model(x_ic, t_ic)
        loss_ic = torch.mean((pred_u - u_ic) ** 2)
        pred_lb = model(x_lb, t_lb)
        pred_ub = model(x_ub, t_ub)
        loss_bc = pde.compute_boundary(x_lb, x_ub, pred_lb, pred_ub)
        loss = loss_f + loss_bc + loss_ic
        optim.zero_grad()
        loss.backward()
        print("{}, {:s} {:>7.4f}".format(datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S'),
                                         colored("total loss", "yellow"), loss.item()))
        return loss

    optim.step(closure)
    torch.save(model.state_dict(), output_path + f'/best_model_{args.seed}.pt')
    print("{}, End of training. Restore the best weights".format(
        datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S')), flush=True)


def main_pinn(args):

    set_seed(args.seed)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    pde = reactiondiffusion()

    x_train, t_train, u_train, x_test, t_test, u_test = pde.Load_ground_truth()
    x_train, t_train, u_train, x_test, t_test, u_test = to_tensor([x_train, t_train, u_train, x_test, t_test, u_test], device)

    model = MLP().to(device)
    trainer(model, pde, device, args, x_train, t_train, u_train)

    if args.checkpoint:
        output_path = os.path.abspath(
            os.path.join(os.path.curdir, f"result_runs/pinn/"))
        model.load_state_dict(torch.load(output_path + f'/best_model_{args.seed}.pt', map_location=device, weights_only=True))

    pde.test(model, x_test, t_test, u_test, len(u_train), args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--patience", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=20000)
    parser.add_argument("--checkpoint", type=bool, default=False)
    args = parser.parse_args()
    main_pinn(args)
