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
        loss_f = torch.mean(f**2)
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

        x_ic = x_mesh[0, :].reshape(-1, 1)
        t_ic = t_mesh[0, :].reshape(-1, 1)
        u_ic = self.ic_func(x_ic)

        x_lb = x_mesh[:, 0].reshape(-1, 1)  # x = -1
        t_lb = t_mesh[:, 0].reshape(-1, 1)  # 时间 t
        x_ub = x_mesh[:, -1].reshape(-1, 1)  # x = 1
        t_ub = t_mesh[:, -1].reshape(-1, 1)  # 相同的时间 t

        x_f = x_mesh.reshape(-1, 1)
        t_f = t_mesh.reshape(-1, 1)

        return t_f, x_f, t_ic, x_ic, u_ic, t_lb, x_lb, t_ub, x_ub

    def Load_ground_truth(self):
        data = scipy.io.loadmat(f'AllenCahn_D_0.0001_k_5.mat')
        t = (data['t'].T).reshape(-1, 1)  # (512)
        x = data["x"].reshape(-1, 1)  # (201)
        u = data["usol"]  # (201, 512)
        x_mesh, t_mesh = np.meshgrid(x, t)  # (201, 512), (201, 512)

        x_train = x_mesh[:101].reshape(-1, 1)
        t_train = t_mesh[:101].reshape(-1, 1)
        u_train = u[:101].reshape(-1, 1)

        x_all = x_mesh.reshape(-1, 1)
        t_all = t_mesh.reshape(-1, 1)
        u_test = u.reshape(-1, 1)

        return x_train, t_train, u_train, x_all, t_all, u_test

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


def trainer(model, pde, device, args, x_train, t_train, u_train, x_test, t_test, u_test):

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

    epochs = []
    train_loss = []
    test_l2 = []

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
        
        Rel_L2, RMSE, MAE, L2_error, MSE, Max_err, Ex_var_score = pde.evaluation(model, x_test[len(x_train):], t_test[len(x_train):], u_test[len(x_train):])
        rprint(ep, Rel_L2, RMSE, MAE, L2_error, MSE, Max_err, Ex_var_score)
        print("{}, {:s} {:>7.7}, {:s} {:>7.7}, {:s} {:>7.7}".format(
            datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S'),
            colored("PDE loss:", "yellow"), loss_f.item(),
            colored("IC loss:", "yellow"), loss_ic.item(),
            colored("BC loss:", "yellow"), loss_bc.item()), flush=True)

        epochs.append(ep)
        train_loss.append(loss.item())
        test_l2.append(Rel_L2)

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
    num_iter = 9999
    def closure():
        nonlocal num_iter
        num_iter += 1
        pred_f = model(x_f, t_f)
        loss_f = pde.Equation(x_f, t_f, pred_f)
        pred_u = model(x_ic, t_ic)
        loss_ic = torch.mean((pred_u - u_ic) ** 2)
        pred_lb = model(x_lb, t_lb)
        pred_ub = model(x_ub, t_ub)
        loss_bc = pde.compute_boundary(x_lb, x_ub, pred_lb, pred_ub)
        loss = loss_f + loss_bc + loss_ic

        Rel_L2, RMSE, MAE, L2_error, MSE, Max_err, Ex_var_score = pde.evaluation(model, x_test[len(x_train):], t_test[len(x_train):], u_test[len(x_train):])

        epochs.append(num_iter)
        train_loss.append(loss.item())
        test_l2.append(Rel_L2)

        optim.zero_grad()
        loss.backward()
        print("{}, {:s} {:>7.4f}".format(datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S'),
                                         colored("total loss", "yellow"), loss.item()))
        return loss

    optim.step(closure)
    np.savez('training_history_pinn.npz', epochs=epochs, train_loss=train_loss, test_l2=test_l2)
    torch.save(model.state_dict(), output_path + f'/best_model_{args.seed}.pt')
    print("{}, End of training. Restore the best weights".format(
        datetime.datetime.now().strftime('%y/%m/%d %H:%M:%S')), flush=True)


def main_pinn(args):

    set_seed(args.seed)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    pde = allencahn()

    x_train, t_train, u_train, x_test, t_test, u_test = pde.Load_ground_truth()
    x_train, t_train, u_train, x_test, t_test, u_test = to_tensor([x_train, t_train, u_train, x_test, t_test, u_test], device)
    # all_x = torch.cat([x_train, x_test], dim=0)
    # all_t = torch.cat([t_train, t_test], dim=0)
    # all_u = torch.cat([u_train, u_test], dim=0)
    # plot_single_result(all_x.reshape(201, 512)[0].detach().cpu().numpy(),
    #                    all_t.reshape(201, 512)[:, 0].detach().cpu().numpy(),
    #                    all_u.reshape(201, 512).detach().cpu().numpy())

    model = MLP().to(device)
    trainer(model, pde, device, args, x_train, t_train, u_train, x_test, t_test, u_test)

    if args.checkpoint:
        output_path = os.path.abspath(
            os.path.join(os.path.curdir, f"result_runs/pinn/"))
        model.load_state_dict(torch.load(output_path + f'/best_model_{args.seed}.pt', map_location=device, weights_only=True))

    pde.test(model, x_test, t_test, u_test, len(u_train), args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--patience", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--checkpoint", type=bool, default=False)
    args = parser.parse_args()
    main_pinn(args)
