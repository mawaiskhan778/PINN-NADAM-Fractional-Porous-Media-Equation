import math
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D

# ---------------------------------------------------------------
# Device / seed
# ---------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(3)

# ---------------------------------------------------------------
# Parameters (identical to the FDM script)
# ---------------------------------------------------------------
D = 1.0
L = 1.0
T = 0.1
Nx = 100
Nt = 100
dx = L / (Nx - 1)
dt = T / Nt
epochs = 20000

x = torch.linspace(0, L, Nx, device=device).view(-1, 1)
t = torch.linspace(0, T, Nt + 1, device=device).view(1, -1)


def initial_condition(x):
    return torch.sin(torch.pi * x)


# ---------------------------------------------------------------
# PINN definition
# ---------------------------------------------------------------
# ---------------------------------------------------------------
# ---------------------------------------------------------------
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=1))
# ---------------------------------------------------------------
# ---------------------------------------------------------------
def get_l1_weights(alpha, Nt):
    """
    L1 weights for the Caputo fractional derivative, 0 < alpha < 1.

    b_k = (k+1)^(1-alpha) - k^(1-alpha)

    The Gamma(2-alpha) factor is kept separate and
    included in the fractional derivative coefficient.
    """
    k = torch.arange(0, Nt, device=device, dtype=torch.float32)
    b = (k + 1.0) ** (1.0 - alpha) - k ** (1.0 - alpha)
    return b  # length Nt: weights[0..Nt-1] == b_k (Gamma(2-alpha) applied separately)


def build_l1_matrix(weights, Nt):
    """
    Build the lower-triangular L1 convolution matrix.

    Row n-1 corresponds to the fractional derivative at time t_n.
    """
    W = torch.zeros(Nt, Nt, device=device, dtype=torch.float32)
    for n in range(1, Nt + 1):
        for j in range(n):
            k = n - j - 1
            W[n - 1, j] = weights[k]
    return W


# ---------------------------------------------------------------
# PDE residual loss, enforced at EVERY time step n = 1..Nt
# ---------------------------------------------------------------
def loss_pde(model, W, coeff):
    """
    PDE residual for the time-fractional diffusion equation

        D_t^alpha u = D * u_xx

    using the L1 approximation for the Caputo fractional derivative.
    """
    # Number of interior spatial points
    M = Nx - 2

    # Interior spatial points
    x_int = x[1:-1]

    # Create (x, t) points for all time levels
    x_rep = (
        x_int
        .repeat(Nt + 1, 1)
        .clone()
        .detach()
        .requires_grad_(True)
    )

    t_rep = (
        t[0, :]
        .repeat_interleave(M)
        .view(-1, 1)
    )

    # Neural-network solution
    u_all = model(x_rep, t_rep)

    # First spatial derivative u_x
    u_x = torch.autograd.grad(
        u_all,
        x_rep,
        grad_outputs=torch.ones_like(u_all),
        create_graph=True,
        retain_graph=True
    )[0]

    # Second spatial derivative u_xx
    u_xx = torch.autograd.grad(
        u_x,
        x_rep,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True,
        retain_graph=True
    )[0]

    # Reshape solution: (Nt+1) x M
    u_hist = u_all.view(Nt + 1, M)
    u_xx_all = u_xx.view(Nt + 1, M)

    # Time increments: Δu_j = u_{j+1} - u_j
    du = u_hist[1:] - u_hist[:-1]

    # L1 Caputo fractional derivative:
    # D_t^alpha u(t_n) = 1/[Gamma(2-alpha) dt^alpha] * sum_{j=0}^{n-1} b_{n-j-1} (u_{j+1}-u_j)
    fractional_derivative = coeff * (W @ du)

    # Spatial derivative at t_1,...,t_Nt
    u_xx_future = u_xx_all[1:]

    # PDE residual: R = D_t^alpha u - D * u_xx
    residual = fractional_derivative - D * u_xx_future

    # Mean-square PDE residual
    loss = torch.mean(residual ** 2)

    return loss


# ---------------------------------------------------------------
# IC / BC loss (Dirichlet-zero, matches the FDM script)
# ---------------------------------------------------------------
def loss_ic_bc(model):
    t0 = torch.zeros_like(x)
    u0_pred = model(x, t0)
    u0_true = initial_condition(x)
    loss_ic = nn.MSELoss()(u0_pred, u0_true)

    tb = t.squeeze().view(-1, 1)
    xb0 = 0 * torch.ones_like(tb)
    xb1 = L * torch.ones_like(tb)
    u_x0 = model(xb0, tb)
    u_x1 = model(xb1, tb)
    loss_bc = nn.MSELoss()(u_x0, torch.zeros_like(u_x0)) + \
        nn.MSELoss()(u_x1, torch.zeros_like(u_x1))

    return loss_ic, loss_bc


# ---------------------------------------------------------------
# Evaluation grid for plotting / saving
# ---------------------------------------------------------------
x_eval = torch.linspace(0, L, Nx, device=device).view(-1, 1)
t_eval = torch.linspace(0, T, Nt + 1, device=device).view(1, -1)
X_eval, T_eval = torch.meshgrid(x_eval.squeeze(), t_eval.squeeze(), indexing='ij')
x_flat = X_eval.reshape(-1, 1)
t_flat = T_eval.reshape(-1, 1)
X_np = X_eval.cpu().numpy()
T_np = T_eval.cpu().numpy()

# ---------------------------------------------------------------
# Training
# ---------------------------------------------------------------
alpha_list = [0.7]

for alpha in alpha_list:
    print(f"\n====== Training for alpha = {alpha} (time-consistent L1 residual) ======\n")

    weights = get_l1_weights(alpha, Nt)
    W = build_l1_matrix(weights, Nt)

    coeff = 1.0 / (math.gamma(2.0 - alpha) * dt ** alpha)

    model = PINN().to(device)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=1e-3)

    loss_history = []

    for epoch in range(epochs):
        optimizer.zero_grad()

        loss_res = loss_pde(model, W, coeff)
        loss_ic, loss_bc = loss_ic_bc(model)

        total_loss = loss_res + loss_ic + loss_bc

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        loss_history.append(total_loss.item())

        if epoch % 100 == 0:
            print(
                f"[α={alpha:.2f}] Epoch {epoch:04d} | Total Loss: {total_loss.item():.3e} | "
                f"Residual: {loss_res.item():.3e} | IC: {loss_ic.item():.3e} | BC: {loss_bc.item():.3e}"
            )

    # -------------------------------------------------------
    # Save loss history
    # -------------------------------------------------------
    loss_df = pd.DataFrame({'Epoch': range(epochs), 'Total_Loss': loss_history})
    loss_df.to_excel(f'loss_vs_epoch_alpha_{alpha:.2f}_matched.xlsx', index=False)

    plt.figure(figsize=(8, 4))
    plt.plot(range(epochs), loss_history, label='Total Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Total Loss')
    plt.title(f'Total Loss vs. Epoch for α={alpha} (time-consistent)')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(f'loss_vs_epoch_alpha_{alpha:.2f}_matched.png')
    plt.show()

    # -------------------------------------------------------
    # Final-time prediction
    # -------------------------------------------------------
    with torch.no_grad():
        t_final = T * torch.ones_like(x)
        u_pred = model(x, t_final).cpu().numpy()

    plt.figure(figsize=(8, 4))
    plt.plot(x.cpu(), u_pred, label=f'PINN Prediction at t={T}')
    plt.plot(x.cpu(), initial_condition(x).cpu(), '--', label='Initial Condition')
    plt.xlabel('x')
    plt.ylabel('u(x,t)')
    plt.title(f'Fractional Diffusion (α={alpha}, D=1) - matched PINN')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # -------------------------------------------------------
    # 3D surface
    # -------------------------------------------------------
    with torch.no_grad():
        u_flat = model(x_flat, t_flat).cpu().numpy()

    U = u_flat.reshape(Nx, Nt + 1)
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X_np, T_np, U, cmap='viridis', edgecolor='none')
    ax.set_xlabel('x')
    ax.set_ylabel('t')
    ax.set_zlabel('u(x,t)')
    ax.set_title(f'3D Surface Plot for α={alpha} (matched PINN)')
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
    plt.tight_layout()
    plt.show()

    # -------------------------------------------------------
    # Save CSV (same column names as the FDM script for easy comparison)
    # -------------------------------------------------------
    df = pd.DataFrame({
        'x': X_eval.reshape(-1).cpu().numpy(),
        't': T_eval.reshape(-1).cpu().numpy(),
        'u_pred': u_flat.reshape(-1)
    })
    pinn_csv = f'pinn_prediction_alpha_{alpha:.2f}.csv'
    df.to_csv(pinn_csv, index=False)
    print(f"Results saved to '{pinn_csv}'")

    # -------------------------------------------------------
    # Direct comparison against the FDM (L1) solution, if present
    # -------------------------------------------------------
    fdm_csv = f'fdm_l1_prediction_alpha_{alpha:.2f}.csv'
    if os.path.exists(fdm_csv):
        fdm_df = pd.read_csv(fdm_csv)
        merged = pd.merge(df, fdm_df, on=['x', 't'], how='inner')
        if not merged.empty:
            err = merged['u_pred'] - merged['u_fdm']
            print(f"\nComparison with FDM (L1) solution ('{fdm_csv}'):")
            print(f"  L2 error  = {np.sqrt(np.mean(err ** 2)):.4e}")
            print(f"  Max error = {np.max(np.abs(err)):.4e}")
    else:
        print(
            f"\n(No '{fdm_csv}' found alongside this script - run the FDM "
            f"script first and place its CSV here to auto-compare.)"
        )

    # -------------------------------------------------------
    # Save all weights and biases
    # -------------------------------------------------------
    all_params = []
    for name, param in model.net.named_parameters():
        shape = param.shape
        flat_params = param.detach().cpu().numpy().flatten()

        for i, val in enumerate(flat_params):
            param_type = 'Weight' if 'weight' in name else 'Bias'

            if param_type == 'Weight':
                # For weights, the row in the matrix is the target neuron
                in_features = shape[1]
                neuron_index = i // in_features
            else:
                # For bias, the flat index is directly the neuron index
                neuron_index = i

            all_params.append({
                'Layer_Name': name,
                'Parameter_Type': param_type,
                'Neuron_Index': neuron_index,
                'Flat_Index': i,
                'Value': val
            })

    params_df = pd.DataFrame(all_params)
    params_filename = f'pinn_parameters_alpha_{alpha:.2f}.xlsx'
    params_df.to_excel(params_filename, index=False)

    print(f"\n[SUCCESS] All weights and biases saved to '{params_filename}'")
    print(f"Total parameters extracted: {len(all_params)}")