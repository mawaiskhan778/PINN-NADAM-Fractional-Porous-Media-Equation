import math
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ---------------------------------------------------------------
# Problem being solved
# ---------------------------------------------------------------
#   D_t^alpha J(x,t) = d/dx( J^m * dJ/dx ),   m > 1,  0 < alpha < 1
#   J(x,0) = 1 - x^2,               x in [-1, 1]
#   J(-1,t) = J(1,t) = 0,           t in [0, T]
#
# This is the time-fractional (Caputo, L1 scheme) nonlinear
# porous-medium equation. It reduces to the original linear
# fractional diffusion script when m -> 0 formally, but here we
# keep the full nonlinear flux term J^m * J_x.
# ---------------------------------------------------------------

# ---------------------------------------------------------------
# Device / seed
# ---------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

# ---------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------
X_MIN = -1.0
X_MAX = 1.0
T = 0.1
Nx = 100
Nt = 100
dx = (X_MAX - X_MIN) / (Nx - 1)
dt = T / Nt
epochs = 20000

# Nonlinearity exponent for the porous-medium flux J^m * J_x, m > 1
m_exponent = 1.5

# Small floor to keep J^(m-1) well-defined / stable during training
# (J is expected to stay >= 0 given the IC and Dirichlet-zero BCs,
# but the network's intermediate iterates can dip slightly negative).
J_FLOOR = 1e-6

x = torch.linspace(X_MIN, X_MAX, Nx, device=device).view(-1, 1)
t = torch.linspace(0, T, Nt + 1, device=device).view(1, -1)


def initial_condition(x):
    return 1.0 - x ** 2


def safe_pow(u, p):
    """u**p with u clamped away from 0/negative, for non-integer p."""
    return torch.clamp(u, min=J_FLOOR) ** p


# ---------------------------------------------------------------
# PINN definition
# ---------------------------------------------------------------
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
             nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=1))


# ---------------------------------------------------------------
# L1 weights, correctly scaled by Gamma(2 - alpha) (not log-gamma)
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
def loss_pde(model, W, coeff, m):
    """
    PDE residual for the time-fractional porous-medium equation

        D_t^alpha J = d/dx( J^m * J_x )
                    = m * J^(m-1) * (J_x)^2 + J^m * J_xx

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

    # Neural-network solution J(x,t)
    J_all = model(x_rep, t_rep)

    # First spatial derivative J_x
    J_x = torch.autograd.grad(
        J_all,
        x_rep,
        grad_outputs=torch.ones_like(J_all),
        create_graph=True,
        retain_graph=True
    )[0]

    # Second spatial derivative J_xx
    J_xx = torch.autograd.grad(
        J_x,
        x_rep,
        grad_outputs=torch.ones_like(J_x),
        create_graph=True,
        retain_graph=True
    )[0]

    # Nonlinear porous-medium flux term:
    #   d/dx( J^m * J_x ) = m * J^(m-1) * J_x^2 + J^m * J_xx
    Jm_minus1 = safe_pow(J_all, m - 1.0)
    Jm = safe_pow(J_all, m)
    flux_term = m * Jm_minus1 * (J_x ** 2) + Jm * J_xx

    # Reshape: (Nt+1) x M
    J_hist = J_all.view(Nt + 1, M)
    flux_all = flux_term.view(Nt + 1, M)

    # Time increments: dJ_j = J_{j+1} - J_j
    dJ = J_hist[1:] - J_hist[:-1]

    # L1 Caputo fractional derivative:
    # D_t^alpha J(t_n) = 1/[Gamma(2-alpha) dt^alpha] * sum_{j=0}^{n-1} b_{n-j-1} (J_{j+1}-J_j)
    fractional_derivative = coeff * (W @ dJ)

    # Flux term at t_1,...,t_Nt
    flux_future = flux_all[1:]

    # PDE residual: R = D_t^alpha J - d/dx(J^m J_x)
    residual = fractional_derivative - flux_future

    # Mean-square PDE residual
    loss = torch.mean(residual ** 2)

    return loss


# ---------------------------------------------------------------
# IC / BC loss (Dirichlet-zero at x = -1, 1; IC J(x,0) = 1 - x^2)
# ---------------------------------------------------------------
def loss_ic_bc(model):
    t0 = torch.zeros_like(x)
    J0_pred = model(x, t0)
    J0_true = initial_condition(x)
    loss_ic = nn.MSELoss()(J0_pred, J0_true)

    tb = t.squeeze().view(-1, 1)
    xb_left = X_MIN * torch.ones_like(tb)
    xb_right = X_MAX * torch.ones_like(tb)
    J_left = model(xb_left, tb)
    J_right = model(xb_right, tb)
    loss_bc = nn.MSELoss()(J_left, torch.zeros_like(J_left)) + \
        nn.MSELoss()(J_right, torch.zeros_like(J_right))

    return loss_ic, loss_bc


# ---------------------------------------------------------------
# Evaluation grid for plotting / saving
# ---------------------------------------------------------------
x_eval = torch.linspace(X_MIN, X_MAX, Nx, device=device).view(-1, 1)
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
    print(f"\n====== Training for alpha = {alpha}, m = {m_exponent} (porous-medium, L1 residual) ======\n")

    weights = get_l1_weights(alpha, Nt)
    W = build_l1_matrix(weights, Nt)

    coeff = 1.0 / (math.gamma(2.0 - alpha) * dt ** alpha)

    model = PINN().to(device)
    optimizer = torch.optim.NAdam(model.parameters(), lr=1e-3)

    loss_history = []

    for epoch in range(epochs):
        optimizer.zero_grad()

        loss_res = loss_pde(model, W, coeff, m_exponent)
        loss_ic, loss_bc = loss_ic_bc(model)

        total_loss = loss_res + loss_ic + loss_bc

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        loss_history.append(total_loss.item())

        if epoch % 100 == 0:
            print(
                f"[α={alpha:.2f}, m={m_exponent:.1f}] Epoch {epoch:04d} | Total Loss: {total_loss.item():.3e} | "
                f"Residual: {loss_res.item():.3e} | IC: {loss_ic.item():.3e} | BC: {loss_bc.item():.3e}"
            )

    # -------------------------------------------------------
    # Save loss history
    # -------------------------------------------------------
    tag = f'alpha_{alpha:.2f}_m_{m_exponent:.1f}'
    loss_df = pd.DataFrame({'Epoch': range(epochs), 'Total_Loss': loss_history})
    loss_df.to_excel(f'loss_vs_epoch_{tag}.xlsx', index=False)

    plt.figure(figsize=(8, 4))
    plt.plot(range(epochs), loss_history, label='Total Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Total Loss')
    plt.title(f'Total Loss vs. Epoch (α={alpha}, m={m_exponent})')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(f'loss_vs_epoch_{tag}.png')
    plt.show()

    # -------------------------------------------------------
    # Final-time prediction
    # -------------------------------------------------------
    with torch.no_grad():
        t_final = T * torch.ones_like(x)
        J_pred = model(x, t_final).cpu().numpy()

    plt.figure(figsize=(8, 4))
    plt.plot(x.cpu(), J_pred, label=f'PINN Prediction at t={T}')
    plt.plot(x.cpu(), initial_condition(x).cpu(), '--', label='Initial Condition')
    plt.xlabel('x')
    plt.ylabel('J(x,t)')
    plt.title(f'Fractional Porous-Medium Eq. (α={alpha}, m={m_exponent}) - PINN')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # -------------------------------------------------------
    # 3D surface
    # -------------------------------------------------------
    with torch.no_grad():
        J_flat = model(x_flat, t_flat).cpu().numpy()

    J_surf = J_flat.reshape(Nx, Nt + 1)
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X_np, T_np, J_surf, cmap='viridis', edgecolor='none')
    ax.set_xlabel('x')
    ax.set_ylabel('t')
    ax.set_zlabel('J(x,t)')
    ax.set_title(f'3D Surface Plot (α={alpha}, m={m_exponent}) - PINN')
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
    plt.tight_layout()
    plt.show()

    # -------------------------------------------------------
    # Save CSV
    # -------------------------------------------------------
    df = pd.DataFrame({
        'x': X_eval.reshape(-1).cpu().numpy(),
        't': T_eval.reshape(-1).cpu().numpy(),
        'J_pred': J_flat.reshape(-1)
    })
    pinn_csv = f'pinn_prediction_{tag}.csv'
    df.to_csv(pinn_csv, index=False)
    print(f"Results saved to '{pinn_csv}'")

    # -------------------------------------------------------
    # Direct comparison against an FDM solution, if present
    # -------------------------------------------------------
    fdm_csv = f'fdm_l1_prediction_{tag}.csv'
    if os.path.exists(fdm_csv):
        fdm_df = pd.read_csv(fdm_csv)
        merged = pd.merge(df, fdm_df, on=['x', 't'], how='inner')
        if not merged.empty:
            err = merged['J_pred'] - merged['J_fdm']
            print(f"\nComparison with FDM (L1) solution ('{fdm_csv}'):")
            print(f"  L2 error  = {np.sqrt(np.mean(err ** 2)):.4e}")
            print(f"  Max error = {np.max(np.abs(err)):.4e}")
    else:
        print(
            f"\n(No '{fdm_csv}' found alongside this script - run a matching FDM "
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
    params_filename = f'pinn_parameters_{tag}.xlsx'
    params_df.to_excel(params_filename, index=False)

    print(f"\n[SUCCESS] All weights and biases saved to '{params_filename}'")
    print(f"Total parameters extracted: {len(all_params)}")