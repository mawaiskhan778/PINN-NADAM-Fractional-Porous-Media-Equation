import math
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D

# ---------------- Device and seed ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

# ---------------- Parameters ----------------
kappa_min = -5.0
kappa_max = 5.0
T = 1.0
Nx = 100
Nt = 100
D = 2.5     
epochs = 20000

dx = (kappa_max - kappa_min) / (Nx - 1)   
dt = T / Nt                                

# ---------------- Grids ----------------
kappa = torch.linspace(kappa_min, kappa_max, Nx, device=device).view(-1, 1)   # (Nx,1)
t_vec = torch.linspace(0, T, Nt + 1, device=device).view(1, -1)               # (1,Nt+1)
KAPPA_grid, T_grid = torch.meshgrid(kappa.squeeze(), t_vec.squeeze(), indexing='ij')

# ---------------- Initial condition ----------------
def initial_condition(k):
    return torch.exp(-k**2)

# ---------------- PINN Definition (soft-constraint: plain network output) ----------------
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 1)
        )

    def forward(self, k, t):
        # Hard-constraint ansatz removed: the network output is now used
        # directly. IC and BC are instead enforced via soft penalty terms
        # in the loss (see loss_ic_fn / loss_bc_fn below).
        J = self.net(torch.cat([k, t], dim=1))
        return J

# ============================================================
# Caputo L1 scheme, adopted EXACTLY from the porous-medium script
# (weights kept unscaled by Gamma(2-alpha); the Gamma(2-alpha) dt^alpha
# factor is applied separately as `coeff` at the call site).
# ============================================================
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

# ============================================================
# Riesz space-fractional derivative
#
# Definition used:
#   R D_{|kappa|}^beta J(kappa) =
#       -1/(2 cos(beta*pi/2)) * [ _{-5}D_kappa^beta J(kappa) + _kappa D_5^beta J(kappa) ]
#
# where the left/right terms are Riemann-Liouville derivatives, approximated
# with the SHIFTED Grunwald-Letnikov (Meerschaert-Tadjeran) scheme, which is
# numerically stable (unlike the unshifted GL approximation of RL derivatives).
#
# Verified limiting case: at beta=2, this reduces to the standard central
# second-difference stencil [1,-2,1]/dx^2 (see verify_beta2_limit below).
# ============================================================

def grunwald_weights(beta, N):
    # g_0 = 1, g_k = g_{k-1} * (1 - (beta+1)/k)
    g = torch.zeros(N, device=device, dtype=torch.float64)
    g[0] = 1.0
    for k in range(1, N):
        g[k] = g[k - 1] * (1.0 - (beta + 1.0) / k)
    return g

def build_riesz_matrix(beta, Nx, dx):
    """
    Builds the dense (Nx, Nx) matrix R_matrix such that
        R D_{|kappa|}^beta J(kappa_i) ~= sum_j R_matrix[i,j] * J(kappa_j)

    Uses shifted Grunwald-Letnikov approximations for the left- and
    right-sided Riemann-Liouville derivatives, combined with the Riesz
    normalization -1/(2 cos(beta*pi/2)).

    Values outside the grid [0, Nx-1] are treated as zero (consistent with
    the homogeneous Dirichlet / decay boundary conditions).
    """
    g = grunwald_weights(beta, Nx + 2)  # enough terms for shifted sums

    L = torch.zeros(Nx, Nx, dtype=torch.float64, device=device)  # left RL deriv
    Rr = torch.zeros(Nx, Nx, dtype=torch.float64, device=device)  # right RL deriv

    for i in range(Nx):
        # Left (shift p=1): sum_{k=0}^{i+1} g_k * J(kappa_{i-k+1})
        for k in range(0, i + 2):
            j = i - k + 1
            if 0 <= j < Nx:
                L[i, j] += g[k]
        # Right (shift q=-1): sum_{k=0}^{Nx-1-i} g_k * J(kappa_{i+k-1})
        # NOTE: upper limit is Nx-i (inclusive), i.e. range(0, Nx-i+1) in Python,
        # so that the sum reaches all the way to the right boundary j=Nx-1.
        for k in range(0, Nx - i + 1):
            j = i + k - 1
            if 0 <= j < Nx:
                Rr[i, j] += g[k]

    L = L / (dx ** beta)
    Rr = Rr / (dx ** beta)

    norm = -1.0 / (2.0 * np.cos(beta * np.pi / 2.0))
    R_matrix = norm * (L + Rr)
    return R_matrix.to(torch.float32)

def verify_beta2_limit(Nx, dx, tol=1e-4):
    """
    Explicit numerical check that the Riesz operator reduces to the
    standard second central difference at beta=2. Raises if the check fails.
    """
    R_beta2 = build_riesz_matrix(2.0, Nx, dx).cpu().numpy()

    ref = np.zeros((Nx, Nx))
    for i in range(1, Nx - 1):
        ref[i, i - 1] = 1.0 / dx**2
        ref[i, i] = -2.0 / dx**2
        ref[i, i + 1] = 1.0 / dx**2

    # Compare only interior rows (boundary rows are not used in the residual anyway)
    diff = np.abs(R_beta2[1:-1, :] - ref[1:-1, :])
    max_err = diff.max()
    print(f"[beta=2 verification] max abs error vs standard 2nd-difference stencil: {max_err:.3e}")
    if max_err > tol:
        raise AssertionError(
            f"Riesz operator does NOT match the classical second derivative at beta=2 "
            f"(max error {max_err:.3e} > tol {tol:.1e})"
        )
    print("[beta=2 verification] PASSED.")

# Run the beta=2 verification once at import time, before any training.
verify_beta2_limit(Nx, dx)

# ============================================================
# Loss function: PDE residual, using the L1 Caputo scheme above
# for the time-fractional term and the Riesz operator for the
# space-fractional term.
# ============================================================
def loss_pde_fn(model, W, coeff, riesz_matrix, D):
    # 1. Evaluate network on the full (Nt+1) x Nx grid
    t_rep = t_vec.squeeze().view(-1, 1, 1).expand(Nt + 1, Nx, 1).reshape(-1, 1)
    k_rep = kappa.view(1, Nx, 1).expand(Nt + 1, Nx, 1).reshape(-1, 1)
    J_hist_full = model(k_rep, t_rep).view(Nt + 1, Nx)   # (Nt+1, Nx)

    # 2. L1 Caputo time-fractional derivative at every time level n = 1..Nt
    #    D_t^alpha J(t_n) = coeff * sum_{j=0}^{n-1} b_{n-j-1} (J_{j+1}-J_j)
    dJ = J_hist_full[1:] - J_hist_full[:-1]        # (Nt, Nx), time increments
    fractional_derivative = coeff * (W @ dJ)        # (Nt, Nx)

    # 3. Riesz space-fractional derivative at every time level (including n=0,
    #    but we only need n=1..Nt for the residual)
    riesz_space_full = J_hist_full @ riesz_matrix.T   # (Nt+1, Nx)
    riesz_space = riesz_space_full[1:Nt + 1, :]        # (Nt, Nx), n = 1..Nt

    # 4. PDE residual at interior spatial points only, for all time levels
    residual = fractional_derivative[:, 1:-1] - D * riesz_space[:, 1:-1]
    return torch.mean(residual**2)

# ============================================================
# Initial condition loss: J(kappa, t=0) should match exp(-kappa^2)
# over the spatial grid.
# ============================================================
def loss_ic_fn(model):
    t0 = torch.zeros_like(kappa)
    J_ic_pred = model(kappa, t0)
    J_ic_true = initial_condition(kappa)
    return torch.mean((J_ic_pred - J_ic_true) ** 2)

# ============================================================
# Boundary condition loss: homogeneous Dirichlet / decay BC at
# kappa = kappa_min and kappa = kappa_max, for all time levels
# (explicit assumption, consistent with the zero-padding used
# outside the grid in the Riesz operator construction).
# ============================================================
def loss_bc_fn(model):
    t_rep = t_vec.view(-1, 1)   # (Nt+1, 1)
    k_min_rep = kappa_min * torch.ones_like(t_rep)
    k_max_rep = kappa_max * torch.ones_like(t_rep)

    J_bc_min = model(k_min_rep, t_rep)
    J_bc_max = model(k_max_rep, t_rep)

    bc_target = torch.zeros_like(J_bc_min)
    loss_min = torch.mean((J_bc_min - bc_target) ** 2)
    loss_max = torch.mean((J_bc_max - bc_target) ** 2)
    return loss_min + loss_max

# ---------------- Evaluation grid (for plotting / saving) ----------------
kappa_eval = torch.linspace(kappa_min, kappa_max, Nx, device=device).view(-1, 1)
t_eval = torch.linspace(0, T, Nt + 1, device=device).view(1, -1)
KAPPA_eval, T_eval = torch.meshgrid(kappa_eval.squeeze(), t_eval.squeeze(), indexing='ij')
k_flat = KAPPA_eval.reshape(-1, 1)
t_flat = T_eval.reshape(-1, 1)
KAPPA_np = KAPPA_eval.cpu().numpy()
T_np = T_eval.cpu().numpy()

# ============================================================
# Alpha / Beta study: easily extend these lists for further studies
# ============================================================
alpha_beta_list = [(0.9, 1.8)]

for alpha, beta in alpha_beta_list:
    print(f"\n====== Training for alpha = {alpha}, beta = {beta}, D = {D} ======\n")

    model = PINN().to(device)
    optimizer = torch.optim.NAdam(model.parameters(), lr=1e-3)

    # L1 Caputo scheme setup (exactly as in the porous-medium script)
    weights = get_l1_weights(alpha, Nt)
    W = build_l1_matrix(weights, Nt)
    coeff = 1.0 / (math.gamma(2.0 - alpha) * dt ** alpha)

    riesz_matrix = build_riesz_matrix(beta, Nx, dx)          # (Nx, Nx), rebuilt per beta

    loss_history = []

    for epoch in range(epochs):
        optimizer.zero_grad()
        loss_pde = loss_pde_fn(model, W, coeff, riesz_matrix, D)
        loss_ic = loss_ic_fn(model)
        loss_bc = loss_bc_fn(model)
        total_loss = loss_pde + loss_ic + loss_bc
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        loss_history.append(total_loss.item())

        if epoch % 100 == 0:
            print(f"[α={alpha:.2f}, β={beta:.2f}] Epoch {epoch:04d} | "
                  f"Total Loss (PDE+IC+BC): {total_loss.item():.3e} "
                  f"(PDE: {loss_pde.item():.3e}, IC: {loss_ic.item():.3e}, BC: {loss_bc.item():.3e})")

    # ---------------- Save loss history to Excel ----------------
    loss_df = pd.DataFrame({'Epoch': range(epochs), 'Total_Loss': loss_history})
    excel_filename = f'loss_vs_epoch_alpha_{alpha:.2f}_beta_{beta:.2f}.xlsx'
    loss_df.to_excel(excel_filename, index=False)
    print(f"Loss history saved to '{excel_filename}'")

    # ---------------- Plot loss vs epoch ----------------
    plt.figure(figsize=(8, 4))
    plt.plot(range(epochs), loss_history, label='Total Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Total Loss')
    plt.title(f'Total Loss vs. Epoch for α={alpha}, β={beta}')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    plt.tight_layout()
    loss_plot_filename = f'loss_vs_epoch_alpha_{alpha:.2f}_beta_{beta:.2f}.png'
    plt.savefig(loss_plot_filename)
    plt.close()
    print(f"Loss plot saved to '{loss_plot_filename}'")

    # ---------------- Final-time prediction ----------------
    with torch.no_grad():
        t_final = T * torch.ones_like(kappa_eval)
        J_pred_final = model(kappa_eval, t_final).cpu().numpy()

    plt.figure(figsize=(8, 4))
    plt.plot(kappa_eval.cpu(), J_pred_final, label=f'PINN Prediction at t={T}')
    plt.plot(kappa_eval.cpu(), initial_condition(kappa_eval).cpu(), '--', label='Initial Condition e^(-κ²)')
    plt.xlabel('κ')
    plt.ylabel('J(κ,t)')
    plt.title(f'Fractional Diffusion Equation (α={alpha}, β={beta})')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    final_plot_filename = f'final_time_prediction_alpha_{alpha:.2f}_beta_{beta:.2f}.png'
    plt.savefig(final_plot_filename)
    plt.close()
    print(f"Final-time plot saved to '{final_plot_filename}'")

    # ---------------- 3D surface plot ----------------
    with torch.no_grad():
        J_flat = model(k_flat, t_flat).cpu().numpy()

    U = J_flat.reshape(Nx, Nt + 1)
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(KAPPA_np, T_np, U, cmap='viridis', edgecolor='none')
    ax.set_xlabel('κ')
    ax.set_ylabel('t')
    ax.set_zlabel('J(κ,t)')
    ax.set_title(f'3D Surface Plot for α={alpha}, β={beta}')
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
    plt.tight_layout()
    surface_filename = f'surface_alpha_{alpha:.2f}_beta_{beta:.2f}.png'
    plt.savefig(surface_filename)
    plt.close()
    print(f"3D surface plot saved to '{surface_filename}'")

    # ---------------- Save CSV ----------------
    # Column kept as 'x' for compatibility with existing MATLAB/post-processing
    # scripts, even though the physical variable is kappa.
    df = pd.DataFrame({
        'x': KAPPA_eval.reshape(-1).cpu().numpy(),
        't': T_eval.reshape(-1).cpu().numpy(),
        'J_pred': J_flat.reshape(-1)
    })
    csv_filename = f'pinn_prediction_alpha_{alpha:.2f}_beta_{beta:.2f}.csv'
    df.to_csv(csv_filename, index=False)
    print(f"Results saved to '{csv_filename}'")

    # ---------------- Weights and biases ----------------
    all_params = []
    for name, param in model.net.named_parameters():
        shape = param.shape
        flat_params = param.detach().cpu().numpy().flatten()

        for i, val in enumerate(flat_params):
            param_type = 'Weight' if 'weight' in name else 'Bias'
            if param_type == 'Weight':
                in_features = shape[1]
                neuron_index = i // in_features
            else:
                neuron_index = i

            all_params.append({
                'Layer_Name': name,
                'Parameter_Type': param_type,
                'Neuron_Index': neuron_index,
                'Flat_Index': i,
                'Value': val
            })

    params_df = pd.DataFrame(all_params)
    params_filename = f'pinn_parameters_alpha_{alpha:.2f}_beta_{beta:.2f}.xlsx'
    params_df.to_excel(params_filename, index=False)

    print(f"\n[SUCCESS] All weights and biases saved to '{params_filename}'")
    print(f"Total parameters extracted: {len(all_params)}")