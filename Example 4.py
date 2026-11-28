import math, time
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ---------------- Device and seed ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(3)
# torch.set_num_threads(2)     # CPU only: set to your physical core count

# ---------------- Parameters ----------------
alpha_list = [0.7]
L = 1.0
T = 1.0
Nx = Ny = Nt = 100
dt = T / Nt
epochs = 10000

lambda_ic = 10.0
lambda_bc = 10.0

n_batch = 1024     # interior grid nodes sampled per epoch
n_sub   = 16       # time levels (of Nt) where autograd derivatives are enforced per epoch

# ---------------- Grids ----------------
x = torch.linspace(0, L, Nx, device=device).view(-1, 1)
y = torch.linspace(0, L, Ny, device=device).view(-1, 1)
t = torch.linspace(0, T, Nt + 1, device=device).view(-1, 1)

# ---------------- Initial condition ----------------
def initial_condition(x, y):
    return torch.sin(torch.pi * x) * torch.sin(torch.pi * y)

# ---------------- Diffusion coefficient and its gradient ----------------
def D_coef(x, y):
    return 1.0 + 0.5 * torch.sin(torch.pi * x) * torch.sin(torch.pi * y)

def grad_D(x, y):
    D_x = 0.5 * torch.pi * torch.cos(torch.pi * x) * torch.sin(torch.pi * y)
    D_y = 0.5 * torch.pi * torch.sin(torch.pi * x) * torch.cos(torch.pi * y)
    return D_x, D_y

# ---------------- PINN (soft constraints, plain output) ----------------
class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
             nn.Linear(3, 64),   
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x, y, t):
        return self.net(torch.cat([x, y, t], dim=1))

# ---------------- Caputo L1 weights / matrix (vectorized) ----------------
def get_l1_weights(alpha, Nt):
    k = torch.arange(0, Nt, device=device, dtype=torch.float32)
    return (k + 1.0) ** (1.0 - alpha) - k ** (1.0 - alpha)      # b_k, k = 0..Nt-1

def build_l1_matrix(weights, Nt):
    # W[n-1, j] = b_{n-j-1} for j <= n-1, else 0
    r = torch.arange(Nt, device=device).view(-1, 1)
    j = torch.arange(Nt, device=device).view(1, -1)
    k = r - j
    return torch.where(k >= 0, weights[k.clamp(min=0)], torch.zeros((), device=device))

# ============================================================
# Interior spatial nodes (fixed pool; minibatches drawn from it)
# ============================================================
X_int, Y_int = torch.meshgrid(x[1:-1].squeeze(), y[1:-1].squeeze(), indexing='ij')
X_int_flat = X_int.reshape(-1, 1)
Y_int_flat = Y_int.reshape(-1, 1)
n_int = X_int_flat.shape[0]

# ============================================================
# IC points: full (x,y) grid at t = 0 (cheap, no derivatives)
# ============================================================
X_full, Y_full = torch.meshgrid(x.squeeze(), y.squeeze(), indexing='ij')
X_ic = X_full.reshape(-1, 1)
Y_ic = Y_full.reshape(-1, 1)
T_ic = torch.zeros_like(X_ic)
U_ic_target = initial_condition(X_ic, Y_ic)

# ============================================================
# BC points: all four edges, all time levels (cheap, no derivatives)
# ============================================================
x_full, y_full, t_full = x.squeeze(), y.squeeze(), t.squeeze()
Y_edge, T_edge = torch.meshgrid(y_full, t_full, indexing='ij')
X_edge, T_edge2 = torch.meshgrid(x_full, t_full, indexing='ij')

X_bc = torch.cat([torch.zeros_like(Y_edge).reshape(-1, 1),
                  torch.full_like(Y_edge, L).reshape(-1, 1),
                  X_edge.reshape(-1, 1),
                  X_edge.reshape(-1, 1)], dim=0)
Y_bc = torch.cat([Y_edge.reshape(-1, 1),
                  Y_edge.reshape(-1, 1),
                  torch.zeros_like(X_edge).reshape(-1, 1),
                  torch.full_like(X_edge, L).reshape(-1, 1)], dim=0)
T_bc = torch.cat([T_edge.reshape(-1, 1),
                  T_edge.reshape(-1, 1),
                  T_edge2.reshape(-1, 1),
                  T_edge2.reshape(-1, 1)], dim=0)

# ============================================================
# Losses
# ============================================================
def loss_pde(model, W, coeff):
    sel = torch.randint(0, n_int, (n_batch,), device=device)
    xs, ys = X_int_flat[sel], Y_int_flat[sel]                          # (B,1)

    # (a) cheap pass: all time levels, NO derivatives -> Caputo L1
    t_rep = t.view(-1, 1, 1).expand(Nt + 1, n_batch, 1).reshape(-1, 1)
    x_rep = xs.view(1, n_batch, 1).expand(Nt + 1, n_batch, 1).reshape(-1, 1)
    y_rep = ys.view(1, n_batch, 1).expand(Nt + 1, n_batch, 1).reshape(-1, 1)
    u_hist = model(x_rep, y_rep, t_rep).view(Nt + 1, n_batch)
    du = u_hist[1:] - u_hist[:-1]                                       # (Nt, B)

    lev = torch.randperm(Nt, device=device)[:n_sub]                     # row index -> level lev+1
    frac_time = coeff * (W[lev] @ du)                                   # (n_sub, B)

    # (b) autograd pass only at those levels
    t_b = t[lev + 1, 0].view(-1, 1, 1).expand(n_sub, n_batch, 1).reshape(-1, 1)
    x_b = xs.view(1, n_batch, 1).expand(n_sub, n_batch, 1).reshape(-1, 1).clone().requires_grad_(True)
    y_b = ys.view(1, n_batch, 1).expand(n_sub, n_batch, 1).reshape(-1, 1).clone().requires_grad_(True)

    u = model(x_b, y_b, t_b)
    ones = torch.ones_like(u)
    u_x = torch.autograd.grad(u, x_b, ones, create_graph=True)[0]
    u_y = torch.autograd.grad(u, y_b, ones, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x_b, torch.ones_like(u_x), create_graph=True)[0]
    u_yy = torch.autograd.grad(u_y, y_b, torch.ones_like(u_y), create_graph=True)[0]

    Dc = D_coef(x_b, y_b)
    Dx, Dy = grad_D(x_b, y_b)
    spatial = (Dc * (u_xx + u_yy) + Dx * u_x + Dy * u_y).view(n_sub, n_batch)

    return torch.mean((frac_time - spatial) ** 2)

def loss_ic(model):
    return torch.mean((model(X_ic, Y_ic, T_ic) - U_ic_target) ** 2)

def loss_bc(model):
    return torch.mean(model(X_bc, Y_bc, T_bc) ** 2)

# ============================================================
# Fast batched evaluation on the full (x, y, t) grid
# ============================================================
@torch.no_grad()
def evaluate_full(model, chunk=200_000):
    Xg, Yg, Tg = torch.meshgrid(x.squeeze(), y.squeeze(), t.squeeze(), indexing='ij')
    pts = torch.stack([Xg.reshape(-1), Yg.reshape(-1), Tg.reshape(-1)], dim=1)
    out = [model(p[:, 0:1], p[:, 1:2], p[:, 2:3]) for p in pts.split(chunk)]
    return (torch.cat(out).reshape(Nx, Ny, Nt + 1).cpu().numpy(),
            Xg.cpu().numpy(), Yg.cpu().numpy(), Tg.cpu().numpy())

X_np, Y_np = X_full.cpu().numpy(), Y_full.cpu().numpy()

loss_history_all = {a: [] for a in alpha_list}
loss_components_all = {a: {'pde': [], 'ic': [], 'bc': []} for a in alpha_list}

# =========================================================
# MAIN TRAINING LOOP
# =========================================================
for alpha in alpha_list:
    print(f"\n====== Training for alpha = {alpha} ======\n")
    model = PINN().to(device)
    optimizer = torch.optim.NAdam(model.parameters(), lr=1e-3)

    weights = get_l1_weights(alpha, Nt)
    W = build_l1_matrix(weights, Nt)
    coeff = 1.0 / (math.gamma(2.0 - alpha) * dt ** alpha)

    hist = []
    t_start = time.time()

    for epoch in range(epochs):
        optimizer.zero_grad()

        l_pde = loss_pde(model, W, coeff)
        l_ic = loss_ic(model)
        l_bc = loss_bc(model)

        total_loss = l_pde + lambda_ic * l_ic + lambda_bc * l_bc
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        hist.append(torch.stack([total_loss.detach(), l_pde.detach(),
                                 l_ic.detach(), l_bc.detach()]))

        if epoch == 19:
            if device.type == "cuda":
                torch.cuda.synchronize()
            per = (time.time() - t_start) / 20
            print(f"~{per:.3f} s/epoch -> estimated total {per * epochs / 60:.1f} min")
        if epoch % 100 == 0:
            tl, pl, il, bl = hist[-1].tolist()
            print(f"[α={alpha:.2f}] Epoch {epoch:04d} | Total: {tl:.3e} | "
                  f"PDE: {pl:.3e} | IC: {il:.3e} | BC: {bl:.3e}")

    print(f"Training time: {(time.time() - t_start) / 60:.1f} min")

    hist = torch.stack(hist).cpu().numpy()
    loss_history, pde_hist, ic_hist, bc_hist = (hist[:, 0].tolist(), hist[:, 1].tolist(),
                                                hist[:, 2].tolist(), hist[:, 3].tolist())
    loss_history_all[alpha] = loss_history
    loss_components_all[alpha] = {'pde': pde_hist, 'ic': ic_hist, 'bc': bc_hist}

    # ── Save loss history CSV ─────────────────────────────
    loss_df = pd.DataFrame({'Epoch': np.arange(epochs), 'Total_Loss': loss_history,
                            'PDE_Loss': pde_hist, 'IC_Loss': ic_hist, 'BC_Loss': bc_hist})
    loss_filename = f'loss_history_alpha_{alpha:.2f}.csv'
    loss_df.to_csv(loss_filename, index=False)
    print(f"Loss history saved to '{loss_filename}'")

    torch.save(model.state_dict(), f'pinn_model_alpha_{alpha:.2f}.pt')

    # ── One batched evaluation on the full grid ───────────
    model.eval()
    t_eval0 = time.time()
    u_all, Xg_np, Yg_np, Tg_np = evaluate_full(model)             # (Nx, Ny, Nt+1)
    print(f"Evaluated {u_all.size:,} points in {time.time() - t_eval0:.2f} s")

    # ── 3D Surface Plots (sliced from u_all) ──────────────
    for t_val in [0.0, 0.5, 1.0]:
        u_pred = u_all[:, :, int(round(t_val / dt))]
        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111, projection='3d')
        surf = ax.plot_surface(X_np, Y_np, u_pred, cmap='viridis', edgecolor='none')
        ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('u(x, y, t)')
        ax.set_title(f'Solution u(x, y, t) at t = {t_val:.1f}, α = {alpha} (soft constraints)')
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
        plt.tight_layout()
        plt.savefig(f'solution_t_{t_val:.1f}_alpha_{alpha:.2f}.png', dpi=300)
        plt.close()

    # ── Save prediction (CSV: ~1M rows is too slow/large for Excel) ──
    df = pd.DataFrame({'x': Xg_np.reshape(-1), 'y': Yg_np.reshape(-1),
                       't': Tg_np.reshape(-1), 'u_pred': u_all.reshape(-1)})
    pred_filename = f'pinn_prediction_alpha_{alpha:.2f}_all_t.csv'
    df.to_csv(pred_filename, index=False)
    print(f"Prediction results (all t) saved to '{pred_filename}'")

    # ── Sanity check: IC / BC satisfaction ────────────────
    with torch.no_grad():
        ic_err = torch.mean((model(X_ic, Y_ic, T_ic) - U_ic_target) ** 2).item()
        bc_err = torch.mean(model(X_bc, Y_bc, T_bc) ** 2).item()
    print(f"[α={alpha:.2f}] Final IC MSE: {ic_err:.3e} | Final BC MSE: {bc_err:.3e}")

    # ── Save weights and biases (vectorized table build) ──
    frames = []
    for name, param in model.net.named_parameters():
        arr = param.detach().cpu().numpy()
        flat = arr.reshape(-1)
        is_w = 'weight' in name
        idx = np.arange(flat.size)
        neuron = idx // arr.shape[1] if is_w else idx
        frames.append(pd.DataFrame({'Layer_Name': name,
                                    'Parameter_Type': 'Weight' if is_w else 'Bias',
                                    'Neuron_Index': neuron,
                                    'Flat_Index': idx,
                                    'Value': flat.astype(float)}))
    params_df = pd.concat(frames, ignore_index=True)
    params_filename = f'pinn_parameters_alpha_{alpha:.2f}.xlsx'
    params_df.to_excel(params_filename, index=False)
    print(f"\n[SUCCESS] Weights and biases saved to '{params_filename}'")
    print(f"Total parameters extracted: {len(params_df)}")

# =========================================================
# PLOT TOTAL LOSS VS EPOCH
# =========================================================
plt.figure(figsize=(10, 6))
for alpha in alpha_list:
    plt.plot(range(epochs), loss_history_all[alpha], label=f'α = {alpha} (Total)')
plt.xlabel('Epoch'); plt.ylabel('Total Loss')
plt.title('Total Loss vs Epoch'); plt.yscale('log')
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig('total_loss_vs_epoch.png', dpi=300); plt.close()
print("Total loss vs epoch plot saved to 'total_loss_vs_epoch.png'")

# =========================================================
# PLOT LOSS COMPONENTS
# =========================================================
for alpha in alpha_list:
    plt.figure(figsize=(10, 6))
    plt.plot(range(epochs), loss_components_all[alpha]['pde'], label='PDE loss')
    plt.plot(range(epochs), loss_components_all[alpha]['ic'], label='IC loss')
    plt.plot(range(epochs), loss_components_all[alpha]['bc'], label='BC loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss component')
    plt.title(f'Loss components vs Epoch (α = {alpha})'); plt.yscale('log')
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(f'loss_components_alpha_{alpha:.2f}.png', dpi=300); plt.close()
    print(f"Loss components plot saved to 'loss_components_alpha_{alpha:.2f}.png'")