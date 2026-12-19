import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

torch.manual_seed(128)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class NeuralNet(nn.Module):
    def __init__(self, input_dimension, output_dimension, n_hidden_layers, neurons,
                 regularization_param, regularization_exp, retrain_seed):
        super(NeuralNet, self).__init__()
        self.input_dimension = input_dimension
        self.output_dimension = output_dimension
        self.neurons = neurons
        self.n_hidden_layers = n_hidden_layers
        self.activation = nn.Tanh()
        self.regularization_param = regularization_param
        self.regularization_exp = regularization_exp

        # Define the layers of the neural network
        self.input_layer = nn.Linear(self.input_dimension, self.neurons)
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(self.neurons, self.neurons) for _ in range(n_hidden_layers - 1)]
        )
        self.output_layer = nn.Linear(self.neurons, self.output_dimension)
        self.retrain_seed = retrain_seed
        self.init_xavier()

    def forward(self, x):
        x = self.activation(self.input_layer(x))
        for k, l in enumerate(self.hidden_layers):
            x = self.activation(l(x))
        return self.output_layer(x)

    def init_xavier(self):
        torch.manual_seed(self.retrain_seed)

        def init_weights(m):
            if type(m) == nn.Linear and m.weight.requires_grad and m.bias.requires_grad:
                g = nn.init.calculate_gain('tanh')
                torch.nn.init.xavier_uniform_(m.weight, gain=g)
                m.bias.data.fill_(0)

        self.apply(init_weights)

    def regularization(self):
        reg_loss = 0
        for name, param in self.named_parameters():
            if 'weight' in name:
                reg_loss = reg_loss + torch.norm(param, self.regularization_exp)
        return self.regularization_param * reg_loss


class Pinns:
    def __init__(self, n_int, n_sb, n_hole):
        self.n_int = n_int
        self.n_sb = n_sb        # Points per outer edge (left, right, top, bottom)
        self.n_hole = n_hole    # Points along circular hole boundary

        # Physical parameters (Consistent N - mm - MPa unit system)
        self.L0 = 50.0          # Plate side length (mm)
        self.R = 5.0            # Hole radius (mm)
        self.xc, self.yc = 25.0, 25.0
        self.E = 200000.0       # Young's modulus (MPa)
        self.nu = 0.3           # Poisson's ratio
        self.sigma0 = 50.0      # Remote tensile stress (MPa)
        self.u0 = (self.sigma0 * self.L0) / self.E  # Characteristic displacement = 0.0125 mm

        # Dimensionless domain [0, 1] x [0, 1]
        self.domain_extrema = torch.tensor([[0.0, 1.0], [0.0, 1.0]], device=device)
        self.r_hat = self.R / self.L0
        self.xc_hat = self.xc / self.L0
        self.yc_hat = self.yc / self.L0

        self.space_dimensions = 2
        self.lamda_u = 15.0     # Boundary loss weight

        # Network: (x_hat, y_hat) -> (u_x_hat, u_y_hat, s_xx_hat, s_yy_hat, s_xy_hat)
        self.approximate_solution = NeuralNet(
            input_dimension=2,
            output_dimension=5,
            n_hidden_layers=5,
            neurons=64,
            regularization_param=0.,
            regularization_exp=2.,
            retrain_seed=42
        ).to(device)

        self.soboleng = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=42)
        self.training_set_sb, self.training_set_hole, self.training_set_int = self.assemble_datasets()

    def convert(self, tens):
        tens = tens.to(device)
        return tens * (self.domain_extrema[:, 1] - self.domain_extrema[:, 0]) + self.domain_extrema[:, 0]

    def exact_kirsch_stress(self, inputs_hat):
        """Kirsch infinite-plate analytical stress solution (in MPa) for reference comparison."""
        x = inputs_hat[:, 0] * self.L0 - self.xc
        y = inputs_hat[:, 1] * self.L0 - self.yc
        r = torch.sqrt(x**2 + y**2).clamp(min=self.R)
        theta = torch.atan2(y, x)
        a2_r2 = (self.R / r) ** 2
        a4_r4 = a2_r2 ** 2

        s_xx = self.sigma0 * (1.0 - a2_r2 * (1.5 * torch.cos(2 * theta) + torch.cos(4 * theta))
                              + 1.5 * a4_r4 * torch.cos(4 * theta))
        s_yy = self.sigma0 * (-a2_r2 * (0.5 * torch.cos(2 * theta) - torch.cos(4 * theta))
                              - 1.5 * a4_r4 * torch.cos(4 * theta))
        s_xy = self.sigma0 * (-a2_r2 * (0.5 * torch.sin(2 * theta) + torch.sin(4 * theta))
                              + 1.5 * a4_r4 * torch.sin(4 * theta))
        von_mises = torch.sqrt(s_xx**2 - s_xx * s_yy + s_yy**2 + 3.0 * s_xy**2)
        return s_xx, s_yy, s_xy, von_mises

    def add_spatial_boundary_points(self):
        """Outer edges: Left (0), Right (1), Bottom (2), Top (3), plus Pin at (0, 0.5)."""
        s = self.soboleng.draw(self.n_sb).to(device)[:, 0]

        left = torch.stack([torch.zeros_like(s), s, torch.zeros_like(s)], dim=1)
        right = torch.stack([torch.ones_like(s), s, torch.ones_like(s)], dim=1)
        bottom = torch.stack([s, torch.zeros_like(s), torch.full_like(s, 2.0)], dim=1)
        top = torch.stack([s, torch.ones_like(s), torch.full_like(s, 3.0)], dim=1)
        pin = torch.tensor([[0.0, 0.5, 4.0]], device=device)

        all_sb = torch.cat([left, right, bottom, top, pin], dim=0)
        return all_sb[:, :2], all_sb[:, 2:3]

    def add_hole_boundary_points(self):
        """Circular hole boundary points + outward unit normal vectors (pointing into hole)."""
        theta = torch.linspace(0, 2 * np.pi, self.n_hole + 1, device=device)[:-1]
        x_h = self.xc_hat + self.r_hat * torch.cos(theta)
        y_h = self.yc_hat + self.r_hat * torch.sin(theta)
        nx = -torch.cos(theta)
        ny = -torch.sin(theta)
        pts = torch.stack([x_h, y_h], dim=1)
        normals = torch.stack([nx, ny], dim=1)
        return pts, normals

    def add_interior_points(self):
        """50% uniform across plate + 50% concentrated in high-gradient ring around hole."""
        n_uni = self.n_int // 2
        n_ring = self.n_int - n_uni

        # 1. Uniform plate points (excluding hole)
        collected = []
        while sum(c.shape[0] for c in collected) < n_uni:
            cand = self.convert(self.soboleng.draw(n_uni * 2))
            dist = torch.sqrt((cand[:, 0] - self.xc_hat)**2 + (cand[:, 1] - self.yc_hat)**2)
            collected.append(cand[dist > self.r_hat])
        pts_uni = torch.cat(collected, dim=0)[:n_uni]

        # 2. Concentrated ring around hole: r in [r_hat, 2.5 * r_hat]
        sobol_ring = self.soboleng.draw(n_ring).to(device)
        r = self.r_hat + (1.5 * self.r_hat) * (sobol_ring[:, 0] ** 1.5)
        theta = 2.0 * np.pi * sobol_ring[:, 1]
        x_ring = self.xc_hat + r * torch.cos(theta)
        y_ring = self.yc_hat + r * torch.sin(theta)
        pts_ring = torch.stack([x_ring, y_ring], dim=1)

        input_int = torch.cat([pts_uni, pts_ring], dim=0)
        output_int = torch.zeros((self.n_int, 1), device=device)
        return input_int, output_int

    def assemble_datasets(self):
        input_sb, flag_sb = self.add_spatial_boundary_points()
        input_hole, normals_hole = self.add_hole_boundary_points()
        input_int, output_int = self.add_interior_points()

        training_set_sb = DataLoader(
            torch.utils.data.TensorDataset(input_sb, flag_sb),
            batch_size=input_sb.shape[0], shuffle=False
        )
        training_set_hole = DataLoader(
            torch.utils.data.TensorDataset(input_hole, normals_hole),
            batch_size=input_hole.shape[0], shuffle=False
        )
        training_set_int = DataLoader(
            torch.utils.data.TensorDataset(input_int, output_int),
            batch_size=input_int.shape[0], shuffle=False
        )
        return training_set_sb, training_set_hole, training_set_int

    def compute_pde_residual(self, input_int):
        """Computes the 5 non-dimensionalized plane-stress PDE residuals."""
        input_int.requires_grad_(True)
        out = self.approximate_solution(input_int)
        ux, uy, sxx, syy, sxy = out[:, 0], out[:, 1], out[:, 2], out[:, 3], out[:, 4]

        grad_ux = torch.autograd.grad(ux.sum(), input_int, create_graph=True)[0]
        grad_uy = torch.autograd.grad(uy.sum(), input_int, create_graph=True)[0]
        grad_sxx = torch.autograd.grad(sxx.sum(), input_int, create_graph=True)[0]
        grad_syy = torch.autograd.grad(syy.sum(), input_int, create_graph=True)[0]
        grad_sxy = torch.autograd.grad(sxy.sum(), input_int, create_graph=True)[0]

        dux_dx, dux_dy = grad_ux[:, 0], grad_ux[:, 1]
        duy_dx, duy_dy = grad_uy[:, 0], grad_uy[:, 1]
        dsxx_dx = grad_sxx[:, 0]
        dsyy_dy = grad_syy[:, 1]
        dsxy_dx, dsxy_dy = grad_sxy[:, 0], grad_sxy[:, 1]

        # 1. Equilibrium equations: div(T) = 0
        r_eq_x = dsxx_dx + dsxy_dy
        r_eq_y = dsxy_dx + dsyy_dy

        # 2. Plane-stress constitutive equations: T - E : eps = 0
        c1 = 1.0 / (1.0 - self.nu**2)
        c2 = 1.0 / (2.0 * (1.0 + self.nu))
        r_const_xx = sxx - c1 * (dux_dx + self.nu * duy_dy)
        r_const_yy = syy - c1 * (duy_dy + self.nu * dux_dx)
        r_const_xy = sxy - c2 * (dux_dy + duy_dx)

        return r_eq_x, r_eq_y, r_const_xx, r_const_yy, r_const_xy

    def compute_loss(self, inp_sb, flag_sb, inp_hole, normals_hole, inp_int, verbose=True):
        # Interior PDE losses (5 terms)
        r_eq_x, r_eq_y, r_c_xx, r_c_yy, r_c_xy = self.compute_pde_residual(inp_int)

        loss_eq = torch.mean(r_eq_x**2) + torch.mean(r_eq_y**2)
        loss_const = torch.mean(r_c_xx**2) + torch.mean(r_c_yy**2) + torch.mean(r_c_xy**2)

        # Outer boundary losses
        pred_sb = self.approximate_solution(inp_sb)
        flags = flag_sb.squeeze(-1)

        m_left = (flags == 0)
        m_right = (flags == 1)
        m_bot = (flags == 2)
        m_top = (flags == 3)
        m_pin = (flags == 4)

        loss_left = torch.mean(pred_sb[m_left, 0]**2) + torch.mean(pred_sb[m_left, 4]**2)
        loss_right = torch.mean((pred_sb[m_right, 2] - 1.0)**2) + torch.mean(pred_sb[m_right, 4]**2)
        loss_bot = torch.mean(pred_sb[m_bot, 3]**2) + torch.mean(pred_sb[m_bot, 4]**2)
        loss_top = torch.mean(pred_sb[m_top, 3]**2) + torch.mean(pred_sb[m_top, 4]**2)
        loss_pin = torch.mean(pred_sb[m_pin, 1]**2)

        # Circular Hole boundary: traction-free T * n = 0
        pred_hole = self.approximate_solution(inp_hole)
        sxx_h, syy_h, sxy_h = pred_hole[:, 2], pred_hole[:, 3], pred_hole[:, 4]
        nx, ny = normals_hole[:, 0], normals_hole[:, 1]
        tx = sxx_h * nx + sxy_h * ny
        ty = sxy_h * nx + syy_h * ny
        loss_hole = torch.mean(tx**2) + torch.mean(ty**2)

        loss_bc = loss_left + loss_right + loss_bot + loss_top + loss_pin + loss_hole
        total_raw = self.lamda_u * loss_bc + 2.0 * loss_eq + 4.0 * loss_const
        loss = torch.log10(total_raw)

        if verbose:
            print(f"Total log10 Loss: {loss.item():.4f} | BC Loss: {loss_bc.item():.6f} "
                  f"| Eq Loss: {loss_eq.item():.6f} | Const Loss: {loss_const.item():.6f}")
        return loss

    def fit(self, num_epochs, optimizer, verbose=True):
        history = []
        for epoch in range(num_epochs):
            if verbose:
                print('#####################', epoch, '####################')
            for ((inp_sb, flag_sb), (inp_hole, norm_hole), (inp_int, _)) in zip(
                self.training_set_sb, self.training_set_hole, self.training_set_int
            ):
                def closure():
                    optimizer.zero_grad()
                    should_print = verbose and (len(history) % 250 == 0)
                    loss = self.compute_loss(inp_sb, flag_sb, inp_hole, norm_hole, inp_int, verbose=should_print)
                    loss.backward()
                    history.append(loss.item())
                    return loss

                optimizer.step(closure=closure)
        print('Final log10 Loss:', history[-1])
        return history

    def plotting(self):
        cand = self.convert(self.soboleng.draw(30000))
        dist = torch.sqrt((cand[:, 0] - self.xc_hat)**2 + (cand[:, 1] - self.yc_hat)**2)
        inputs = cand[dist >= self.r_hat]

        with torch.no_grad():
            out = self.approximate_solution(inputs)
            s_xx = out[:, 2] * self.sigma0
            s_yy = out[:, 3] * self.sigma0
            s_xy = out[:, 4] * self.sigma0
            vm_pinn = torch.sqrt(s_xx**2 - s_xx * s_yy + s_yy**2 + 3.0 * s_xy**2)
            _, _, _, vm_kirsch = self.exact_kirsch_stress(inputs)
            print(f"s_xx range: [{s_xx.min().item():.1f}, {s_xx.max().item():.1f}] MPa")
            print(f"s_yy range: [{s_yy.min().item():.1f}, {s_yy.max().item():.1f}] MPa")
            print(f"s_xy range: [{s_xy.min().item():.1f}, {s_xy.max().item():.1f}] MPa")

        x_mm = (inputs[:, 0] * self.L0).cpu().numpy()
        y_mm = (inputs[:, 1] * self.L0).cpu().numpy()

        fig, axs = plt.subplots(1, 2, figsize=(15, 6), dpi=150)
        im1 = axs[0].scatter(x_mm, y_mm, c=vm_pinn.cpu().numpy(), s=4, cmap="jet", vmin=0, vmax=160)
        axs[0].set_title(f"PINN von Mises Stress (Peak: {vm_pinn.max().item():.1f} MPa)")
        axs[0].set_xlabel("x (mm)")
        axs[0].set_ylabel("y (mm)")
        axs[0].set_aspect("equal")
        plt.colorbar(im1, ax=axs[0], label="MPa")

        im2 = axs[1].scatter(x_mm, y_mm, c=vm_kirsch.cpu().numpy(), s=4, cmap="jet", vmin=0, vmax=160)
        axs[1].set_title(f"Kirsch Infinite-Plate Ref (Peak: {vm_kirsch.max().item():.1f} MPa)")
        axs[1].set_xlabel("x (mm)")
        axs[1].set_ylabel("y (mm)")
        axs[1].set_aspect("equal")
        plt.colorbar(im2, ax=axs[1], label="MPa")

        plt.tight_layout()
        plt.savefig("pinn_plate_hole_stress_d2.png")
        plt.show()


# --- 1. Initialize & Plot Training Collocation Points ---
n_int = 4096
n_sb = 256
n_hole = 256
pinn = Pinns(n_int, n_sb, n_hole)

inp_sb_, flag_sb_ = pinn.add_spatial_boundary_points()
inp_hole_, _ = pinn.add_hole_boundary_points()
inp_int_, _ = pinn.add_interior_points()

plt.figure(figsize=(7, 7), dpi=150)
plt.scatter(inp_int_[:, 0].cpu() * 50, inp_int_[:, 1].cpu() * 50, s=4, alpha=0.6, label="Interior Points")
plt.scatter(inp_sb_[:, 0].cpu() * 50, inp_sb_[:, 1].cpu() * 50, s=15, label="Outer Boundary Points")
plt.scatter(inp_hole_[:, 0].cpu() * 50, inp_hole_[:, 1].cpu() * 50, s=15, label="Hole Boundary Points")
plt.xlabel("x (mm)")
plt.ylabel("y (mm)")
plt.title("Collocation Points (50x50 mm Plate with R=5 mm Hole)")
plt.axis("equal")
plt.legend(loc="upper right")
plt.savefig("collocation_points_d2.png")

# --- 2. Two-Stage Optimization: Adam Warmup + L-BFGS Refinement ---
optimizer_ADAM = optim.Adam(pinn.approximate_solution.parameters(), lr=1e-3)
hist_adam = pinn.fit(num_epochs=2000, optimizer=optimizer_ADAM, verbose=False)

optimizer_LBFGS = optim.LBFGS(
    pinn.approximate_solution.parameters(),
    lr=0.5,
    max_iter=3000,
    max_eval=3500,
    history_size=150,
    line_search_fn="strong_wolfe",
    tolerance_change=1.0 * np.finfo(float).eps
)
hist_lbfgs = pinn.fit(num_epochs=1, optimizer=optimizer_LBFGS, verbose=True)

hist = hist_adam + hist_lbfgs
plt.figure(dpi=150)
plt.grid(True, which="both", ls=":")
plt.plot(np.arange(1, len(hist) + 1), hist, label="Train log10 Loss")
plt.xscale("log")
plt.xlabel("Iterations")
plt.ylabel("log10(Loss)")
plt.legend()
plt.savefig("loss_history_d2.png")

# --- 3. Plot Stress Field ---
pinn.plotting()
plt.show()