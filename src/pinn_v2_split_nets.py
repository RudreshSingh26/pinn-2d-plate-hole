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

        self.input_layer = nn.Linear(self.input_dimension, self.neurons)
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(self.neurons, self.neurons) for _ in range(n_hidden_layers - 1)]
        )
        self.output_layer = nn.Linear(self.neurons, self.output_dimension)
        self.retrain_seed = retrain_seed
        self.init_xavier()

    def forward(self, x):
        x = self.activation(self.input_layer(x))
        for l in self.hidden_layers:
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


class SplitPINNNet(nn.Module):
    """Haghighat et al. (2021): 5 independent sub-networks for (ux, uy, sxx, syy, sxy)."""
    def __init__(self, n_hidden_layers=4, neurons=32, base_seed=42):
        super(SplitPINNNet, self).__init__()
        self.nets = nn.ModuleList([
            NeuralNet(
                input_dimension=2,
                output_dimension=1,
                n_hidden_layers=n_hidden_layers,
                neurons=neurons,
                regularization_param=0.,
                regularization_exp=2.,
                retrain_seed=base_seed + i
            )
            for i in range(5)
        ])

    def forward(self, x):
        return torch.cat([net(x) for net in self.nets], dim=1)


class Pinns:
    def __init__(self, n_int, n_sb, n_hole):
        self.n_int = n_int
        self.n_sb = n_sb
        self.n_hole = n_hole

        # Physical parameters (Consistent N - mm - MPa unit system)
        self.L0 = 50.0
        self.R = 5.0
        self.xc, self.yc = 25.0, 25.0
        self.E = 200000.0
        self.nu = 0.3
        self.sigma0 = 50.0
        self.u0 = (self.sigma0 * self.L0) / self.E

        # Dimensionless domain [0, 1] x [0, 1]
        self.domain_extrema = torch.tensor([[0.0, 1.0], [0.0, 1.0]], device=device)
        self.r_hat = self.R / self.L0
        self.xc_hat = self.xc / self.L0
        self.yc_hat = self.yc / self.L0

        self.lamda_u = 15.0  # Fixed BC weight (same as v0 baseline)

        # 5 independent sub-networks: (x_hat, y_hat) -> (u_x, u_y, s_xx, s_yy, s_xy)
        self.approximate_solution = SplitPINNNet(
            n_hidden_layers=4,
            neurons=32,
            base_seed=42
        ).to(device)

        self.soboleng = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=42)
        self.training_set_sb, self.training_set_hole, self.training_set_int = self.assemble_datasets()

    def convert(self, tens):
        tens = tens.to(device)
        return tens * (self.domain_extrema[:, 1] - self.domain_extrema[:, 0]) + self.domain_extrema[:, 0]

    def exact_kirsch_stress(self, inputs_hat):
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
        s = self.soboleng.draw(self.n_sb).to(device)[:, 0]
        left = torch.stack([torch.zeros_like(s), s, torch.zeros_like(s)], dim=1)
        right = torch.stack([torch.ones_like(s), s, torch.ones_like(s)], dim=1)
        bottom = torch.stack([s, torch.zeros_like(s), torch.full_like(s, 2.0)], dim=1)
        top = torch.stack([s, torch.ones_like(s), torch.full_like(s, 3.0)], dim=1)
        pin = torch.tensor([[0.0, 0.5, 4.0]], device=device)

        all_sb = torch.cat([left, right, bottom, top, pin], dim=0)
        return all_sb[:, :2], all_sb[:, 2:3]

    def add_hole_boundary_points(self):
        theta = torch.linspace(0, 2 * np.pi, self.n_hole + 1, device=device)[:-1]
        x_h = self.xc_hat + self.r_hat * torch.cos(theta)
        y_h = self.yc_hat + self.r_hat * torch.sin(theta)
        nx = -torch.cos(theta)
        ny = -torch.sin(theta)
        return torch.stack([x_h, y_h], dim=1), torch.stack([nx, ny], dim=1)

    def add_interior_points(self):
        """50% uniform across plate + 50% concentrated in high-gradient ring around hole."""
        n_uni = self.n_int // 2
        n_ring = self.n_int - n_uni

        collected = []
        while sum(c.shape[0] for c in collected) < n_uni:
            cand = self.convert(self.soboleng.draw(n_uni * 2))
            dist = torch.sqrt((cand[:, 0] - self.xc_hat)**2 + (cand[:, 1] - self.yc_hat)**2)
            collected.append(cand[dist > self.r_hat])
        pts_uni = torch.cat(collected, dim=0)[:n_uni]

        sobol_ring = self.soboleng.draw(n_ring).to(device)
        r = self.r_hat + (1.5 * self.r_hat) * (sobol_ring[:, 0] ** 1.5)
        theta = 2.0 * np.pi * sobol_ring[:, 1]
        pts_ring = torch.stack([self.xc_hat + r * torch.cos(theta),
                                self.yc_hat + r * torch.sin(theta)], dim=1)

        input_int = torch.cat([pts_uni, pts_ring], dim=0)
        return input_int, torch.zeros((self.n_int, 1), device=device)

    def assemble_datasets(self):
        input_sb, flag_sb = self.add_spatial_boundary_points()
        input_hole, normals_hole = self.add_hole_boundary_points()
        input_int, output_int = self.add_interior_points()

        return (
            DataLoader(torch.utils.data.TensorDataset(input_sb, flag_sb),
                       batch_size=input_sb.shape[0], shuffle=False),
            DataLoader(torch.utils.data.TensorDataset(input_hole, normals_hole),
                       batch_size=input_hole.shape[0], shuffle=False),
            DataLoader(torch.utils.data.TensorDataset(input_int, output_int),
                       batch_size=input_int.shape[0], shuffle=False),
        )

    def compute_pde_residual(self, input_int):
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

        r_eq_x = dsxx_dx + dsxy_dy
        r_eq_y = dsxy_dx + dsyy_dy

        c1 = 1.0 / (1.0 - self.nu**2)
        c2 = 1.0 / (2.0 * (1.0 + self.nu))
        r_const_xx = sxx - c1 * (dux_dx + self.nu * duy_dy)
        r_const_yy = syy - c1 * (duy_dy + self.nu * dux_dx)
        r_const_xy = sxy - c2 * (dux_dy + duy_dx)

        return r_eq_x, r_eq_y, r_const_xx, r_const_yy, r_const_xy

    def compute_loss(self, inp_sb, flag_sb, inp_hole, normals_hole, inp_int, verbose=True):
        r_eq_x, r_eq_y, r_c_xx, r_c_yy, r_c_xy = self.compute_pde_residual(inp_int)
        loss_eq = torch.mean(r_eq_x**2) + torch.mean(r_eq_y**2)
        loss_const = torch.mean(r_c_xx**2) + torch.mean(r_c_yy**2) + torch.mean(r_c_xy**2)

        pred_sb = self.approximate_solution(inp_sb)
        flags = flag_sb.squeeze(-1)

        loss_left = torch.mean(pred_sb[flags == 0, 0]**2) + torch.mean(pred_sb[flags == 0, 4]**2)
        loss_right = torch.mean((pred_sb[flags == 1, 2] - 1.0)**2) + torch.mean(pred_sb[flags == 1, 4]**2)
        loss_bot = torch.mean(pred_sb[flags == 2, 3]**2) + torch.mean(pred_sb[flags == 2, 4]**2)
        loss_top = torch.mean(pred_sb[flags == 3, 3]**2) + torch.mean(pred_sb[flags == 3, 4]**2)
        loss_pin = torch.mean(pred_sb[flags == 4, 1]**2)

        pred_hole = self.approximate_solution(inp_hole)
        sxx_h, syy_h, sxy_h = pred_hole[:, 2], pred_hole[:, 3], pred_hole[:, 4]
        nx, ny = normals_hole[:, 0], normals_hole[:, 1]
        loss_hole = (torch.mean((sxx_h * nx + sxy_h * ny)**2) +
                     torch.mean((sxy_h * nx + syy_h * ny)**2))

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
            abs_err = torch.abs(vm_pinn - vm_kirsch)

            print(f"s_xx range: [{s_xx.min().item():.1f}, {s_xx.max().item():.1f}] MPa")
            print(f"s_yy range: [{s_yy.min().item():.1f}, {s_yy.max().item():.1f}] MPa")
            print(f"s_xy range: [{s_xy.min().item():.1f}, {s_xy.max().item():.1f}] MPa")
            print(f"Peak von Mises: {vm_pinn.max().item():.1f} MPa | Max Abs Err: {abs_err.max().item():.1f} MPa")

        x_mm = (inputs[:, 0] * self.L0).cpu().numpy()
        y_mm = (inputs[:, 1] * self.L0).cpu().numpy()

        fig, axs = plt.subplots(1, 3, figsize=(21, 6), dpi=150)
        im1 = axs[0].scatter(x_mm, y_mm, c=vm_pinn.cpu().numpy(), s=4, cmap="jet", vmin=0, vmax=160)
        axs[0].set_title(f"Split-Net PINN von Mises (Peak: {vm_pinn.max().item():.1f} MPa)")
        axs[0].set_aspect("equal")
        plt.colorbar(im1, ax=axs[0], label="MPa")

        im2 = axs[1].scatter(x_mm, y_mm, c=vm_kirsch.cpu().numpy(), s=4, cmap="jet", vmin=0, vmax=160)
        axs[1].set_title(f"Kirsch Ref (Peak: {vm_kirsch.max().item():.1f} MPa)")
        axs[1].set_aspect("equal")
        plt.colorbar(im2, ax=axs[1], label="MPa")

        im3 = axs[2].scatter(x_mm, y_mm, c=abs_err.cpu().numpy(), s=4, cmap="inferno", vmin=0, vmax=60)
        axs[2].set_title(f"Abs Error (Max: {abs_err.max().item():.1f} MPa)")
        axs[2].set_aspect("equal")
        plt.colorbar(im3, ax=axs[2], label="|Error| (MPa)")

        plt.tight_layout()
        plt.savefig("results/figures/pinn_v2_split_nets.png")
        plt.show()


if __name__ == "__main__":
    pinn = Pinns(n_int=4096, n_sb=256, n_hole=256)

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
    plt.plot(np.arange(1, len(hist) + 1), hist, label="v2 Split-Net log10 Loss")
    plt.xscale("log")
    plt.xlabel("Iterations")
    plt.ylabel("log10(Loss)")
    plt.legend()
    plt.savefig("results/figures/loss_v2_split_nets.png")

    pinn.plotting()