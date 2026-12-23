"""Exact algebraic attention reduction with bounded intermediate storage.

Author applies an affine Linear after pairwise LeakyReLU, then averages.
Linearity allows averaging before Linear. Custom backward recomputes only
the LeakyReLU derivative; no parameters or model interactions are removed.
"""

import torch


class PairMeans(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        xm = torch.empty_like(x)
        ys = torch.zeros_like(y)
        for start in range(0, x.shape[1], 32):
            v = torch.nn.functional.leaky_relu(
                x[:, start : start + 32, None, :] + y[:, None, :, :], 0.01
            )
            xm[:, start : start + 32] = v.mean(2)
            ys += v.sum(1)
        return xm, ys / x.shape[1]

    @staticmethod
    def backward(ctx, gx, gy):
        x, y = ctx.saved_tensors
        dx = torch.empty_like(x)
        dy = torch.zeros_like(y)
        for start in range(0, x.shape[1], 32):
            z = x[:, start : start + 32, None, :] + y[:, None, :, :]
            derivative = torch.where(z > 0, 1.0, 0.01)
            g = (
                gx[:, start : start + 32, None, :] / y.shape[1] + gy[:, None, :, :] / x.shape[1]
            ) * derivative
            dx[:, start : start + 32] = g.sum(2)
            dy += g.sum(1)
        return dx, dy


def bounded_forward(self, ligase_ligand, ligase, target_ligand, target, linker):
    target = self.proj(target)
    ligase = self.proj(ligase)
    v0 = self.ligase_ligand_model(ligase_ligand)
    v1 = self.target_ligand_model(target_ligand)
    v2 = self.linker_model(linker)
    vd = torch.cat([v1, v2, v0], dim=1)
    vt = torch.cat([self.target_model(target), vd], dim=1)
    vl = torch.cat([self.ligase_model(ligase), vd], dim=1)
    tm, lm = PairMeans.apply(self.target_attention_layer(vt), self.ligase_attention_layer(vl))
    ta = self.sigmoid(self.attention_layer(tm))
    la = self.sigmoid(self.attention_layer(lm))
    vt = vt * 0.5 + vt * ta
    vl = vl * 0.5 + vl * la
    f1 = self.dropout2(self.relu(self.fc1(torch.cat([vt.sum(1), vl.sum(1)], dim=1))))
    f2 = self.dropout3(self.relu(self.fc2(f1)))
    f3 = self.relu(self.fc3(f2))
    return self.out(f3), ta, la
