"""Algebraically equivalent LeakyReLU pair means via sorted prefix sums.

For each feature, sum max(x+y,0) from sorted y using the threshold -x.
This avoids forming any length_x * length_y * features tensor. The custom
backward evaluates the same piecewise derivative, including slope .01 at 0.
Only floating-point reduction order changes, not the learned architecture.
"""

import torch


def suffix(values, indices):
    prefix = torch.cat([torch.zeros_like(values[..., :1]), values.cumsum(-1)], -1)
    return prefix[..., -1:] - prefix.gather(-1, indices)


class SortedPairMeans(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        x = x.transpose(1, 2).contiguous()
        y = y.transpose(1, 2).contiguous()
        xs, xorder = x.sort(-1)
        ys, yorder = y.sort(-1)
        yi = torch.searchsorted(ys, -x, right=True)
        xi = torch.searchsorted(xs, -y, right=True)
        cx = y.shape[-1] - yi
        cy = x.shape[-1] - xi
        a = 0.01 * (x + y.mean(-1, keepdim=True)) + 0.99 * (x * cx + suffix(ys, yi)) / y.shape[-1]
        b = 0.01 * (y + x.mean(-1, keepdim=True)) + 0.99 * (y * cy + suffix(xs, xi)) / x.shape[-1]
        ctx.save_for_backward(xorder, yorder, xi, yi)
        return a.transpose(1, 2), b.transpose(1, 2)

    @staticmethod
    def backward(ctx, gx, gy):
        xo, yo, xi, yi = ctx.saved_tensors
        gx = gx.transpose(1, 2)
        gy = gy.transpose(1, 2)
        n = gx.shape[-1]
        m = gy.shape[-1]
        dx = (
            gx * (0.01 + 0.99 * (m - yi).to(gx.dtype) / m)
            + (0.01 * gy.sum(-1, keepdim=True) + 0.99 * suffix(gy.gather(-1, yo), yi)) / n
        )
        dy = (
            gy * (0.01 + 0.99 * (n - xi).to(gy.dtype) / n)
            + (0.01 * gx.sum(-1, keepdim=True) + 0.99 * suffix(gx.gather(-1, xo), xi)) / m
        )
        return dx.transpose(1, 2), dy.transpose(1, 2)


def verify():
    torch.manual_seed(212)
    results = []
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        for dtype in [torch.float64, torch.float32]:
            for ties in [False, True]:
                x = torch.randn(2, 71, 12, device=device, dtype=dtype)
                y = torch.randn(2, 53, 12, device=device, dtype=dtype)
                if ties:
                    x = x.round()
                    y = y.round()
                x.requires_grad_()
                y.requires_grad_()
                v = torch.nn.functional.leaky_relu(x[:, :, None, :] + y[:, None, :, :], 0.01)
                ref = (v.mean(2), v.mean(1))
                w = [torch.randn_like(t) for t in ref]
                rg = torch.autograd.grad(sum((t * z).sum() for t, z in zip(ref, w)), [x, y])
                got = SortedPairMeans.apply(x, y)
                gg = torch.autograd.grad(sum((t * z).sum() for t, z in zip(got, w)), [x, y])
                atol, rtol = (1e-12, 1e-11) if dtype == torch.float64 else (3e-6, 2e-5)
                for a, b in zip(ref, got):
                    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
                for a, b in zip(rg, gg):
                    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
                results.append(
                    {
                        "device": device,
                        "dtype": str(dtype),
                        "ties": ties,
                        "max_forward_error": max(
                            float((a - b).abs().max()) for a, b in zip(ref, got)
                        ),
                        "max_backward_error": max(
                            float((a - b).abs().max()) for a, b in zip(rg, gg)
                        ),
                    }
                )
    return results


if __name__ == "__main__":
    import json, time
    from pathlib import Path
    from se3_attention import PairMeans

    torch.set_num_threads(2)
    results = verify()
    timings = []
    for cls in [PairMeans, SortedPairMeans]:
        x = torch.randn(1, 1400, 128, device="cuda", requires_grad=True)
        y = torch.randn(1, 650, 128, device="cuda", requires_grad=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(5):
            a, b = cls.apply(x, y)
            (a.square().mean() + b.square().mean()).backward()
            x.grad = None
            y.grad = None
        torch.cuda.synchronize()
        timings.append(
            {
                "implementation": cls.__name__,
                "seconds_per_forward_backward": (time.perf_counter() - start) / 5,
            }
        )
    out = {"equivalence": results, "timings": timings}
    Path("pair_equivalence.json").write_text(
        json.dumps(out, indent=2)
    )
    print(json.dumps(out, indent=2))
