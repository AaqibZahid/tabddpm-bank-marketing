"""Compact CPU adaptation of TabDDPM's Gaussian/multinomial diffusion.

Equations and x0 categorical posterior follow yandex-research/tab-ddpm,
tab_ddpm/gaussian_multinomial_diffsuion.py (MIT, Kotelnikov 2022).
This reimplementation omits unused architectures and importance sampling.
See docs/research-attribution.md and third-party licence notices.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Denoiser(nn.Module):
    def __init__(self, width, hidden=128, embedding=32):
        super().__init__()
        self.embedding = embedding
        self.project = nn.Linear(width, hidden)
        self.time = nn.Sequential(nn.Linear(embedding, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.label = nn.Embedding(2, hidden)
        self.network = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, width))

    def forward(self, x, t, y):
        frequencies = torch.exp(-math.log(10000) * torch.arange(self.embedding // 2, device=x.device) / (self.embedding // 2))
        phase = t[:, None].float() * frequencies[None]
        time_embedding = torch.cat([phase.cos(), phase.sin()], dim=1)
        return self.network(self.project(x) + self.time(time_embedding) + self.label(y))


class TabDDPM(nn.Module):
    def __init__(self, n_numeric, cardinalities, timesteps=100, hidden=128):
        super().__init__()
        if timesteps < 2 or not cardinalities or min(cardinalities) < 2:
            raise ValueError("Need >=2 steps and categorical cardinalities >=2")
        self.n_numeric = n_numeric
        self.cardinalities = list(cardinalities)
        self.timesteps = timesteps
        self.hidden = hidden
        self.model = Denoiser(n_numeric + sum(cardinalities), hidden)
        grid = torch.linspace(0, 1, timesteps + 1, dtype=torch.float64)
        curve = torch.cos((grid + 0.008) / 1.008 * math.pi / 2).square()
        beta = (1 - curve[1:] / curve[:-1]).clamp(max=0.999).float()
        alpha = 1 - beta
        cumulative = alpha.cumprod(0)
        previous = torch.cat([torch.ones(1), cumulative[:-1]])
        self.register_buffer("beta", beta)
        self.register_buffer("alpha", alpha)
        self.register_buffer("cumulative", cumulative)
        self.register_buffer("previous", previous)
        self.register_buffer("posterior_variance", beta * (1 - previous) / (1 - cumulative))
        self.register_buffer("mean_x0", beta * previous.sqrt() / (1 - cumulative))
        self.register_buffer("mean_xt", (1 - previous) * alpha.sqrt() / (1 - cumulative))

    def one_hot(self, cats):
        return torch.cat([F.one_hot(cats[:, j], k).float() for j, k in enumerate(self.cardinalities)], dim=1)

    def slices(self, values):
        return values.split(self.cardinalities, dim=1)

    def categorical_posterior(self, x0, xt, t):
        """q(x[t-1]|xt,x0); accepts predicted soft x0 for reverse model."""
        alpha = self.alpha[t, None]
        previous = self.previous[t, None]
        outputs = []
        for p0, pt, k in zip(self.slices(x0), self.slices(xt), self.cardinalities):
            prior = previous * p0 + (1 - previous) / k
            likelihood = alpha * pt + (1 - alpha) / k
            weights = (prior * likelihood).clamp_min(1e-30)
            posterior = weights / weights.sum(1, keepdim=True)
            outputs.append(posterior)
        return torch.cat(outputs, dim=1)

    def sample_categories(self, probabilities):
        return torch.cat([F.one_hot(torch.multinomial(p, 1).flatten(), k).float() for p, k in zip(self.slices(probabilities), self.cardinalities)], dim=1)

    def loss(self, nums, cats, labels):
        t = torch.randint(self.timesteps, (len(nums),), device=nums.device)
        abar = self.cumulative[t, None]
        noise = torch.randn_like(nums)
        noisy_nums = abar.sqrt() * nums + (1 - abar).sqrt() * noise
        clean_cat = self.one_hot(cats)
        noisy_cat = self.sample_categories(torch.cat([abar * p + (1 - abar) / k for p, k in zip(self.slices(clean_cat), self.cardinalities)], dim=1))
        output = self.model(torch.cat([noisy_nums, noisy_cat], 1), t, labels)
        predicted_noise, logits = output[:, :self.n_numeric], output[:, self.n_numeric:]
        predicted_x0 = torch.cat([p.softmax(1) for p in self.slices(logits)], 1)
        true_posterior = self.categorical_posterior(clean_cat, noisy_cat, t)
        model_posterior = self.categorical_posterior(predicted_x0, noisy_cat, t).clamp_min(1e-30)
        kl = (true_posterior * (true_posterior.clamp_min(1e-30).log() - model_posterior.log())).sum(1)
        decoder = -(clean_cat * model_posterior.log()).sum(1)
        categorical = torch.where(t.eq(0), decoder, kl).mean() * self.timesteps / len(self.cardinalities)
        # The prior KL is parameter-independent and negligible under the cosine schedule.
        gaussian = F.mse_loss(predicted_noise, noise)
        return gaussian + categorical, gaussian.detach(), categorical.detach()

    def fit(self, nums, cats, labels, steps=2500, batch_size=256, learning_rate=0.001, seed=42):
        torch.manual_seed(seed)
        x = torch.as_tensor(nums, dtype=torch.float32)
        c = torch.as_tensor(cats, dtype=torch.long)
        y = torch.as_tensor(labels, dtype=torch.long)
        optimizer = torch.optim.AdamW(self.parameters(), lr=learning_rate, weight_decay=0.0001)
        self.train()
        history = []
        start = time.perf_counter()
        for step in range(steps):
            indices = torch.randint(len(x), (batch_size,))
            optimizer.param_groups[0]["lr"] = learning_rate * (1 - step / steps)
            optimizer.zero_grad(set_to_none=True)
            loss, gaussian, categorical = self.loss(x[indices], c[indices], y[indices])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite diffusion loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            optimizer.step()
            if step % 100 == 0 or step == steps - 1:
                entry = {"step": step + 1, "loss": float(loss.detach()), "gaussian": float(gaussian), "categorical": float(categorical)}
                history.append(entry)
                print(f"diffusion {entry}", flush=True)
        return {"seconds": time.perf_counter() - start, "history": history, "steps": steps}

    @torch.no_grad()
    def sample(self, count, label=1, seed=42, batch_size=512):
        if count < 1 or label not in (0, 1):
            raise ValueError("Positive sample count and binary label required")
        torch.manual_seed(seed)
        self.eval()
        all_nums, all_cats = [], []
        for start in range(0, count, batch_size):
            n = min(count - start, batch_size)
            nums = torch.randn(n, self.n_numeric)
            cats = self.one_hot(torch.stack([torch.randint(k, (n,)) for k in self.cardinalities], dim=1))
            labels = torch.full((n,), label, dtype=torch.long)
            for step in reversed(range(self.timesteps)):
                t = torch.full((n,), step, dtype=torch.long)
                out = self.model(torch.cat([nums, cats], 1), t, labels)
                eps = out[:, :self.n_numeric]
                logits = out[:, self.n_numeric:]
                p0 = torch.cat([p.softmax(1) for p in self.slices(logits)], 1)
                cats = self.sample_categories(self.categorical_posterior(p0, cats, t))
                x0 = (nums - (1 - self.cumulative[step]).sqrt() * eps) / self.cumulative[step].sqrt()
                mean = self.mean_x0[step] * x0 + self.mean_xt[step] * nums
                variance = self.beta[step] if step else self.posterior_variance[1]
                nums = mean + variance.sqrt() * torch.randn_like(nums) if step else mean
            all_nums.append(nums.numpy())
            all_cats.append(torch.stack([p.argmax(1) for p in self.slices(cats)], 1).numpy())
        return np.concatenate(all_nums), np.concatenate(all_cats)

    def save(self, path):
        torch.save({"state": self.state_dict(), "n_numeric": self.n_numeric, "cardinalities": self.cardinalities, "timesteps": self.timesteps, "hidden": self.hidden}, path)

    @classmethod
    def load(cls, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(**{k: state[k] for k in ("n_numeric", "cardinalities", "timesteps", "hidden")})
        model.load_state_dict(state["state"])
        return model
