"""
deepsurv.py - DeepSurv (Cox + MLP) bang PyTorch, khong phu thuoc pycox.

Y tuong
-------
- Mang MLP nhan dac trung x va tra ve MOT so: log-hazard f(x) (diem nguy co).
  Hazard cua benh nhan: h(t | x) = h0(t) * exp(f(x)).
- Loss: negative log partial likelihood, xu ly thoi gian trung nhau theo Breslow.
- Sau khi train: uoc luong hazard nen H0(t) bang Breslow tren tap train
  de ra ham song sot S(t | x) = exp(-H0(t) * exp(f(x))).
- hidden=() cho mo hinh Cox TUYEN TINH (cung loss), dung lam baseline.

Luu y
-----
- Du lieu ADNI co nhieu thoi gian trung nhau (lan kham 6/12 thang) -> dung cach xu ly Breslow
  (khop CoxPHSurvivalAnalysis(ties="breslow") cua scikit-survival; lifelines mac dinh dung Efron nen he so hoi khac).
- batch_size=None -> full-batch (khuyen dung khi N nho, vai tram benh nhan).
  Neu dung mini-batch, tap rui ro chi tinh trong batch nen la xap xi.
"""
from __future__ import annotations

import copy
import json
import os

import numpy as np
import torch
from torch import nn

if __package__:
    from . import metrics as M
else:
    import metrics as M


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def cox_ph_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Negative partial log-likelihood (Breslow), trung binh theo so su kien.

    risk : (n,) log-hazard f(x)
    time : (n,) thoi gian quan sat
    event: (n,) 1 neu chuyen doi, 0 neu bi kiem duyet
    """
    order = torch.argsort(time, descending=True)
    risk, time, event = risk[order], time[order], event[order]
    log_cum = torch.logcumsumexp(risk, dim=0)  # tong exp(risk) cua cac vi tri 0..i
    # Voi thoi gian trung nhau, tap rui ro (Breslow) gom TAT CA nguoi co time >= t_i,
    # nen lay gia tri cum tai vi tri cuoi cua nhom trung.
    last = torch.searchsorted(-time, -time, right=True) - 1
    log_denominator = log_cum[last]
    n_events = event.sum().clamp(min=1.0)
    return -((risk - log_denominator) * event).sum() / n_events


class _MLP(nn.Module):
    def __init__(self, in_dim, hidden, dropout, activation, batch_norm):
        super().__init__()
        acts = {"relu": nn.ReLU, "selu": nn.SELU, "tanh": nn.Tanh, "gelu": nn.GELU}
        layers, d = [], in_dim
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(acts[activation]())
            if dropout > 0:
                layers.append(nn.AlphaDropout(dropout) if activation == "selu" else nn.Dropout(dropout))
            d = h
        # Khong dung bias o lop cuoi: hang so duoc hazard nen hap thu.
        layers.append(nn.Linear(d, 1, bias=False))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class DeepSurv:
    def __init__(
        self,
        hidden=(64, 32),
        dropout=0.1,
        activation="relu",
        batch_norm=False,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=None,
        max_epochs=1000,
        patience=50,
        monitor="loss",  # "loss" (val partial likelihood) hoac "cindex"
        grad_clip=5.0,
        seed=0,
        device="cpu",
        verbose=False,
    ):
        self.hidden = tuple(hidden)
        self.dropout = dropout
        self.activation = activation
        self.batch_norm = batch_norm
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.monitor = monitor
        self.grad_clip = grad_clip
        self.seed = seed
        self.device = device
        self.verbose = verbose
        self.history_ = {"train_loss": [], "val_loss": [], "val_cindex": []}

    def _feature_tensor(self, X):
        return torch.as_tensor(np.asarray(X), dtype=torch.float32, device=self.device)

    def _build_model(self):
        return _MLP(self.in_dim_, self.hidden, self.dropout, self.activation, self.batch_norm)

    def _model_config(self):
        return dict(hidden=list(self.hidden), dropout=self.dropout, activation=self.activation,
                    batch_norm=self.batch_norm)

    def _checkpoint_config(self):
        return self._model_config()

    def _training_loss(self, features, time, event):
        return cox_ph_loss(self.model_(features), time, event)

    # ------------------------------------------------------------------ fit
    def fit(self, X, time, event, X_val=None, time_val=None, event_val=None):
        set_seed(self.seed)
        dev = self.device
        Xt = self._feature_tensor(X)
        tt = torch.as_tensor(np.asarray(time), dtype=torch.float32, device=dev)
        et = torch.as_tensor(np.asarray(event), dtype=torch.float32, device=dev)
        has_val = X_val is not None
        if has_val:
            Xv = self._feature_tensor(X_val)
            tv = torch.as_tensor(np.asarray(time_val), dtype=torch.float32, device=dev)
            ev = torch.as_tensor(np.asarray(event_val), dtype=torch.float32, device=dev)

        self.in_dim_ = Xt.shape[1]
        self.model_ = self._build_model().to(dev)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        n = Xt.shape[0]
        best_score, best_state, best_epoch, bad = None, None, 0, 0
        self.history_ = {"train_loss": [], "val_loss": [], "val_cindex": []}

        for epoch in range(self.max_epochs):
            self.model_.train()
            if self.batch_size is None or self.batch_size >= n:
                batches = [torch.arange(n, device=dev)]
            else:
                perm = torch.randperm(n, device=dev)
                batches = [perm[i : i + self.batch_size] for i in range(0, n, self.batch_size)]
            losses = []
            for idx in batches:
                if et[idx].sum() == 0 or (self.batch_norm and len(idx) < 2):
                    continue  # batch khong co su kien -> khong co thong tin
                opt.zero_grad()
                loss = self._training_loss(Xt[idx], tt[idx], et[idx])
                loss.backward()
                if self.grad_clip:
                    nn.utils.clip_grad_norm_(self.model_.parameters(), self.grad_clip)
                opt.step()
                losses.append(loss.item())
            self.history_["train_loss"].append(float(np.mean(losses)) if losses else float("nan"))

            if not has_val:
                continue
            self.model_.eval()
            with torch.no_grad():
                rv = self.model_(Xv)
                vloss = cox_ph_loss(rv, tv, ev).item()
            vc = M.concordance_index(tv.cpu().numpy(), ev.cpu().numpy(), rv.cpu().numpy())
            self.history_["val_loss"].append(vloss)
            self.history_["val_cindex"].append(vc)
            score = -vloss if self.monitor == "loss" else vc  # cao hon la tot hon
            if best_score is None or score > best_score + 1e-6:
                best_score, best_epoch, bad = score, epoch, 0
                best_state = copy.deepcopy(self.model_.state_dict())
            else:
                bad += 1
                if bad >= self.patience:
                    break
            if self.verbose and epoch % 20 == 0:
                print(f"epoch {epoch:4d} train {self.history_['train_loss'][-1]:.4f} "
                      f"val {vloss:.4f} cidx {vc:.4f}")

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.best_epoch_ = best_epoch if has_val else self.max_epochs - 1
        self.model_.eval()
        self._fit_baseline(X, time, event)
        return self

    # ------------------------------------------------------------- baseline
    def _fit_baseline(self, X, time, event):
        """Uoc luong hazard nen tich luy (Breslow) tren tap train."""
        risk = self.predict_risk(X)
        time = np.asarray(time, dtype=float)
        event = np.asarray(event).astype(int)
        self._shift = float(risk.max())  # tru de tranh tran so; bu lai khi du doan
        w = np.exp(risk - self._shift)
        order = np.argsort(time, kind="stable")
        t_s, e_s, w_s = time[order], event[order], w[order]
        rev_cum = np.cumsum(w_s[::-1])[::-1]  # tong w cua cac nguoi co time >= vi tri i
        ev_times = np.unique(t_s[e_s == 1])
        first_idx = np.searchsorted(t_s, ev_times, side="left")
        denom = rev_cum[first_idx]
        d = np.array([(e_s[t_s == t]).sum() for t in ev_times], dtype=float)
        self.baseline_times_ = ev_times
        self.baseline_cumhaz_ = np.cumsum(d / denom)
        self.max_time_ = float(time.max())  # thoi gian theo doi dai nhat trong tap train

    # -------------------------------------------------------------- predict
    def predict_risk(self, X) -> np.ndarray:
        """Log-hazard f(x). Cao hon = nguy co chuyen doi som hon."""
        Xt = self._feature_tensor(X)
        self.model_.eval()
        with torch.no_grad():
            return self.model_(Xt).cpu().numpy().astype(np.float64)

    def predict_survival(self, X, times) -> np.ndarray:
        """S(t | x) tai cac moc `times`. Tra ve mang (n, len(times))."""
        risk = self.predict_risk(X)
        times = np.asarray(times, dtype=float)
        idx = np.searchsorted(self.baseline_times_, times, side="right") - 1
        h0 = np.where(idx >= 0, self.baseline_cumhaz_[np.clip(idx, 0, None)], 0.0)
        return np.exp(-h0[None, :] * np.exp(risk - self._shift)[:, None])

    def predict_event_prob(self, X, horizon) -> np.ndarray:
        """Xac suat chuyen doi trong vong `horizon` thang = 1 - S(horizon | x)."""
        return 1.0 - self.predict_survival(X, [horizon])[:, 0]

    # ------------------------------------------------- cac dai luong ve THOI GIAN
    def _survival_at_event_times(self, risk) -> np.ndarray:
        """S(t_k | x) tai cac moc su kien t_k cua tap train: mang (n, K)."""
        return np.exp(-self.baseline_cumhaz_[None, :] * np.exp(risk - self._shift)[:, None])

    def predict_time_to_prob(self, X, p=0.5) -> np.ndarray:
        """Thoi diem (thang) dau tien xac suat chuyen doi dat >= p, tuc S(t | x) <= 1 - p.

        Tra ve NaN neu xac suat chua dat p trong khoang thoi gian da quan sat (khong ngoai suy).
        Voi p = 0.5 day la thoi gian trung vi; nhieu benh nhan nguy co thap se la NaN.
        """
        S = self._survival_at_event_times(self.predict_risk(X))
        hit = S <= (1.0 - p)
        t = self.baseline_times_[hit.argmax(axis=1)].astype(float)
        t[~hit.any(axis=1)] = np.nan
        return t

    def predict_median_time(self, X) -> np.ndarray:
        """Thoi gian trung vi den luc chuyen sang AD (thang); NaN neu S(t | x) khong xuong toi 0.5."""
        return self.predict_time_to_prob(X, 0.5)

    def predict_rmst(self, X, tau=48.0) -> np.ndarray:
        """Thoi gian song sot trung binh gioi han (RMST) = tich phan cua S(t | x) tu 0 den tau (thang).

        La so thang trung binh benh nhan CHUA chuyen sang AD trong `tau` thang dau (toi da = tau).
        Luon xac dinh (khong NaN). tau bi cat o thoi gian theo doi dai nhat cua tap train.
        """
        tau = float(min(tau, self.max_time_))
        risk = self.predict_risk(X)
        t = self.baseline_times_
        k = int(np.searchsorted(t, tau, side="left"))  # so moc su kien < tau
        S = self._survival_at_event_times(risk)[:, :k]
        edges = np.concatenate([[0.0], t[:k], [tau]])
        S_full = np.concatenate([np.ones((len(risk), 1)), S], axis=1)  # gia tri cua S tren [edges[i], edges[i+1])
        return (S_full * np.diff(edges)[None, :]).sum(axis=1)

    # ------------------------------------------------------------ luu / nap
    def save(self, path) -> None:
        """Luu mo hinh vao thu muc `path`: weights.pt, baseline.npz, deepsurv_config.json."""
        os.makedirs(path, exist_ok=True)
        torch.save(self.model_.state_dict(), os.path.join(path, "weights.pt"))
        np.savez(os.path.join(path, "baseline.npz"), times=self.baseline_times_, cumhaz=self.baseline_cumhaz_)
        cfg = dict(self._checkpoint_config(), in_dim=int(self.in_dim_), shift=self._shift, max_time=self.max_time_)
        with open(os.path.join(path, "deepsurv_config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

    @classmethod
    def load(cls, path, device="cpu") -> "DeepSurv":
        with open(os.path.join(path, "deepsurv_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        in_dim, shift, max_time = cfg.pop("in_dim"), cfg.pop("shift"), cfg.pop("max_time")
        m = cls(device=device, **cfg)
        m.in_dim_ = in_dim
        m.model_ = m._build_model().to(device)
        m.model_.load_state_dict(torch.load(os.path.join(path, "weights.pt"), map_location=device, weights_only=True))
        m.model_.eval()
        with np.load(os.path.join(path, "baseline.npz")) as b:
            m.baseline_times_, m.baseline_cumhaz_ = b["times"], b["cumhaz"]
        m._shift, m.max_time_ = shift, max_time
        return m
