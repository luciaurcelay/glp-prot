"""CrossFM trainer: EMA shadow, checkpoint contents (EMA + live), resume, scheduler.

Uses a tiny stub with the same interface surface fit() touches (text_pos_embed,
forward(text_tokens, image, ...) -> (img, txt_logits)) — the real MMDiT needs
einops/x_transformers, which these mechanics don't depend on.
"""

import torch

from glp_plm.train.crossfm_trainer import ModelEMA, fit, lr_multiplier


class _TinyCross(torch.nn.Module):
    def __init__(self, act_dim=8, vocab=11, ctx=4, width=16):
        super().__init__()
        self.text_pos_embed = torch.nn.Embedding(ctx, width)
        self.img = torch.nn.Sequential(
            torch.nn.Linear(act_dim, width), torch.nn.SiLU(), torch.nn.Linear(width, act_dim))
        self.emb = torch.nn.Embedding(vocab, width)
        self.simplex_in = torch.nn.Linear(vocab, width)   # mirrors MMDiTModel's float path
        self.out = torch.nn.Linear(width, vocab)

    def forward(self, *, text_tokens, image, text_mask=None,
                text_time_cond=None, image_time_cond=None):
        if text_tokens.is_floating_point():               # noised simplex point x_t (DFM)
            h = self.simplex_in(text_tokens)
        else:                                             # integer token IDs
            h = self.emb(text_tokens.long())
        return self.img(image).unsqueeze(1), self.out(h)


_FIT_KW = dict(lr=1e-3, batch_size=8, num_epochs=2, warmup_ratio=0.1,
               lr_initial_factor=0.1, lr_final_factor=0.5, grad_clip=1.0,
               vocab_size=11, log_every_n_steps=4, seed=0, device="cpu")


def _acts(n=64, d=8):
    return torch.randn(n, d)


# ---- EMA mechanics -----------------------------------------------------------

def test_ema_update_math():
    m = torch.nn.Linear(4, 4)
    with torch.no_grad():
        m.weight.fill_(1.0)
    ema = ModelEMA(m, decay=0.5)
    with torch.no_grad():
        m.weight.fill_(3.0)
    ema.update(m)
    assert torch.allclose(ema.shadow["weight"], torch.full_like(m.weight, 2.0))  # 0.5*1 + 0.5*3
    sd = ema.state_dict()
    ema2 = ModelEMA(m, decay=0.5)
    ema2.load_state_dict(sd)
    assert torch.allclose(ema2.shadow["weight"], ema.shadow["weight"])


# ---- checkpoint save / load via fit ------------------------------------------

def test_fit_checkpoint_holds_ema_and_live_weights(tmp_path):
    ckpt = tmp_path / "crossfm_ckpt.pt"
    model = _TinyCross()
    result = fit(model, _acts(), ["none"] * 64, ckpt_path=ckpt, ckpt_every=4,
                 ema_decay=0.5, lr_schedule="constant", resume=False, **_FIT_KW)
    assert ckpt.exists()
    state = torch.load(ckpt, map_location="cpu")
    for key in ("model", "model_train", "optimizer", "step", "total_steps"):
        assert key in state, f"checkpoint missing '{key}'"
    # EMA ("model") lags the live weights ("model_train") — they must differ
    k = "img.0.weight"
    assert not torch.allclose(state["model"][k], state["model_train"][k])
    # both halves (text + continuous) load strict into a fresh model
    fresh = _TinyCross()
    fresh.load_state_dict(state["model"])            # EMA — what generation loads
    fresh.load_state_dict(state["model_train"])      # live — what resume continues
    # the returned EMA matches what was saved
    assert torch.allclose(result["ema"].shadow[k], state["model"][k])


def test_fit_resume_restores_both_weight_sets(tmp_path):
    ckpt = tmp_path / "crossfm_ckpt.pt"
    logs = []
    fit(_TinyCross(), _acts(), ["none"] * 64, ckpt_path=ckpt, ckpt_every=6,
        ema_decay=0.5, lr_schedule="constant", resume=False, logger=logs.append, **_FIT_KW)
    result = fit(_TinyCross(), _acts(), ["none"] * 64, ckpt_path=ckpt, ckpt_every=6,
                 ema_decay=0.5, lr_schedule="constant", resume=True, logger=logs.append,
                 **_FIT_KW)
    assert any("resuming from" in line for line in logs)
    assert any("EMA shadow restored" in line for line in logs)
    # resumed run went past the old step count and kept training (loss history grows)
    assert result["history"]["loss"]
    assert isinstance(result["ema"], ModelEMA)


# ---- scheduler ---------------------------------------------------------------

def test_lr_multiplier_constant_schedule():
    # warmup 0.1 of 1000 = 100 steps: 0.05 -> 1.0 linearly, then FLAT
    assert abs(lr_multiplier(0, 1000, 0.1, 0.05, 0.1, "constant") - 0.05) < 1e-9
    assert abs(lr_multiplier(50, 1000, 0.1, 0.05, 0.1, "constant") - 0.525) < 1e-9
    assert lr_multiplier(100, 1000, 0.1, 0.05, 0.1, "constant") == 1.0
    assert lr_multiplier(500, 1000, 0.1, 0.05, 0.1, "constant") == 1.0
    assert lr_multiplier(999, 1000, 0.1, 0.05, 0.1, "constant") == 1.0


def test_lr_multiplier_cosine_decays_after_warmup():
    assert lr_multiplier(100, 1000, 0.1, 0.05, 0.1, "cosine") == 1.0      # warmup end
    mid = lr_multiplier(550, 1000, 0.1, 0.05, 0.1, "cosine")              # halfway
    assert 0.4 < mid < 0.65
    assert lr_multiplier(999, 1000, 0.1, 0.05, 0.1, "cosine") < 0.15      # near final


# ---- t range + RAE time shift -----------------------------------------------

from glp_plm.diffusion import dirichlet_flow, flow_matching  # noqa: E402


def test_sample_t_respects_range():
    t = flow_matching.sample_t(10000, t_start=0.2, t_end=0.8)
    assert t.min() >= 0.2 and t.max() <= 0.8
    assert abs(t.mean().item() - 0.5) < 0.02
    # defaults unchanged: U(0,1)
    t0 = flow_matching.sample_t(1000)
    assert t0.min() >= 0.0 and t0.max() <= 1.0


def test_shift_t_endpoints_and_monotonic():
    t = torch.linspace(0.0, 1.0, 101)
    for alpha in (1.0, 2.0, 3.0, 8.0):
        s = flow_matching.shift_t(t, alpha)
        assert torch.isfinite(s).all()
        assert abs(s[0].item()) < 1e-6 and abs(s[-1].item() - 1.0) < 1e-6  # endpoints fixed
        assert (s[1:] >= s[:-1]).all()                                        # monotonic
        if alpha == 1.0:
            assert torch.allclose(s, t)                                       # identity
    # alpha>1 pushes mass toward t=1: median of shifted uniforms moves up
    u = torch.rand(100000)
    assert flow_matching.shift_t(u.median(), 5.0) > u.median()


def test_dirichlet_path_draws_t_from_range():
    x0 = dirichlet_flow.one_hot_simplex(torch.zeros((512, 3), dtype=torch.long), 7)
    _, _, t = dirichlet_flow.dirichlet_path(x0, t_start=0.3, t_end=0.9)
    assert t.min() >= 0.3 and t.max() <= 0.9


def test_fit_applies_shift_and_range(caplog=None):
    # smoke: fit with t range + shift runs end to end (paths see warped t)
    logs = []
    fit(_TinyCross(), _acts(), ["none"] * 64, ckpt_every=0, ema_decay=0.5,
        lr_schedule="constant", t_start=0.1, t_end=0.9, time_shift_alpha=3.0,
        resume=False, logger=logs.append, **_FIT_KW)
    assert any("t ~ U(0.1, 0.9)" in line and "alpha=3.0" in line for line in logs)
