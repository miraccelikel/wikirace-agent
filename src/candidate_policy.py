"""A masked PPO policy that scores every candidate with the same small network (learning step 4, Phase 5).

With the default policy a plain MLP reads the flat observation of peek_env.PeekEnv and must learn for each of
the 10 candidate slots separately that, for example, the slot with the highest revealed intro score deserves
the click. In learning step 4 it never did: it learned to click the best title, as the title-greedy agent
does, and paid for peeks it did not use.

This policy builds the slot structure in (Deep Sets, Zaheer et al. 2017):

- each candidate's own features, its title rank and the page features go through one shared network φ;
- the element-wise maximum of the embeddings of the existing candidates tells each candidate what the best
  of the others looks like;
- a shared head turns (own embedding, pooled embedding) into that candidate's click and peek logits.

The same weights serve every slot, so what is learned about one slot holds for all of them. The critic,
which only has to estimate the remaining cost, is an MLP over the whole (scaled) observation.

Inputs are standardised with one loc and scale per feature (peek_env.feature_scaling). Without this the
step-4 trials could not tell candidates apart by intro score: on Wikispeedia TF-IDF intro scores are about
0.02 and the best candidate leads the second by a median of 0.006, while log degrees are about 3.7.
Empty slots and intro scores not yet revealed stay 0 after scaling.

With relative_title (Phase 5) each candidate gets two more inputs, in units of the title scale:

- its title score minus the best candidate's: the learnability test found these gaps among the most useful
  signals for when to peek;
- its value minus the best value on the page, where a candidate's value is its intro score if peeked at and
  its title score otherwise. With the distance models both scores are predicted remaining clicks, so this is
  exactly what the threshold rule clicks on (the candidate at 0).

The shared network would otherwise have to reconstruct both through the pooled embedding. It is off by
default so that learning step 4 keeps its network.
"""
import numpy as np
import torch as th
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from torch import nn

from peek_env import EXTRA_FEATURES, FEATURES_PER_CANDIDATE

HIDDEN = 64


class CandidateNetwork(nn.Module):
    """Takes the place of Stable-Baselines3's MlpExtractor: the actor's output is already the 2k action logits."""

    def __init__(self, n_candidates: int, loc: np.ndarray | None = None, scale: np.ndarray | None = None,
                 hidden: int = HIDDEN, relative_title: bool = False, n_extra: int = EXTRA_FEATURES,
                 page_peek: bool = False):
        """n_extra: page features after the candidates' (one more with PeekEnv's diagnostic privileged label).
        page_peek: PeekEnv's "page" mode, k click logits and one "peek at every candidate" logit from the pooled
        embedding instead of a peek logit per candidate."""
        super().__init__()
        self.page_peek = page_peek
        self.k = n_candidates
        self.relative_title = relative_title
        self.n_extra = n_extra
        n_features = FEATURES_PER_CANDIDATE + n_extra
        self.register_buffer("loc", th.zeros(n_features) if loc is None else th.as_tensor(loc, dtype=th.float32))
        self.register_buffer("scale", th.ones(n_features) if scale is None else th.as_tensor(scale, dtype=th.float32))
        # own features, title rank, page features (and the gaps to the best title and the best value)
        inputs = FEATURES_PER_CANDIDATE + 1 + n_extra + 2 * int(relative_title)
        self.embed = nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2))
        n_obs = FEATURES_PER_CANDIDATE * n_candidates + n_extra
        self.critic = nn.Sequential(nn.Linear(n_obs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        if page_peek:
            self.page_head = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.latent_dim_pi = n_candidates + 1 if page_peek else 2 * n_candidates
        self.latent_dim_vf = hidden
        self.register_buffer("rank", th.linspace(0.0, 1.0, n_candidates))

    def scaled(self, obs: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        """Standardised (batch, k, own features) and (batch, page features); zeros stay zeros where nothing is known."""
        batch, k, f = obs.shape[0], self.k, FEATURES_PER_CANDIDATE
        # The observation stores each feature for all slots in turn: [titles, log degrees, exists, ...]
        own = obs[:, : f * k].reshape(batch, f, k).transpose(1, 2)
        exists, peeked = own[:, :, 2:3], own[:, :, 3:4]
        known = th.cat([exists, exists, th.ones_like(exists), th.ones_like(exists), peeked], dim=-1)
        own = (own - self.loc[:f]) / self.scale[:f] * known
        page = (obs[:, f * k :] - self.loc[f:]) / self.scale[f:]
        return own, page

    def candidates(self, obs: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        """(batch, k, features) inputs of the shared network and the (batch, k) mask of existing candidates."""
        own, page = self.scaled(obs)
        batch, k = obs.shape[0], self.k
        exists = own[:, :, 2] > 0
        rank = self.rank.expand(batch, k).unsqueeze(-1)
        parts = [own, rank, page.unsqueeze(1).expand(batch, k, self.n_extra)]
        if self.relative_title:
            k_ = self.k
            title, peeked, intro = obs[:, :k_], obs[:, 3 * k_ : 4 * k_] > 0, obs[:, 4 * k_ : 5 * k_]
            # Slot 0 holds the best title (candidates come in title order); empty slots get 0
            title_gap = (title - title[:, :1]) / self.scale[0] * exists
            value = th.where(peeked, intro, title)
            best = value.masked_fill(~exists, -th.inf).amax(dim=1, keepdim=True)
            value_gap = th.where(exists, (value - best) / self.scale[0], th.zeros_like(value))
            parts += [title_gap.unsqueeze(-1), value_gap.unsqueeze(-1)]
        return th.cat(parts, dim=-1), exists

    def forward_actor(self, obs: th.Tensor) -> th.Tensor:
        x, exists = self.candidates(obs)
        h = self.embed(x)
        # tanh outputs lie in [-1, 1], so -1 for an empty slot never wins the maximum over existing ones
        pooled = h.masked_fill(~exists.unsqueeze(-1), -1.0).amax(dim=1, keepdim=True)
        logits = self.head(th.cat([h, pooled.expand_as(h)], dim=-1))
        if self.page_peek:  # clicks 0..k-1, then "peek at every candidate"
            return th.cat([logits[..., 0], self.page_head(pooled.squeeze(1))], dim=1)
        return th.cat([logits[..., 0], logits[..., 1]], dim=1)  # clicks 0..k-1, then peeks k..2k-1

    def forward_critic(self, obs: th.Tensor) -> th.Tensor:
        own, page = self.scaled(obs)
        return self.critic(th.cat([own.transpose(1, 2).flatten(1), page], dim=1))

    def forward(self, obs: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        return self.forward_actor(obs), self.forward_critic(obs)


class CandidatePolicy(MaskableActorCriticPolicy):
    """policy_kwargs: feature_loc and feature_scale from peek_env.feature_scaling (no scaling if left out),
    relative_title (see the module docstring) and page_peek (PeekEnv's "page" mode)."""

    def __init__(self, *args, feature_loc: np.ndarray | None = None, feature_scale: np.ndarray | None = None,
                 relative_title: bool = False, page_peek: bool = False, **kwargs):
        self.feature_loc, self.feature_scale = feature_loc, feature_scale
        self.relative_title, self.page_peek = relative_title, page_peek
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self) -> dict:
        return {**super()._get_constructor_parameters(), "feature_loc": self.feature_loc,
                "feature_scale": self.feature_scale, "relative_title": self.relative_title,
                "page_peek": self.page_peek}

    def _build_mlp_extractor(self) -> None:
        n = int(self.action_space.n)
        k = n - 1 if self.page_peek else n // 2
        n_extra = int(self.observation_space.shape[0]) - FEATURES_PER_CANDIDATE * k
        self.mlp_extractor = CandidateNetwork(k, self.feature_loc, self.feature_scale,
                                              relative_title=self.relative_title, n_extra=n_extra,
                                              page_peek=self.page_peek)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        self.action_net = nn.Identity()  # the network already gives one logit per action
        if self.ortho_init:
            # Small output weights as for SB3's action_net: every allowed action starts almost equally likely
            lasts = [self.mlp_extractor.head[-1]]
            if self.page_peek:
                lasts.append(self.mlp_extractor.page_head[-1])
            for last in lasts:
                nn.init.orthogonal_(last.weight, gain=0.01)
                nn.init.zeros_(last.bias)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
