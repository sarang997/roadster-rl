"""Direct PPO: preserve the learned approach and learn a separate released actor."""

import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn


class RecoveryPolicy(ActorCriticPolicy):
    """One checkpoint, routed by the physical release flag in observation v4."""

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        # Freeze both the ground means and the exploration distribution.
        self.mlp_extractor.policy_net.requires_grad_(False)
        self.action_net.requires_grad_(False)
        self.log_std.requires_grad_(False)
        self.air_actor = nn.Sequential(
            nn.Linear(42, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 9),
        )
        self.air_std_log = nn.Parameter(
            torch.tensor([-1.8, -1.9, -2.0, -1.5, -1.4, -1.0, -1.5, -1.5, -2.0])
        )
        with torch.no_grad():
            # Start inside the usable lift interval. No prescribed control
            # sequence: PPO learns all nine outputs, including rollout pedals.
            nn.init.orthogonal_(self.air_actor[-1].weight, gain=0.01)
            self.air_actor[-1].bias.copy_(
                torch.tensor([-0.15, 0.0, -0.17, -0.25, -0.85, 0.0, 0.0, 0.0, -0.2])
            )
        self.optimizer = self.optimizer_class(
            [p for p in self.parameters() if p.requires_grad],
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )

    def _ground_distribution(self, features):
        return self.action_net(self.mlp_extractor.forward_actor(features)), self.log_std

    def get_distribution(self, obs):
        features = self.extract_features(obs)
        released = features[:, 20:21] > 0.5
        ground, ground_std = self._ground_distribution(features)
        air = self.air_actor(features)
        # Bound the mean just outside the throttle range so inference can
        # shut off completely and exploration can still reach positive lift.
        lift = 1.10 * air[:, 4:5].sigmoid() - 0.05
        mean = torch.where(
            released, torch.cat((air[:, :4], lift, air[:, 5:]), dim=1), ground
        )
        air_std = torch.cat(
            (
                self.air_std_log[:4],
                self.air_std_log[4:5].clamp(min=-2.3),
                self.air_std_log[5:],
            )
        )
        log_std = torch.where(released, air_std, ground_std)
        return self.action_dist.proba_distribution(mean, log_std)

    def forward(self, obs, deterministic=False):
        distribution = self.get_distribution(obs)
        actions = distribution.get_actions(deterministic=deterministic)
        return actions, self.predict_values(obs), distribution.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        distribution = self.get_distribution(obs)
        return (
            self.predict_values(obs),
            distribution.log_prob(actions),
            distribution.entropy(),
        )


def enable_recovery(model):
    """Migrate once, between PPO batches. Subsequent loads restore both actors."""
    if isinstance(model.policy, RecoveryPolicy):
        return
    old = model.policy
    policy = RecoveryPolicy(
        model.observation_space,
        model.action_space,
        model.lr_schedule,
        **model.policy_kwargs,
    ).to(model.device)
    # Retain the original actor and critic. Only the new flight branch is fresh.
    state = policy.state_dict()
    state.update(old.state_dict())
    policy.load_state_dict(state)
    model.policy_class = RecoveryPolicy
    model.policy = policy


class EfficiencyPolicy(RecoveryPolicy):
    """Learn flat-road jet corrections without rewriting the ramp actor."""

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.road_delta = nn.Linear(42, 5)
        nn.init.zeros_(self.road_delta.weight)
        nn.init.zeros_(self.road_delta.bias)
        self.road_std_delta = nn.Parameter(torch.zeros(5))
        self.optimizer.add_param_group(
            {"params": [*self.road_delta.parameters(), self.road_std_delta]}
        )

    def _ground_distribution(self, features):
        from .env import PAD_DISTANCE

        mean, std_log = super()._ground_distribution(features)
        # Target offset encodes the distance to the ramp even on custom tracks.
        # Leave the last 3 m for the original actor to load the front axle.
        flat = (
            (features[:, 36:37] > 0.5)
            & (features[:, 19:20] <= 0)
            & (50 * features[:, 22:23] + PAD_DISTANCE > 3)
        )
        jets = mean[:, 4:] + flat * self.road_delta(features)
        noise = std_log[4:] + flat * self.road_std_delta.clamp(-3.0, 1.0)
        return (
            torch.cat((mean[:, :4], jets), dim=1),
            torch.cat((std_log[:4].expand_as(mean[:, :4]), noise), dim=1),
        )


def enable_efficiency(model):
    """Keep learned weights and Adam moments when adding the road parameters."""
    if isinstance(model.policy, EfficiencyPolicy):
        return
    enable_recovery(model)
    old = model.policy
    policy = EfficiencyPolicy(
        model.observation_space,
        model.action_space,
        model.lr_schedule,
        **model.policy_kwargs,
    ).to(model.device)
    policy.load_state_dict({**policy.state_dict(), **old.state_dict()})
    optimizer = old.optimizer.state_dict()
    optimizer["param_groups"].append(policy.optimizer.state_dict()["param_groups"][1])
    policy.optimizer.load_state_dict(optimizer)
    model.policy_class = EfficiencyPolicy
    model.policy = policy
