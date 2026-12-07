import math
from typing import Any, Dict, Optional, Tuple, Union

import gymnasium as gym
import torch
import torch.nn as nn
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import Schedule


def _can_use_bf16(flag: bool) -> bool:
    return bool(flag and torch.cuda.is_available() and torch.cuda.is_bf16_supported())


class ClusterFeaturesExtractor(BaseFeaturesExtractor):
    """
    Извлечение признаков кластера для гетерогенных нод, очереди задач и глобального контекста.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 256,
        node_emb_dim: int = 64,
        job_emb_dim: int = 64,
        global_emb_dim: int = 32,
        gpu_emb_dim: int = 8,
        org_emb_dim: int = 8,
        n_gpu_models: int = 6,
        n_orgs: int = 69,
        use_bf16: bool = True,
    ) -> None:
        super().__init__(observation_space, features_dim=features_dim)

        self.node_emb_dim = int(node_emb_dim)
        self.job_emb_dim = int(job_emb_dim)
        self.global_emb_dim = int(global_emb_dim)
        self.n_gpu_models = max(1, int(n_gpu_models))
        self.n_orgs = max(0, int(n_orgs))
        self.use_bf16 = _can_use_bf16(use_bf16)

        node_feat_dim = int(observation_space["node_features"].shape[-1])
        job_feat_dim = int(observation_space["job_features"].shape[-1])
        global_feat_dim = int(observation_space["global_features"].shape[-1])

        self.gpu_emb = nn.Embedding(self.n_gpu_models, gpu_emb_dim)
        self.org_emb = nn.Embedding(self.n_orgs + 1, org_emb_dim)

        self.node_encoder = nn.Sequential(
            nn.Linear(node_feat_dim + gpu_emb_dim, self.node_emb_dim),
            nn.LayerNorm(self.node_emb_dim),
            nn.GELU(),
            nn.Linear(self.node_emb_dim, self.node_emb_dim),
            nn.GELU(),
        )

        self.job_encoder = nn.Sequential(
            nn.Linear(job_feat_dim + gpu_emb_dim + org_emb_dim, self.job_emb_dim),
            nn.LayerNorm(self.job_emb_dim),
            nn.GELU(),
            nn.Linear(self.job_emb_dim, self.job_emb_dim),
            nn.GELU(),
        )

        self.global_encoder = nn.Sequential(
            nn.Linear(global_feat_dim, self.global_emb_dim),
            nn.LayerNorm(self.global_emb_dim),
            nn.GELU(),
        )

        # head_job_emb + job_mean + node_mean + target_node_mean + target_avail_ratio(1) + global_emb
        self.query_dim = self.job_emb_dim * 2 + self.node_emb_dim * 2 + 1 + self.global_emb_dim
        self.final_mlp = nn.Sequential(
            nn.Linear(self.query_dim, features_dim),
            nn.LayerNorm(features_dim),
            nn.GELU(),
        )

    def forward_structured(
        self, obs: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = obs["node_features"].device
        amp_enabled = self.use_bf16 and dev.type == "cuda"

        node_gpu_idx = obs["node_gpu_model"].long().clamp(0, self.n_gpu_models - 1)
        job_gpu_idx = obs["job_gpu_model"].long().clamp(0, self.n_gpu_models - 1)
        job_org_idx = obs["job_org"].long().clamp(0, self.n_orgs)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            node_gpu_vec = self.gpu_emb(node_gpu_idx)
            node_in = torch.cat([obs["node_features"].float(), node_gpu_vec], dim=-1)
            node_embs = self.node_encoder(node_in)  # (B, N, node_emb_dim)

            job_in = torch.cat(
                [
                    obs["job_features"].float(),
                    self.gpu_emb(job_gpu_idx),
                    self.org_emb(job_org_idx),
                ],
                dim=-1,
            )
            job_embs = self.job_encoder(job_in)  # (B, M, job_emb_dim)
            global_emb = self.global_encoder(obs["global_features"].float())

        node_embs_fp32 = node_embs.float()
        job_embs_fp32 = job_embs.float()
        global_emb_fp32 = global_emb.float()

        node_mask = obs["node_mask"].float().unsqueeze(-1)
        node_mean = (node_embs_fp32 * node_mask).sum(dim=1) / node_mask.sum(dim=1).clamp(min=1.0)

        job_mask = obs["job_mask"].float().unsqueeze(-1)
        job_mean = (job_embs_fp32 * job_mask).sum(dim=1) / job_mask.sum(dim=1).clamp(min=1.0)
        head_mask = job_mask[:, 0, :]
        head_job_emb = job_embs_fp32[:, 0, :] * head_mask

        head_gpu_idx = job_gpu_idx[:, 0].unsqueeze(1)
        is_target_model = (node_gpu_idx == head_gpu_idx).float().unsqueeze(-1)
        head_valid = head_mask.unsqueeze(1)

        target_active_mask = node_mask * is_target_model * head_valid
        target_active_count = target_active_mask.sum(dim=1)
        target_total_count = (is_target_model * head_valid).sum(dim=1).clamp(min=1.0)

        target_node_mean = (node_embs_fp32 * target_active_mask).sum(dim=1) / target_active_count.clamp(min=1.0)
        target_avail_ratio = target_active_count / target_total_count

        query_ctx = torch.cat(
            [head_job_emb, job_mean, node_mean, target_node_mean, target_avail_ratio, global_emb_fp32],
            dim=-1,
        )
        critic_ctx = self.final_mlp(query_ctx)
        return node_embs, query_ctx, critic_ctx

    def forward(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        _, _, critic_ctx = self.forward_structured(obs)
        return critic_ctx


class PointerAttentionPolicy(MaskableActorCriticPolicy):
    """
    Actor-Critic политика с Pointer-Attention-головой и прямым скором по нодам
    """

    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        lr_schedule: Schedule,
        attn_dim: int = 64,
        use_bf16: bool = True,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self.attn_dim = int(attn_dim)
        self.use_bf16 = _can_use_bf16(use_bf16)
        super().__init__(observation_space, action_space, lr_schedule, *args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = nn.Identity()

    def _build(self, lr_schedule: Schedule) -> None:
        self._build_mlp_extractor()

        assert isinstance(self.features_extractor, ClusterFeaturesExtractor), (
        )
        query_dim = self.features_extractor.query_dim
        node_emb_dim = self.features_extractor.node_emb_dim
        critic_in_dim = self.features_dim

        self.q_proj = nn.Linear(query_dim, self.attn_dim)
        self.k_proj = nn.Linear(node_emb_dim, self.attn_dim)
        self.node_score_head = nn.Linear(node_emb_dim, 1)
        self.delay_head = nn.Linear(query_dim, 1)

        self.action_net = nn.Identity()

        self.critic_mlp = nn.Sequential(
            nn.Linear(critic_in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        self.value_net = nn.Linear(64, 1)

        if self.ortho_init:
            for module in (
                self.q_proj,
                self.k_proj,
                self.node_score_head,
                self.delay_head,
                self.critic_mlp,
            ):
                self.init_weights(module, gain=math.sqrt(2))
            self.init_weights(self.value_net, gain=1.0)

        nn.init.constant_(self.delay_head.bias, -2.0)

        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )

    def _get_action_dist_from_obs(
        self,
        obs: Dict[str, torch.Tensor],
        action_masks: Optional[Union[torch.Tensor, Any]] = None,
    ) -> Tuple[Any, torch.Tensor]:
        node_embs, query_ctx, critic_ctx = self.features_extractor.forward_structured(obs)
        amp_enabled = self.use_bf16 and node_embs.device.type == "cuda"

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            q = self.q_proj(query_ctx)  # (B, attn_dim)
            k = self.k_proj(node_embs)  # (B, N, attn_dim)
            attn_logits = torch.bmm(k, q.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.attn_dim)
            node_logits = attn_logits + self.node_score_head(node_embs).squeeze(-1)
            delay_logit = self.delay_head(query_ctx)  # (B, 1)

        logits = torch.cat([node_logits.float(), delay_logit.float()], dim=-1)
        distribution = self.action_dist.proba_distribution(action_logits=logits)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        return distribution, critic_ctx

    def forward(
        self,
        obs: Dict[str, torch.Tensor],
        deterministic: bool = False,
        action_masks: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution, critic_ctx = self._get_action_dist_from_obs(obs, action_masks=action_masks)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(self.critic_mlp(critic_ctx)).float()
        actions = actions.reshape((-1, *self.action_space.shape))
        return actions, values, log_prob

    def evaluate_actions(
        self,
        obs: Dict[str, torch.Tensor],
        actions: torch.Tensor,
        action_masks: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        distribution, critic_ctx = self._get_action_dist_from_obs(obs, action_masks=action_masks)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(self.critic_mlp(critic_ctx)).float()
        entropy = distribution.entropy()
        return values, log_prob, entropy

    def get_distribution(
        self,
        obs: Dict[str, torch.Tensor],
        action_masks: Optional[Any] = None,
    ) -> Any:
        distribution, _ = self._get_action_dist_from_obs(obs, action_masks=action_masks)
        return distribution

    def predict_values(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        _, _, critic_ctx = self.features_extractor.forward_structured(obs)
        return self.value_net(self.critic_mlp(critic_ctx)).float()

    def _predict(
        self,
        observation: Dict[str, torch.Tensor],
        deterministic: bool = False,
        action_masks: Optional[Any] = None,
    ) -> torch.Tensor:
        distribution = self.get_distribution(observation, action_masks=action_masks)
        if not deterministic:
            return distribution.get_actions(deterministic=False)

        probs = distribution.distribution.probs
        delay_prob = probs[:, -1]
        best_nodes = torch.argmax(probs[:, :-1], dim=-1)
        delay_idx = torch.full_like(best_nodes, probs.shape[-1] - 1)
        actions = torch.where(delay_prob > 0.5, delay_idx, best_nodes)
        return actions.reshape((-1, *self.action_space.shape))