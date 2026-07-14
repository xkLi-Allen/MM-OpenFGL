import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.hapfl.hapfl_config import get_param
from mm_openfgl.flcore.hapfl._utils import (
    build_scaled_model,
    safe_load_state,
    detach_state_dict,
    weighted_average_state_dict,
    softmax_weights,
    normalize_times,
    allocate_epochs_from_sigma,
)


class _MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class _PPOBuffer:
    def __init__(self, capacity):
        self.capacity = int(capacity)
        self.data = []

    def push(self, item):
        self.data.append(item)
        if len(self.data) > self.capacity:
            self.data.pop(0)

    def clear(self):
        self.data = []

    def __len__(self):
        return len(self.data)


class HAPFLServer(BaseServer):
    """Server for HAPFL with dual-agent adaptive scheduling."""

    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(HAPFLServer, self).__init__(args, global_data, data_dir, message_pool, device, personalized=True)
        self.num_clients = int(args.num_clients)
        self.model_rates = list(get_param(self.args, "hapfl_model_rates"))
        self.model_time_ratios = list(get_param(self.args, "hapfl_model_time_ratios"))
        self.lite_rate = float(get_param(self.args, "hapfl_lite_rate"))
        self.total_intensity = int(get_param(self.args, "hapfl_total_intensity"))
        self.min_epochs = int(get_param(self.args, "hapfl_min_epochs"))
        self.md_max = float(get_param(self.args, "hapfl_md_max"))
        self.clip_eps = float(get_param(self.args, "hapfl_clip_eps"))
        self.gamma = float(get_param(self.args, "hapfl_gamma"))

        # models
        self.lite_model = build_scaled_model(self.task, self.args, self.lite_rate, self.device, client_id=None)
        if self.lite_model is None:
            self.lite_model = self.task.model
        self.lite_model = self.lite_model.to(self.device)

        self.local_models = []
        for rate in self.model_rates:
            model = build_scaled_model(self.task, self.args, float(rate), self.device, client_id=None)
            if model is None:
                model = copy.deepcopy(self.task.model)
            self.local_models.append(model.to(self.device))

        # RL-like controllers
        state_dim = self.num_clients
        self.actor1 = _MLP(state_dim, self.num_clients * len(self.model_rates)).to(self.device)
        self.critic1 = _MLP(state_dim, 1).to(self.device)
        self.actor2 = _MLP(state_dim, self.num_clients).to(self.device)
        self.critic2 = _MLP(state_dim, 1).to(self.device)

        self.opt_actor1 = torch.optim.Adam(self.actor1.parameters(), lr=float(get_param(self.args, "hapfl_actor_lr")))
        self.opt_critic1 = torch.optim.Adam(self.critic1.parameters(), lr=float(get_param(self.args, "hapfl_critic_lr")))
        self.opt_actor2 = torch.optim.Adam(self.actor2.parameters(), lr=float(get_param(self.args, "hapfl_actor_lr")))
        self.opt_critic2 = torch.optim.Adam(self.critic2.parameters(), lr=float(get_param(self.args, "hapfl_critic_lr")))

        buffer_size = int(get_param(self.args, "hapfl_buffer_size"))
        self.buffer1 = _PPOBuffer(buffer_size)
        self.buffer2 = _PPOBuffer(buffer_size)
        self.batch_size = int(get_param(self.args, "hapfl_batch_size"))

        # state tracking
        self.last_assess_time = {cid: 1.0 for cid in range(self.num_clients)}
        self.model_size_map = {cid: 0 for cid in range(self.num_clients)}
        self.epoch_map = {cid: int(self.args.num_epochs) for cid in range(self.num_clients)}
        self._pending_actions1 = {}
        self._pending_actions2 = {}
        self._pending_logprob1 = None
        self._pending_logprob2 = None
        self._pending_clients = []
        self._pending_state = None

    def _state_tensor(self):
        times = [self.last_assess_time.get(cid, 1.0) for cid in range(self.num_clients)]
        normed = normalize_times(times)
        return torch.tensor(normed, dtype=torch.float32, device=self.device)

    def _select_model_sizes(self, state, sampled_clients):
        logits = self.actor1(state).view(self.num_clients, len(self.model_rates))
        actions = {}
        logprob = 0.0
        for cid in sampled_clients:
            dist = torch.distributions.Categorical(logits=logits[cid])
            action = dist.sample()
            actions[cid] = int(action.item())
            logprob = logprob + dist.log_prob(action)
        return actions, logprob

    def _select_epochs(self, state, sampled_clients):
        logits = self.actor2(state)
        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask[sampled_clients] = True
        masked_logits = logits.clone()
        masked_logits[~mask] = -1e9
        sigma = F.softmax(masked_logits, dim=0)
        sigmas = [float(sigma[cid].item()) for cid in sampled_clients]
        epochs = allocate_epochs_from_sigma(sigmas, self.total_intensity, self.min_epochs)
        logprob = torch.log(sigma[mask] + 1e-12).sum()
        return {cid: ep for cid, ep in zip(sampled_clients, epochs)}, logprob

    def _update_actor_critic(self, actor, critic, opt_actor, opt_critic, buffer, compute_logprob):
        if len(buffer) < self.batch_size:
            return
        batch = buffer.data[-self.batch_size:]
        for state, action_info, old_logprob, reward in batch:
            value = critic(state)
            advantage = (reward - value.detach()).squeeze()

            logprob = compute_logprob(state, action_info)
            ratio = torch.exp(logprob - old_logprob.detach())
            clipped = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps)
            actor_loss = -torch.min(ratio * advantage, clipped * advantage)

            critic_loss = F.mse_loss(value.squeeze(), reward)

            opt_actor.zero_grad()
            actor_loss.backward()
            opt_actor.step()

            opt_critic.zero_grad()
            critic_loss.backward()
            opt_critic.step()

    def _compute_logprob_sizes(self, state, actions):
        logits = self.actor1(state).view(self.num_clients, len(self.model_rates))
        logprob = 0.0
        for cid, act in actions.items():
            dist = torch.distributions.Categorical(logits=logits[cid])
            logprob = logprob + dist.log_prob(torch.tensor(act, device=self.device))
        return logprob

    def _compute_logprob_epochs(self, state, epoch_map):
        logits = self.actor2(state)
        mask = torch.zeros_like(logits, dtype=torch.bool)
        for cid in epoch_map:
            mask[cid] = True
        masked_logits = logits.clone()
        masked_logits[~mask] = -1e9
        sigma = F.softmax(masked_logits, dim=0)
        logprob = torch.log(sigma[mask] + 1e-12).sum()
        return logprob

    def _aggregate_models(self, sampled_clients):
        lite_states = []
        local_states = {sid: [] for sid in range(len(self.local_models))}
        entropies = []
        accuracies = []

        for cid in sampled_clients:
            msg = self.message_pool.get(f"client_{cid}", {})
            if "lite_weight" in msg:
                lite_states.append(msg["lite_weight"])
            size_id = msg.get("model_size_id", None)
            if size_id is not None and "weight" in msg:
                local_states[size_id].append(msg["weight"])
            entropies.append(float(msg.get("entropy", 0.0)))
            accuracies.append(float(msg.get("accuracy", 0.0)))

        if lite_states:
            w_entropy = softmax_weights(entropies, self.device)
            w_acc = softmax_weights(accuracies, self.device)
            weights = [(e + a) / 2.0 for e, a in zip(w_entropy, w_acc)]
            lite_state = weighted_average_state_dict(lite_states, weights, self.device)
            if lite_state is not None:
                safe_load_state(self.lite_model, lite_state)

        for size_id, states in local_states.items():
            if not states:
                continue
            weights = [1.0 / len(states) for _ in states]
            merged = weighted_average_state_dict(states, weights, self.device)
            if merged is not None:
                safe_load_state(self.local_models[size_id], merged)

    def execute(self):
        sampled_clients = self.message_pool.get("sampled_clients", [])
        if not sampled_clients:
            return

        # collect stats
        assess_times = []
        avg_epoch_times = []
        train_times = []

        for cid in sampled_clients:
            msg = self.message_pool.get(f"client_{cid}", {})
            assess_time = float(msg.get("assessment_time", 1.0))
            train_time = float(msg.get("train_time", 1.0))
            epochs = max(1, int(msg.get("epochs", 1)))
            self.last_assess_time[cid] = assess_time

            assess_times.append(assess_time)
            avg_epoch_times.append(train_time / max(epochs, 1))
            train_times.append(train_time)

        # rewards
        if avg_epoch_times:
            reward1 = self.md_max - (max(avg_epoch_times) / max(min(avg_epoch_times), 1e-6))
        else:
            reward1 = 0.0
        reward2 = (min(train_times) - max(train_times)) if train_times else 0.0

        # controller update (use actions issued in send_message)
        state = self._pending_state if self._pending_state is not None else self._state_tensor()
        actions1 = self._pending_actions1 or {}
        actions2 = self._pending_actions2 or {}
        logprob1 = self._pending_logprob1 if self._pending_logprob1 is not None else torch.tensor(0.0, device=self.device)
        logprob2 = self._pending_logprob2 if self._pending_logprob2 is not None else torch.tensor(0.0, device=self.device)

        self.buffer1.push((state.detach(), actions1, logprob1.detach(), torch.tensor(reward1, device=self.device)))
        self.buffer2.push((state.detach(), actions2, logprob2.detach(), torch.tensor(reward2, device=self.device)))

        self._update_actor_critic(self.actor1, self.critic1, self.opt_actor1, self.opt_critic1, self.buffer1, self._compute_logprob_sizes)
        self._update_actor_critic(self.actor2, self.critic2, self.opt_actor2, self.opt_critic2, self.buffer2, self._compute_logprob_epochs)

        # aggregation
        self._aggregate_models(sampled_clients)

        # keep server task model as lite model for evaluation compatibility
        self.task.load_custom_model(self.lite_model)

    def send_message(self):
        sampled_clients = self.message_pool.get("sampled_clients", [])
        if sampled_clients:
            state = self._state_tensor()
            actions1, logprob1 = self._select_model_sizes(state, sampled_clients)
            actions2, logprob2 = self._select_epochs(state, sampled_clients)

            for cid in sampled_clients:
                if cid in actions1:
                    self.model_size_map[cid] = actions1[cid]
                if cid in actions2:
                    self.epoch_map[cid] = actions2[cid]

            self._pending_actions1 = actions1
            self._pending_actions2 = actions2
            self._pending_logprob1 = logprob1
            self._pending_logprob2 = logprob2
            self._pending_clients = list(sampled_clients)
            self._pending_state = state.detach()

        local_models_state = {idx: detach_state_dict(m) for idx, m in enumerate(self.local_models)}
        self.message_pool["server"] = {
            "lite_model": detach_state_dict(self.lite_model),
            "local_models": local_models_state,
            "model_size_map": self.model_size_map,
            "epoch_map": self.epoch_map,
        }
