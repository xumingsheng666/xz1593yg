import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
import numpy as np

class Expert(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, 
                 activation: str = "gelu", dropout_rate: float = 0.1):
        super().__init__()
        
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            self._get_activation(activation),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            self._get_activation(activation),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim)
        )
        
    def _get_activation(self, activation: str):
        if activation.lower() == "gelu":
            return nn.GELU()
        elif activation.lower() == "relu":
            return nn.ReLU()
        elif activation.lower() == "swish":
            return nn.SiLU()
        else:
            return nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

class TopKGating(nn.Module):
    def __init__(self, input_dim: int, num_experts: int, top_k: int = 2, 
                 noise_epsilon: float = 1e-2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.noise_epsilon = noise_epsilon
        
        self.gate = nn.Linear(input_dim, num_experts)
        self.noise_linear = nn.Linear(input_dim, num_experts)
        
    def forward(self, x: torch.Tensor, training: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (batch_size * seq_len, input_dim)
        gate_logits = self.gate(x)
        
        if training and self.noise_epsilon > 0:
            noise = self.noise_linear(x)
            noise = torch.randn_like(gate_logits) * F.softplus(noise) * self.noise_epsilon
            gate_logits += noise
        
        # Compute top-k gating
        top_k_logits, top_k_indices = torch.topk(gate_logits, self.top_k, dim=-1)
        top_k_gates = F.softmax(top_k_logits, dim=-1)
        
        # Compute load balancing loss
        gates_softmax = F.softmax(gate_logits, dim=-1)
        load_balancing_loss = self._compute_load_balancing_loss(gates_softmax)
        
        return top_k_gates, top_k_indices, load_balancing_loss
    
    def _compute_load_balancing_loss(self, gates: torch.Tensor) -> torch.Tensor:
        # Encourage balanced usage of experts
        mean_gates = gates.mean(dim=0)
        cv_squared = (mean_gates.var() / (mean_gates.mean() ** 2 + 1e-10))
        return cv_squared

class SparseExpertLayer(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_experts: int, 
                 top_k: int = 2, load_balance_weight: float = 0.01):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.load_balance_weight = load_balance_weight
        
        # Gating network
        self.gate = TopKGating(input_dim, num_experts, top_k)
        
        # Expert networks
        self.experts = nn.ModuleList([
            Expert(input_dim, hidden_dim, input_dim) 
            for _ in range(num_experts)
        ])
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        original_shape = x.shape
        batch_size, seq_len, dim = original_shape
        x_flat = x.view(-1, dim)
        
        # Gating
        top_k_gates, top_k_indices, load_loss = self.gate(x_flat, self.training)
        
        # Expert computation
        expert_outputs = []
        for expert in self.experts:
            expert_output = expert(x_flat)
            expert_outputs.append(expert_output)
        expert_outputs = torch.stack(expert_outputs, dim=1)
        
        # Combine expert outputs
        output = torch.zeros_like(x_flat)
        for i in range(self.top_k):
            expert_idx = top_k_indices[:, i]
            gate_weight = top_k_gates[:, i].unsqueeze(-1)
            expert_out = expert_outputs[torch.arange(x_flat.size(0)), expert_idx]
            output += gate_weight * expert_out
        
        output = output.view(original_shape)
        total_loss = self.load_balance_weight * load_loss
        
        return output, total_loss

class HierarchicalMoE(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_coarse_experts: int = 4,
                 num_fine_experts: int = 2, top_k_coarse: int = 2, top_k_fine: int = 1):
        super().__init__()
        self.num_coarse_experts = num_coarse_experts
        self.num_fine_experts = num_fine_experts
        
        # Coarse-level gating
        self.coarse_gate = TopKGating(input_dim, num_coarse_experts, top_k_coarse)
        
        # Fine-level experts for each coarse expert
        self.fine_experts = nn.ModuleList([
            nn.ModuleList([
                Expert(input_dim, hidden_dim, input_dim)
                for _ in range(num_fine_experts)
            ]) for _ in range(num_coarse_experts)
        ])
        
        # Fine-level gating for each coarse expert
        self.fine_gates = nn.ModuleList([
            TopKGating(input_dim, num_fine_experts, top_k_fine)
            for _ in range(num_coarse_experts)
        ])
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        original_shape = x.shape
        x_flat = x.view(-1, x.shape[-1])
        
        # Coarse-level gating
        coarse_gates, coarse_indices, coarse_loss = self.coarse_gate(x_flat, self.training)
        
        output = torch.zeros_like(x_flat)
        total_load_loss = coarse_loss
        
        # For each selected coarse expert
        for k in range(coarse_gates.size(1)):
            coarse_expert_idx = coarse_indices[:, k]
            coarse_weight = coarse_gates[:, k]
            
            # Get fine-level gating for this coarse expert
            fine_gate = self.fine_gates[coarse_expert_idx[0]]  # Assuming batch consistency
            fine_gates, fine_indices, fine_loss = fine_gate(x_flat, self.training)
            
            total_load_loss += fine_loss
            
            # Combine fine experts
            for f in range(fine_gates.size(1)):
                fine_expert_idx = fine_indices[:, f]
                fine_weight = fine_gates[:, f]
                
                # Get expert output
                expert_output = self.fine_experts[coarse_expert_idx[0]][fine_expert_idx[0]](x_flat)
                
                # Combine weights
                combined_weight = (coarse_weight * fine_weight).unsqueeze(-1)
                output += combined_weight * expert_output
        
        output = output.view(original_shape)
        return output, total_load_loss * 0.01

class AdaptiveMoE(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, max_experts: int = 8,
                 min_experts: int = 2, threshold: float = 0.1):
        super().__init__()
        self.max_experts = max_experts
        self.min_experts = min_experts
        self.threshold = threshold
        
        # All possible experts
        self.experts = nn.ModuleList([
            Expert(input_dim, hidden_dim, input_dim)
            for _ in range(max_experts)
        ])
        
        # Adaptive gating
        self.gate = nn.Linear(input_dim, max_experts)
        self.importance_gate = nn.Linear(input_dim, 1)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        original_shape = x.shape
        x_flat = x.view(-1, x.shape[-1])
        
        # Compute gate scores
        gate_logits = self.gate(x_flat)
        gate_probs = F.softmax(gate_logits, dim=-1)
        
        # Compute importance scores
        importance = torch.sigmoid(self.importance_gate(x_flat))
        
        # Adaptive top-k based on importance
        adaptive_k = torch.clamp(
            (importance * (self.max_experts - self.min_experts) + self.min_experts).int(),
            min=self.min_experts,
            max=self.max_experts
        )
        
        # Dynamic expert selection
        output = torch.zeros_like(x_flat)
        load_balancing_loss = torch.tensor(0.0, device=x.device)
        
        for i, k in enumerate(adaptive_k.squeeze()):
            sample_gates = gate_probs[i:i+1]
            top_k_gates, top_k_indices = torch.topk(sample_gates, k.item(), dim=-1)
            top_k_gates = F.softmax(top_k_gates, dim=-1)
            
            sample_output = torch.zeros_like(x_flat[i:i+1])
            for j in range(k.item()):
                expert_idx = top_k_indices[0, j]
                expert_weight = top_k_gates[0, j]
                expert_out = self.experts[expert_idx](x_flat[i:i+1])
                sample_output += expert_weight * expert_out
                
            output[i:i+1] = sample_output
        
        # Compute load balancing loss
        load_balancing_loss = gate_probs.var(dim=0).mean()
        
        output = output.view(original_shape)
        return output, load_balancing_loss * 0.01

class DomainSpecificMoE(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, domain_dims: List[int],
                 experts_per_domain: int = 2):
        super().__init__()
        self.num_domains = len(domain_dims)
        self.experts_per_domain = experts_per_domain
        
        # Domain-specific experts
        self.domain_experts = nn.ModuleDict()
        for i, domain_dim in enumerate(domain_dims):
            domain_experts = nn.ModuleList([
                Expert(domain_dim, hidden_dim, domain_dim)
                for _ in range(experts_per_domain)
            ])
            self.domain_experts[f'domain_{i}'] = domain_experts
        
        # Domain router
        self.domain_router = nn.Linear(input_dim, self.num_domains)
        
        # Expert gating within each domain
        self.expert_gates = nn.ModuleList([
            nn.Linear(domain_dims[i], experts_per_domain)
            for i in range(self.num_domains)
        ])
        
    def forward(self, x: torch.Tensor, domain_features: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        # Route to domains
        domain_weights = F.softmax(self.domain_router(x.view(-1, x.shape[-1])), dim=-1)
        
        output = torch.zeros_like(x)
        total_loss = torch.tensor(0.0, device=x.device)
        
        for domain_idx, domain_feat in enumerate(domain_features):
            if domain_feat is None:
                continue
                
            # Expert selection within domain
            expert_logits = self.expert_gates[domain_idx](domain_feat.view(-1, domain_feat.shape[-1]))
            expert_weights = F.softmax(expert_logits, dim=-1)
            
            domain_output = torch.zeros_like(domain_feat)
            domain_experts = self.domain_experts[f'domain_{domain_idx}']
            
            for expert_idx, expert in enumerate(domain_experts):
                expert_out = expert(domain_feat.view(-1, domain_feat.shape[-1]))
                weight = expert_weights[:, expert_idx].unsqueeze(-1)
                domain_output += weight * expert_out.view(domain_feat.shape)
            
            # Combine with domain weight
            domain_weight = domain_weights[:, domain_idx].view(-1, 1, 1)
            output += domain_weight * domain_output
            
            # Load balancing for this domain
            total_loss += expert_weights.var(dim=0).mean()
        
        return output, total_loss * 0.01 