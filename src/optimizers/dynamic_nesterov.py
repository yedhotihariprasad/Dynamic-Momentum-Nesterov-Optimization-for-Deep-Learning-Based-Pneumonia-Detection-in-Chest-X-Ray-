import torch
import torch.nn as nn
from torch.optim import Optimizer
import numpy as np

class DynamicNesterov(Optimizer):
    """
    Dynamic Nesterov Accelerated Gradient with adaptive momentum based on
    local Lipschitz continuity and Hessian's spectral norm approximation.
    """

    def __init__(self, params, lr=1e-3, beta_max=0.9, epsilon=1e-8, momentum_estimation_steps=5):
        defaults = dict(lr=lr, beta_max=beta_max, epsilon=epsilon, momentum_estimation_steps=momentum_estimation_steps)
        super(DynamicNesterov, self).__init__(params, defaults)
        self.state = {}

    def _estimate_spectral_norm(self, loss_fn, params, grad_norm):
        """
        Approximate the spectral norm of the Hessian using power iteration.
        """
        # Simple approximation: use gradient norm as proxy for now
        # For full implementation, would need Hessian-vector products
        # This is a simplified version for demonstration
        return grad_norm * 0.1  # Placeholder approximation

    def step(self, closure=None):
        """Performs a single optimization step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            beta_max = group['beta_max']
            epsilon = group['epsilon']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data

                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(p.data)
                if 'prev_grad' not in state:
                    state['prev_grad'] = torch.zeros_like(grad)

                momentum_buffer = state['momentum_buffer']
                prev_grad = state['prev_grad']

                # Compute gradient norm
                grad_norm = torch.norm(grad)

                # Estimate spectral norm (simplified)
                spectral_norm = self._estimate_spectral_norm(None, p, grad_norm)

                # Dynamic momentum coefficient
                beta = min(beta_max, spectral_norm / (grad_norm + epsilon))

                # Nesterov update
                momentum_buffer.mul_(beta).add_(grad, alpha=-lr)
                p.data.add_(momentum_buffer, alpha=beta)
                p.data.add_(grad, alpha=-lr)

                # Store previous gradient
                prev_grad.copy_(grad)

        return loss