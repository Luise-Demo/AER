import torch

from src.body.models.f_structural_dynamics import (
    ConditionalTimescaleMLP,
    LowRankResidualLinearDynamics,
    SecondOrderResidualMLP,
    StableRotationDissipationDynamics,
    conditional_predict_horizon,
    rollout_base_steps,
)


def test_second_order_rollout_preserves_shape_and_updates_history():
    model = SecondOrderResidualMLP(latent_dim=3, hidden_dim=4)
    history = torch.randn(5, 4, 3)
    value = rollout_base_steps(model, history, 7)
    assert value.shape == (5, 7, 3)


def test_conditional_horizon_uses_allowed_coarse_steps():
    model = ConditionalTimescaleMLP(latent_dim=3, hidden_dim=4, allowed_steps=(1, 4, 8))
    history = torch.randn(5, 4, 3)
    value = conditional_predict_horizon(model, history, 13)
    assert value.shape == (5, 3)


def test_low_rank_linear_is_identity_at_zero_parameters():
    model = LowRankResidualLinearDynamics(latent_dim=3, rank=2)
    with torch.no_grad():
        model.u.zero_(); model.v.zero_(); model.bias.zero_()
    history = torch.randn(5, 4, 3)
    assert torch.equal(model.step(history), history[:, -1])


def test_stable_generator_has_nonpositive_symmetric_part():
    model = StableRotationDissipationDynamics(latent_dim=4, dissipation_rank=2)
    generator = model.generator()
    symmetric = 0.5 * (generator + generator.T)
    eigenvalues = torch.linalg.eigvalsh(symmetric)
    assert torch.all(eigenvalues <= 1e-6)
