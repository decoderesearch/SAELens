import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from sparsify import SparseCoder, SparseCoderConfig

from sae_lens.registry import (
    SAE_TRAINING_CLASS_REGISTRY,
    get_sae_class,
    get_sae_training_class,
)
from sae_lens.saes.sae import SAE, TrainStepInput
from sae_lens.saes.topk_sae import (
    TopK,
    TopKSAE,
    TopKTrainingSAE,
    TopKTrainingSAEConfig,
    act_times_W_dec,
)
from sae_lens.training.activation_scaler import ActivationScaler
from tests.helpers import (
    assert_close,
    assert_not_close,
    build_sae_training_cfg_for_arch,
    build_topk_sae_cfg,
    build_topk_sae_training_cfg,
    correlated_activations,
    random_params,
    run_training_forward_pass_with_cache,
)


@pytest.mark.parametrize(
    "architecture", ["topk", "batchtopk", "abstopk", "matryoshka_batchtopk"]
)
def test_zero_aux_loss_coefficient_skips_dead_neuron_check(architecture: str):
    sae_class, _ = get_sae_training_class(architecture)
    cfg = build_sae_training_cfg_for_arch(
        architecture, d_in=8, d_sae=16, k=2, use_matryoshka_aux_loss=True
    )
    assert isinstance(cfg, TopKTrainingSAEConfig)
    cfg.aux_loss_coefficient = 0.0
    sae = sae_class(cfg)
    dead_mask = torch.ones(cfg.d_sae, dtype=torch.bool)
    step_input = TrainStepInput(
        sae_in=torch.randn(4, cfg.d_in),
        dead_neuron_mask=dead_mask,
        coefficients={},
        n_training_steps=0,
        is_logging_step=False,
    )

    with patch.object(dead_mask, "sum", side_effect=AssertionError("read dead mask")):
        output = sae.training_forward_pass(step_input)

    aux_loss = output.losses["auxiliary_reconstruction_loss"]
    assert_close(aux_loss, output.sae_out.new_zeros(()))
    assert not aux_loss.requires_grad


def test_TopKTrainingSAE_topk_aux_loss_matches_unnormalized_sparsify_implementation():
    d_in = 128
    d_sae = 192
    k = 26
    cfg = build_topk_sae_training_cfg(
        d_in=d_in,
        d_sae=d_sae,
        k=k,
        apply_b_dec_to_input=True,
    )

    sae = TopKTrainingSAE(cfg)
    # Note: sparsify adds b_dec to the aux loss reconstruction (deviating from the
    # paper's formula ê = W_dec z), while sae_lens does not. Both implementations
    # agree when b_dec = 0, so we leave b_dec at its default zero initialization.
    # raised in https://github.com/EleutherAI/sparsify/issues/132
    sparse_coder_sae = SparseCoder(
        d_in=d_in, cfg=SparseCoderConfig(num_latents=d_sae, k=26)
    )

    with torch.no_grad():
        # increase b_enc so all features are likely above 0
        # sparsify includes a relu() in their pre_acts, but
        # this is not something we need to try to replicate.
        sae.b_enc.data = sae.b_enc + 100.0
        # make sure all params are the same
        sparse_coder_sae.encoder.weight.data = sae.W_enc.T
        sparse_coder_sae.encoder.bias.data = sae.b_enc
        sparse_coder_sae.b_dec.data = sae.b_dec
        sparse_coder_sae.W_dec.data = sae.W_dec  # type: ignore

    dead_neuron_mask = torch.randn(d_sae) > 0.1
    input_acts = torch.randn(200, d_in)
    input_var = (input_acts - input_acts.mean(0)).pow(2).sum()

    sae_out = sae.training_forward_pass(
        step_input=TrainStepInput(
            sae_in=input_acts,
            dead_neuron_mask=dead_neuron_mask,
            coefficients={},
            n_training_steps=0,
            is_logging_step=False,
        ),
    )
    comparison_sae_out = sparse_coder_sae.forward(
        input_acts, dead_mask=dead_neuron_mask
    )
    comparison_aux_loss = comparison_sae_out.auxk_loss.detach().item()

    normalization = input_var / input_acts.shape[0]
    raw_aux_loss = sae_out.losses["auxiliary_reconstruction_loss"].item()  # type: ignore
    norm_aux_loss = raw_aux_loss / normalization
    assert norm_aux_loss == pytest.approx(comparison_aux_loss, abs=3e-2)


@pytest.mark.parametrize("rescale_acts_by_decoder_norm", [True, False])
def test_topk_aux_loss_does_not_use_b_dec_in_reconstruction(
    rescale_acts_by_decoder_norm: bool,
):
    d_in = 8
    d_sae = 12
    k = 4
    batch_size = 10

    cfg = build_topk_sae_training_cfg(
        d_in=d_in,
        d_sae=d_sae,
        k=k,
        rescale_acts_by_decoder_norm=rescale_acts_by_decoder_norm,
        device="cpu",
    )
    sae = TopKTrainingSAE(cfg)
    random_params(sae)
    # Set a large non-zero b_dec to make any b_dec leakage obvious
    sae.b_dec.data = torch.randn(d_in) * 10.0

    sae_in = torch.randn(batch_size, d_in)
    hidden_pre = sae_in @ sae.W_enc + sae.b_enc
    if rescale_acts_by_decoder_norm:
        hidden_pre = hidden_pre * sae.W_dec.norm(dim=-1)
    acts = sae.activation_fn(hidden_pre)
    sae_out = sae.decode(acts)

    dead_neuron_mask = torch.ones(d_sae, dtype=torch.bool)

    sae.zero_grad()
    loss = sae.calculate_topk_aux_loss(sae_in, sae_out, hidden_pre, dead_neuron_mask)
    loss.backward()

    # b_dec is detached in the residual and not used in recons, so it should get
    # no gradient from the aux loss. This would fail if b_dec were added to recons.
    assert sae.b_dec.grad is None or sae.b_dec.grad.abs().sum() == pytest.approx(
        0.0, abs=1e-7
    )


@pytest.mark.parametrize(
    "normalize_activations", ["constant_norm_rescale", "layer_norm"]
)
@pytest.mark.parametrize(
    "architecture",
    [
        arch
        for arch, (_, cfg_class) in SAE_TRAINING_CLASS_REGISTRY.items()
        if issubclass(cfg_class, TopKTrainingSAEConfig)
    ],
)
def test_topk_based_training_configs_reject_run_time_activation_normalization(
    architecture: str, normalize_activations: str
):
    with pytest.raises(ValueError, match="not supported for training TopK-based SAEs"):
        build_sae_training_cfg_for_arch(
            architecture, normalize_activations=normalize_activations
        )
    # inference TopK SAEs still support these modes, e.g. for loading pretrained SAEs
    TopKSAE(build_topk_sae_cfg(normalize_activations=normalize_activations))


def test_TopKSAE_save_and_load_from_pretrained(tmp_path: Path) -> None:
    cfg = build_topk_sae_cfg(k=30)
    model_path = str(tmp_path)
    sae = TopKSAE(cfg)
    random_params(sae)

    sae_state_dict = sae.state_dict()
    sae.save_model(model_path)

    assert os.path.exists(model_path)

    sae_loaded = SAE.load_from_pretrained(model_path, device="cpu")
    assert isinstance(sae_loaded, TopKSAE)

    sae_loaded_state_dict = sae_loaded.state_dict()

    # check state_dict matches the original
    for key in sae.state_dict():
        assert_close(
            sae_state_dict[key],
            sae_loaded_state_dict[key],
        )

    sae_in = torch.randn(10, cfg.d_in, device=cfg.device)
    sae_out_1 = sae(sae_in)
    sae_out_2 = sae_loaded(sae_in)
    assert_close(sae_out_1, sae_out_2)


@pytest.mark.parametrize("rescale_acts_by_decoder_norm", [True, False])
def test_TopKTrainingSAE_save_and_load_inference_sae(
    rescale_acts_by_decoder_norm: bool,
    tmp_path: Path,
) -> None:
    # Create a training SAE with specific parameter values
    cfg = build_topk_sae_training_cfg(
        device="cpu", k=30, rescale_acts_by_decoder_norm=rescale_acts_by_decoder_norm
    )
    training_sae = TopKTrainingSAE(cfg)
    random_params(training_sae)

    # Save original state for comparison
    original_W_enc = training_sae.W_enc.data.clone()
    original_W_dec = training_sae.W_dec.data.clone()
    original_b_enc = training_sae.b_enc.data.clone()
    original_b_dec = training_sae.b_dec.data.clone()

    # Save as inference model
    model_path = str(tmp_path)
    training_sae.save_inference_model(model_path)

    assert os.path.exists(model_path)

    # Load as inference SAE
    inference_sae = SAE.load_from_disk(model_path, device="cpu")

    # Should be loaded as TopKSAE
    assert isinstance(inference_sae, TopKSAE)

    # Check that all parameters match
    if rescale_acts_by_decoder_norm:
        assert_not_close(inference_sae.W_dec, original_W_dec)
        assert_close(
            inference_sae.W_dec.norm(dim=-1),
            torch.ones_like(inference_sae.b_enc),
        )
        assert_not_close(inference_sae.W_enc, original_W_enc)
        assert_not_close(inference_sae.b_enc, original_b_enc)
    else:
        assert_close(inference_sae.W_dec, original_W_dec)
        assert_close(inference_sae.W_enc, original_W_enc)
        assert_close(inference_sae.b_enc, original_b_enc)
    assert_close(inference_sae.b_dec, original_b_dec)

    # Check that the k parameter is correctly preserved in the config
    assert inference_sae.cfg.k == cfg.k

    # Verify forward pass gives same results
    sae_in = torch.randn(10, cfg.d_in, device="cpu")

    # Get output from training SAE
    training_feature_acts, _ = training_sae.encode_with_hidden_pre(sae_in)
    training_sae_out = training_sae.decode(training_feature_acts)

    # Get output from inference SAE
    inference_feature_acts = inference_sae.encode(sae_in)
    inference_sae_out = inference_sae.decode(inference_feature_acts)

    # Should produce identical outputs
    assert_close(
        training_feature_acts.to_dense(), inference_feature_acts, rtol=1e-4, atol=1e-4
    )
    assert_close(training_sae_out, inference_sae_out, rtol=1e-4, atol=1e-4)

    # Test the full forward pass
    training_full_out = training_sae(sae_in)
    inference_full_out = inference_sae(sae_in)
    assert_close(training_full_out, inference_full_out, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("num_dims", [1, 2, 3, 4, 5])
def test_topK_sparse_activations(num_dims: bool):
    # Validate that the sparse top-K intermediate output (COO format)
    # we use to accelerate the decoder matches the dense top-K output.
    dims = (np.arange(1, num_dims + 1) + 3).tolist()
    dims[-1] = 1024
    for k in [1, 10, 100, 1000]:
        topk_sparse = TopK(k, use_sparse_activations=True)
        topk_dense = TopK(k, use_sparse_activations=False)
        x = torch.randn(*dims) + 50.0
        sparse_x = topk_sparse(x)
        assert sparse_x.is_sparse
        sparse_x = sparse_x.to_dense()
        dense_x = topk_dense(x)
        assert_close(dense_x, sparse_x)


@pytest.mark.parametrize("num_dims", [1, 2, 3, 4, 5])
def test_topK_activation_sparse_mm(num_dims: int):
    # Validate that our decoder produces the same output when using the sparse intermediates
    # as when using the dense intermediates.
    d_in = 128
    d_sae = 1024
    dims = (np.arange(1, num_dims + 1) + 3).tolist()
    dims[-1] = d_sae

    cfg = build_topk_sae_training_cfg(
        d_in=d_in,
        d_sae=d_sae,
        k=26,
    )

    sae = TopKTrainingSAE(cfg)

    with torch.no_grad():
        # increase b_enc so all features are likely above 0
        # sparsify includes a relu() in their pre_acts, but
        # this is not something we need to try to replicate.
        sae.b_enc.data = sae.b_enc + 100.0

    for k in [1, 10, 100, 1000]:
        topk_sparse = TopK(k, use_sparse_activations=True)
        topk_dense = TopK(k, use_sparse_activations=False)
        x = torch.randn(*dims) + 50.0
        sparse_x = topk_sparse(x)
        sae_out_sparse = sae.decode(sparse_x)
        dense_x = topk_dense(x)
        sae_out_dense = sae.decode(dense_x)
        assert_close(sae_out_sparse, sae_out_dense, rtol=1e-4, atol=5e-4)


def test_TopKTrainingSAE_sparse_activations_config():
    # Check that our config is respected in both training & inference SAEs
    cfg = build_topk_sae_training_cfg(k=100, use_sparse_activations=True)
    sae = TopKTrainingSAE(cfg)
    assert sae.activation_fn.use_sparse_activations  # type: ignore
    assert sae.cfg.use_sparse_activations

    cfg = build_topk_sae_training_cfg(k=100, use_sparse_activations=False)
    sae = TopKTrainingSAE(cfg)
    assert not sae.activation_fn.use_sparse_activations  # type: ignore
    assert not sae.cfg.use_sparse_activations


@pytest.mark.parametrize("training_sae", [True, False])
def test_TopKSAE_gives_same_results_after_folding_W_dec_norm_if_rescale_acts_by_decoder_norm(
    training_sae: bool,
):
    sae_class, cfg_class = (
        get_sae_training_class("topk") if training_sae else get_sae_class("topk")
    )
    cfg = cfg_class(
        k=2,  # type: ignore
        d_in=5,
        d_sae=10,
        rescale_acts_by_decoder_norm=True,  # type: ignore
    )
    sae = sae_class(cfg)
    random_params(sae)

    test_input = torch.randn(300, 5)

    pre_fold_feats = sae.encode(test_input)
    pre_fold_output = sae.decode(pre_fold_feats)

    sae.fold_W_dec_norm()

    post_fold_feats = sae.encode(test_input)
    post_fold_output = sae.decode(post_fold_feats)

    assert_close(pre_fold_feats, post_fold_feats, rtol=1e-2)
    assert_close(pre_fold_output, post_fold_output, rtol=1e-2)


@pytest.mark.parametrize("training_sae", [True, False])
def test_TopKSAE_gives_same_results_as_if_decoder_is_already_normalized(
    training_sae: bool,
):
    sae_class, cfg_class = (
        get_sae_training_class("topk") if training_sae else get_sae_class("topk")
    )
    cfg = cfg_class(
        k=2,  # type: ignore
        d_in=5,
        d_sae=10,
        rescale_acts_by_decoder_norm=True,  # type: ignore
    )
    cfg2 = cfg_class(
        k=2,  # type: ignore
        d_in=5,
        d_sae=10,
        rescale_acts_by_decoder_norm=False,  # type: ignore
    )
    sae = sae_class(cfg)
    random_params(sae)

    sae.fold_W_dec_norm()

    sae2 = sae_class(cfg2)
    sae2.load_state_dict(sae.state_dict())

    test_input = torch.randn(300, 5)

    enhanced_acts = sae.encode(test_input)
    enhanced_output = sae.decode(enhanced_acts)

    topk_acts = sae2.encode(test_input)
    topk_output = sae2.decode(topk_acts)

    assert_close(enhanced_acts, topk_acts, rtol=1e-2)
    assert_close(enhanced_output, topk_output, rtol=1e-2)


@pytest.mark.parametrize("training_sae", [True, False])
def test_TopKSAE_gives_same_output_despite_rescale_acts_by_decoder_norm_when_k_is_full(
    training_sae: bool,
):
    sae_class, cfg_class = (
        get_sae_training_class("topk") if training_sae else get_sae_class("topk")
    )
    cfg = cfg_class(
        k=10,  # type: ignore
        d_in=5,
        d_sae=10,
        rescale_acts_by_decoder_norm=True,  # type: ignore
    )
    cfg2 = cfg_class(
        k=10,  # type: ignore
        d_in=5,
        d_sae=10,
        rescale_acts_by_decoder_norm=False,  # type: ignore
    )
    sae = sae_class(cfg)
    random_params(sae)

    sae2 = sae_class(cfg2)
    sae2.load_state_dict(sae.state_dict())

    test_input = torch.randn(300, 5)

    enhanced_acts = sae.encode(test_input)
    enhanced_output = sae.decode(enhanced_acts)

    topk_acts = sae2.encode(test_input)
    topk_output = sae2.decode(topk_acts)

    assert_not_close(enhanced_acts, topk_acts, rtol=1e-2)
    assert_close(enhanced_output, topk_output, rtol=1e-2)


@pytest.mark.parametrize("training_sae", [True, False])
def test_TopKSAE_gives_same_output_despite_rescale_acts_by_decoder_norm_when_dec_is_scaled_uniformly(
    training_sae: bool,
):
    sae_class, cfg_class = (
        get_sae_training_class("topk") if training_sae else get_sae_class("topk")
    )
    cfg = cfg_class(
        k=2,  # type: ignore
        d_in=5,
        d_sae=10,
        rescale_acts_by_decoder_norm=True,  # type: ignore
    )
    sae = sae_class(cfg)
    random_params(sae)

    sae.fold_W_dec_norm()
    sae.W_dec.data = sae.W_dec.data * 0.5

    cfg2 = cfg_class(
        k=2,  # type: ignore
        d_in=5,
        d_sae=10,
        rescale_acts_by_decoder_norm=False,  # type: ignore
    )
    sae2 = sae_class(cfg2)
    sae2.load_state_dict(sae.state_dict())

    test_input = torch.randn(300, 5)

    enhanced_acts = sae.encode(test_input)
    enhanced_output = sae.decode(enhanced_acts)

    topk_acts = sae2.encode(test_input)
    topk_output = sae2.decode(topk_acts)

    assert_not_close(enhanced_acts, topk_acts, rtol=1e-2)
    assert_close(enhanced_output, topk_output, rtol=1e-2)


@pytest.mark.parametrize("training_sae", [True, False])
def test_TopKSAE_fold_W_dec_norm_works_when_rescale_acts_by_decoder_norm_is_True(
    training_sae: bool,
):
    sae_class, cfg_class = (
        get_sae_training_class("topk") if training_sae else get_sae_class("topk")
    )
    cfg = cfg_class(d_in=5, d_sae=10, rescale_acts_by_decoder_norm=True)  # type: ignore
    sae = sae_class(cfg)
    random_params(sae)

    sae.fold_W_dec_norm()

    assert_close(sae.W_dec.norm(dim=-1), torch.ones_like(sae.W_dec.norm(dim=-1)))


@pytest.mark.parametrize("training_sae", [True, False])
def test_TopKSAE_fold_W_dec_norm_errors_when_rescale_acts_by_decoder_norm_is_False(
    training_sae: bool,
):
    sae_class, cfg_class = (
        get_sae_training_class("topk") if training_sae else get_sae_class("topk")
    )
    cfg = cfg_class(d_in=5, d_sae=10, rescale_acts_by_decoder_norm=False)  # type: ignore
    sae = sae_class(cfg)

    with pytest.raises(NotImplementedError):
        sae.fold_W_dec_norm()


def test_TopKTrainingSAE_training_forward_pass_hooks():
    sae = TopKTrainingSAE(build_topk_sae_training_cfg())
    x = torch.randn(32, sae.cfg.d_in)
    step_input = TrainStepInput(
        sae_in=x,
        coefficients={},
        dead_neuron_mask=None,
        n_training_steps=0,
        is_logging_step=False,
    )
    # topk rescales hidden_pre by the decoder norm after hook_sae_acts_pre fires,
    # so the hook captures the raw pre-activation, not train_step_output.hidden_pre
    raw_hidden_pre = sae.process_sae_in(x) @ sae.W_enc + sae.b_enc

    train_step_output, train_cache = run_training_forward_pass_with_cache(
        sae, step_input
    )
    assert train_cache["hook_sae_input"].equal(x)
    assert train_cache["hook_sae_acts_pre"].equal(raw_hidden_pre)
    assert train_cache["hook_sae_acts_post"].equal(train_step_output.feature_acts)
    assert train_cache["hook_sae_recons"].equal(train_step_output.sae_out)

    # Verify training output matches a regular run_with_cache forward pass
    _, cache = sae.run_with_cache(x)
    assert train_cache["hook_sae_input"].equal(cache["hook_sae_input"])
    assert train_cache["hook_sae_acts_pre"].equal(cache["hook_sae_acts_pre"])
    assert train_cache["hook_sae_acts_post"].equal(cache["hook_sae_acts_post"])
    assert train_cache["hook_sae_recons"].equal(cache["hook_sae_recons"])
    assert train_cache["hook_sae_recons"].equal(cache["hook_sae_output"])


def test_TopKSAE_forward_hooks():
    sae = TopKSAE(build_topk_sae_cfg())
    x = torch.randn(32, sae.cfg.d_in)
    out, cache = sae.run_with_cache(x)
    assert cache["hook_sae_input"].equal(x)
    assert cache["hook_sae_acts_pre"].equal(
        sae.process_sae_in(x) @ sae.W_enc + sae.b_enc
    )
    assert cache["hook_sae_acts_post"].equal(sae.encode(x))
    assert cache["hook_sae_recons"].equal(out)
    assert cache["hook_sae_output"].equal(out)


def test_TopKSAE_fold_activation_whitening_folds_W_dec_norm_first_when_rescale_acts_by_decoder_norm():
    cfg = build_topk_sae_cfg(rescale_acts_by_decoder_norm=True, dtype="float64")
    sae = TopKSAE(cfg)
    random_params(sae)
    provider = correlated_activations(cfg.d_in, batch_size=256)
    scaler = ActivationScaler()
    scaler.estimate_whitening(
        d_in=cfg.d_in, data_provider=provider, n_batches_for_norm_estimate=4
    )
    assert scaler.whitening is not None
    inputs = next(provider).to(torch.float64)

    whitened_features = sae.encode(scaler.scale(inputs))
    whitened_outputs = scaler.unscale(sae(scaler.scale(inputs)))

    sae.fold_activation_whitening(
        mean=scaler.whitening.mean,
        whitening_matrix=scaler.whitening.matrix,
        unwhitening_matrix=scaler.whitening.inverse_matrix,
    )

    # The whitened decoder rows are no longer unit norm, so the topk selection must
    # no longer depend on them.
    assert sae.cfg.rescale_acts_by_decoder_norm is False
    assert sae.W_dec.norm(dim=-1).max().item() != pytest.approx(1.0, abs=1e-6)
    assert_close(sae.encode(inputs), whitened_features)
    assert_close(sae(inputs), whitened_outputs)


@pytest.mark.parametrize("sparse", [False, True])
def test_decode_with_zero_norm_decoder_row(sparse: bool):
    weights = torch.tensor([[0.0, 0.0], [3.0, 4.0]])
    activations = torch.tensor([[0.0, 2.0], [0.0, 0.0]])
    if sparse:
        activations = activations.to_sparse()
    result = act_times_W_dec(activations, weights, True)
    torch.testing.assert_close(result, torch.tensor([[1.2, 1.6], [0.0, 0.0]]))


def test_TopKTrainingSAE_sparse_activations_match_dense_gradients_with_rescale_acts_by_decoder_norm():
    d_in = 16
    d_sae = 64
    dense_sae = TopKTrainingSAE(
        build_topk_sae_training_cfg(
            d_in=d_in,
            d_sae=d_sae,
            k=8,
            dtype="float64",
            rescale_acts_by_decoder_norm=True,
            use_sparse_activations=False,
        )
    )
    random_params(dense_sae)
    sparse_sae = TopKTrainingSAE(
        build_topk_sae_training_cfg(
            d_in=d_in,
            d_sae=d_sae,
            k=8,
            dtype="float64",
            rescale_acts_by_decoder_norm=True,
            use_sparse_activations=True,
        )
    )
    sparse_sae.load_state_dict(dense_sae.state_dict())
    dead_neuron_mask = torch.arange(d_sae) % 2 == 0
    sae_in = torch.randn(32, d_in, dtype=torch.float64)

    outputs = []
    for sae in (dense_sae, sparse_sae):
        output = sae.training_forward_pass(
            TrainStepInput(
                sae_in=sae_in,
                coefficients={},
                dead_neuron_mask=dead_neuron_mask,
                n_training_steps=0,
                is_logging_step=False,
            )
        )
        output.loss.backward()
        outputs.append(output)

    assert outputs[1].feature_acts.is_sparse
    assert outputs[1].loss.item() == pytest.approx(outputs[0].loss.item())
    for name in ("W_enc", "b_enc", "W_dec", "b_dec"):
        dense_grad = getattr(dense_sae, name).grad
        sparse_grad = getattr(sparse_sae, name).grad
        assert dense_grad is not None
        assert sparse_grad is not None
        assert dense_grad.abs().sum() > 0
        assert_close(sparse_grad, dense_grad)
