# Training Sparse Autoencoders

Methods development for training SAEs is rapidly evolving, so these docs may change frequently. For all available training options, see the [LanguageModelSAERunnerConfig][sae_lens.LanguageModelSAERunnerConfig] and the architecture-specific configuration classes it uses (e.g., [StandardTrainingSAEConfig][sae_lens.StandardTrainingSAEConfig], [GatedTrainingSAEConfig][sae_lens.GatedTrainingSAEConfig], [JumpReLUTrainingSAEConfig][sae_lens.JumpReLUTrainingSAEConfig], and [TopKTrainingSAEConfig][sae_lens.TopKTrainingSAEConfig]).

However, we are attempting to maintain this [tutorial](https://github.com/decoderesearch/SAELens/blob/main/tutorials/training_a_sparse_autoencoder.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://githubtocolab.com/decoderesearch/SAELens/blob/main/tutorials/training_a_sparse_autoencoder.ipynb).

We encourage readers to join the [Open Source Mechanistic Interpretability Slack](https://join.slack.com/t/opensourcemechanistic/shared_invite/zt-3z9o0hxjl-MDX9pbATO2qESOazNDLpdQ) for support!

## Basic training setup

Training a SAE is done using the [LanguageModelSAETrainingRunner][sae_lens.LanguageModelSAETrainingRunner] class. This class is configured using a [LanguageModelSAERunnerConfig][sae_lens.LanguageModelSAERunnerConfig]. The `LanguageModelSAERunnerConfig` holds parameters for the overall training run (like model, dataset, and learning rate), and it contains an `sae` field. This `sae` field should be an instance of an architecture-specific SAE configuration dataclass (e.g., `StandardTrainingSAEConfig` for standard SAEs, `TopKTrainingSAEConfig` for TopK SAEs, etc.), which holds parameters specific to the SAE's structure and sparsity mechanisms.

When using the command-line interface (CLI), you typically specify an `--architecture` argument (e.g., `"batchtopk"`, `"jumprelu"`, `"standard"`, `"topk"`), and the runner constructs the appropriate nested SAE configuration. When instantiating `LanguageModelSAERunnerConfig` programmatically, you should directly provide the configured SAE object to the `sae` field. The CLI can be run using `python -m sae_lens.llm_sae_training_runner`.

Some of the core config options available in `LanguageModelSAERunnerConfig` are:

- `model_name`: The base model name to train a SAE on (e.g., `"gpt2-small"`, `"tiny-stories-1L-21M"`). This must correspond to a [model from TransformerLens](https://neelnanda-io.github.io/TransformerLens/generated/model_properties_table.html) or a Hugging Face `AutoModelForCausalLM` if `model_class_name` is set accordingly.
- `hook_name`: This is a TransformerLens hook in the model where our SAE will be trained from (e.g., `"blocks.0.hook_mlp_out"`). More info on hooks can be found [here](https://transformerlensorg.github.io/TransformerLens/generated/demos/Main_Demo.html#Hook-Points).
- `dataset_path`: The path to a dataset on Huggingface for training (e.g., `"apollo-research/roneneldan-TinyStories-tokenizer-gpt2"`).
- `training_tokens`: The total number of tokens from the dataset to use for training the SAE.
- `train_batch_size_tokens`: The batch size used for training the SAE, measured in tokens. Adjust this to keep the GPU saturated.
- `model_from_pretrained_kwargs`: A dictionary of keyword arguments to pass to `HookedTransformer.from_pretrained` when loading the model. It's often best to set `"center_writing_weights": False`.
- `lr`: The learning rate for the optimizer.
- `context_size`: The sequence length of prompts fed to the model to generate activations.

Core options typically configured within the architecture-specific `sae` object (e.g., `cfg.sae = StandardTrainingSAEConfig(...)`):

- `d_in`: The input dimensionality of the SAE. This must match the size of the activations at `hook_name`.
- `d_sae`: The SAE's hidden layer dimensionality .
- Sparsity control parameters: These vary by architecture:
  - For Standard SAEs: `l1_coefficient` (controls L1 penalty), `lp_norm` (e.g., 1.0 for L1, 0.7 for L0.7), `l1_warm_up_steps`.
  - For Gated SAEs: `l1_coefficient` (controls L1-like penalty on gate activations), `l1_warm_up_steps`.
  - For JumpReLU SAEs: `l0_coefficient` (controls L0-like penalty), `l0_warm_up_steps`, `jumprelu_init_threshold`, `jumprelu_bandwidth`.
  - For TopK and BatchTopK SAEs: `k` (the number of features to keep active). Sparsity is enforced structurally.
- `normalize_activations`: Strategy for normalizing activations before they enter the SAE (e.g., `"expected_average_only_in"`). `"covariance_whitening"` whitens the activations using their estimated mean and covariance during training, following [Data Whitening Improves Sparse Autoencoder Learning](https://arxiv.org/abs/2511.13981). Like `"expected_average_only_in"`, the whitening is folded into the SAE weights at the end of training, so the saved SAE takes raw activations and needs no extra compute at inference.

A sample training run from the [tutorial](https://github.com/decoderesearch/SAELens/blob/main/tutorials/training_a_sparse_autoencoder.ipynb) is shown below. Note how SAE-specific parameters are nested within the `sae` field:

```python
import torch
from sae_lens import (
    LanguageModelSAERunnerConfig,
    LanguageModelSAETrainingRunner,
    StandardTrainingSAEConfig,
    LoggingConfig,
)

# Define total training steps and batch size
total_training_steps = 30_000
batch_size = 4096
total_training_tokens = total_training_steps * batch_size

# Learning rate and L1 warmup schedules
lr_warm_up_steps = 0
lr_decay_steps = total_training_steps // 5  # 20% of training
l1_warm_up_steps = total_training_steps // 20  # 5% of training

device = "cuda" if torch.cuda.is_available() else "cpu"

cfg = LanguageModelSAERunnerConfig(
    # Data Generating Function (Model + Training Distribution)
    model_name="tiny-stories-1L-21M",
    hook_name="blocks.0.hook_mlp_out",
    dataset_path="apollo-research/roneneldan-TinyStories-tokenizer-gpt2",
    is_dataset_tokenized=True,
    streaming=True,

    # SAE Parameters are in the nested 'sae' config
    sae=StandardTrainingSAEConfig(
        d_in=1024, # Matches hook_mlp_out for tiny-stories-1L-21M
        d_sae=16 * 1024,
        apply_b_dec_to_input=True,
        normalize_activations="expected_average_only_in",
        l1_coefficient=5,
        l1_warm_up_steps=l1_warm_up_steps,
    ),

    # Training Parameters
    lr=5e-5,
    lr_warm_up_steps=lr_warm_up_steps,
    lr_decay_steps=lr_decay_steps,
    train_batch_size_tokens=batch_size,

    # Activation Store Parameters
    context_size=256,
    n_sequences_in_buffer=64,
    training_tokens=total_training_tokens,
    store_batch_size_prompts=16,

    # WANDB
    logger=LoggingConfig(
        log_to_wandb=True,
        wandb_project="sae_lens_tutorial",
        wandb_log_frequency=30,
        eval_every_n_wandb_logs=20,
    ),

    # Misc
    device=device,
    seed=42,
    n_checkpoints=0,
    checkpoint_path="checkpoints",
    dtype="float32"
)
sparse_autoencoder = LanguageModelSAETrainingRunner(cfg).run()

# Save for inference
sparse_autoencoder.save_inference_model("path/to/save/dir")
```

As you can see, the training setup provides a large number of options to explore. The full list of options can be found by inspecting the `LanguageModelSAERunnerConfig` class and the specific SAE configuration class you intend to use (e.g., `StandardTrainingSAEConfig`, `TopKTrainingSAEConfig`, etc.).

### Training BatchTopk SAEs

<!-- prettier-ignore-start -->
!!! tip "SOTA architecture"
    BatchTopK is a state-of-the-art SAE architecture and is easy to train.
<!-- prettier-ignore-end -->

The [BatchTopK](https://arxiv.org/abs/2412.06410) architecture is a more modern version of the TopK architecture, which fixes the mean L0 across a training batch rather than fixing the L0 for every sample in the batch. To train a BatchTopK SAE, provide a `BatchTopKTrainingSAEConfig` instance to the `sae` field. The primary parameter for TopK SAEs is `k`, the number of features to keep active. If not set, `k` defaults to 100 in `BatchTopKTrainingSAEConfig`. Like the TopK architecture, the BatchTopK architecture does not use an `l1_coefficient` or `lp_norm` for sparsity, as sparsity is structurally enforced.

Also worth noting is that `BatchTopK` SAEs will save as `JumpReLU` SAEs for use at inference. This is to avoid needing to provide a batch of inputs at inference time, allowing the SAE to work consistently on any batch size after training is complete.

If many latents die or almost never fire, which is most common at low `k`, try setting `use_per_latent_aux_loss=True`. By default, the auxiliary loss that revives dead latents has up to `d_in / 2` of them reconstruct the error of every sample, which trains them to be dense. With this option, each dead latent only reconstructs the error on the samples it's most active on, so it's trained to be as sparse as an average latent. This option also works for MatryoshkaBatchTopK SAEs.

```python
from sae_lens import LanguageModelSAERunnerConfig, LanguageModelSAETrainingRunner, BatchTopKTrainingSAEConfig

cfg = LanguageModelSAERunnerConfig( # Full config would be defined here
    # ... other LanguageModelSAERunnerConfig parameters ...
    sae=BatchTopKTrainingSAEConfig(
        k=100, # Set the number of active features
        d_in=1024, # Must match your hook point
        d_sae=16 * 1024,
        # ... other common SAE parameters from SAEConfig if needed ...
    ),
    # ...
)
sparse_autoencoder = LanguageModelSAETrainingRunner(cfg).run()
```

### Training JumpReLU SAEs

<!-- prettier-ignore-start -->
!!! tip "SOTA architecture"
    JumpReLU is a state-of-the-art SAE architecture, potentially even superior to BatchTopK. However, JumpReLU may be trickier to train. JumpReLU is used for the [Gemma Scope SAEs](https://deepmind.google/discover/blog/gemma-scope-helping-the-safety-community-shed-light-on-the-inner-workings-of-language-models/) and by [Anthropic](https://transformer-circuits.pub/2025/january-update/index.html).
<!-- prettier-ignore-end -->

[JumpReLU SAEs](https://arxiv.org/abs/2407.14435) are a state-of-the-art SAE architecture. To train one, provide a `JumpReLUTrainingSAEConfig` to the `sae` field. JumpReLU SAEs use a sparsity penalty controlled by the `l0_coefficient` parameter. The `JumpReLUTrainingSAEConfig` also has parameters `jumprelu_bandwidth` and `jumprelu_init_threshold` which affect the learning of the thresholds.

We support the original JumpReLU sparsity loss, the more modern [tanh sparsity loss](https://transformer-circuits.pub/2025/january-update/index.html) variant from Anthropic, and the [quadratic L0 loss](https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/Gemma_Scope_2_Technical_Paper.pdf) from Gemma Scope 2. To use the tanh sparsity loss, set `jumprelu_sparsity_loss_mode="tanh"`. The tanh sparsity loss variant is a bit easier to train, but has more hyperparameters. We recommend using the tanh with `normalize_activations="expected_average_only_in"` to match Anthropic's setup. We also recommend enabling the pre-act loss by setting `pre_act_loss_coefficient` to match Anthropic's setup. An example of this is below:

```python
from sae_lens import LanguageModelSAERunnerConfig, LanguageModelSAETrainingRunner, JumpReLUTrainingSAEConfig

cfg = LanguageModelSAERunnerConfig( # Full config would be defined here
    # ... other LanguageModelSAERunnerConfig parameters ...
    sae=JumpReLUTrainingSAEConfig(
        l0_coefficient=5.0, # Sparsity penalty coefficient
        jumprelu_sparsity_loss_mode="tanh",
        jumprelu_tanh_scale=4.0, # default value
        jumprelu_bandwidth=2.0,
        jumprelu_init_threshold=0.1,
        pre_act_loss_coefficient=3e-6,
        # Anthropic's settings assume normalized activations
        normalize_activations="expected_average_only_in",
        # Anthropic recommends using the full training steps for the warm-up
        l0_warm_up_steps=total_training_steps,
        d_in=1024, # must match your hook point
        d_sae=16 * 1024,
        # ... other common SAE parameters from SAEConfig ...
    ),
    # Anthropic recommends decaying the LR for the final 20% of training
    lr_decay_steps=total_training_steps // 5,
    # ...
)
sparse_autoencoder = LanguageModelSAETrainingRunner(cfg).run()
```

If you'd like to use the original JumpReLU sparsity loss from DeepMind, set `jumprelu_sparsity_loss_mode="step"`. This requires a bit more tuning to work compared with the Anthropic tanh variant. We find this setup requires training on a large number of tokens to work well, ideally 2 billion or more. If you don't see L0 decreasing with this setup by the end of training, try increasing the `jumprelu_bandwidth` and possibly also the `jumprelu_init_threshold`.

```python
from sae_lens import LanguageModelSAERunnerConfig, LanguageModelSAETrainingRunner, JumpReLUTrainingSAEConfig

cfg = LanguageModelSAERunnerConfig( # Full config would be defined here
    # ... other LanguageModelSAERunnerConfig parameters ...
    sae=JumpReLUTrainingSAEConfig(
        l0_coefficient=5.0, # Sparsity penalty coefficient
        jumprelu_bandwidth=0.01,
        jumprelu_init_threshold=0.01,
        d_in=1024, # must match your hook point
        d_sae=16 * 1024,
        normalize_activations="expected_average_only_in",
        # ... other common SAE parameters from SAEConfig ...
    ),
    # ...
)
sparse_autoencoder = LanguageModelSAETrainingRunner(cfg).run()
```

The quadratic L0 loss from [Gemma Scope 2](https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/Gemma_Scope_2_Technical_Paper.pdf) replaces the linear L0 penalty with a penalty on the squared distance between the SAE's L0 and a target value. This pushes the SAE towards a specific L0 rather than simply as low an L0 as possible, so `l0_coefficient` controls how strongly the SAE is pulled towards the target instead of setting the sparsity level directly. To use it, set `jumprelu_sparsity_loss_mode="quadratic"` and set `target_l0` to the desired number of active latents. `target_l0` has no default and must be set explicitly in this mode. Like the step loss, this uses the straight-through estimator for L0, so the same advice about `jumprelu_bandwidth` and `jumprelu_init_threshold` applies.

```python
from sae_lens import LanguageModelSAERunnerConfig, LanguageModelSAETrainingRunner, JumpReLUTrainingSAEConfig

cfg = LanguageModelSAERunnerConfig( # Full config would be defined here
    # ... other LanguageModelSAERunnerConfig parameters ...
    sae=JumpReLUTrainingSAEConfig(
        jumprelu_sparsity_loss_mode="quadratic",
        target_l0=30, # desired number of active latents
        l0_coefficient=5.0, # how strongly to pull L0 towards the target
        jumprelu_bandwidth=0.01,
        jumprelu_init_threshold=0.01,
        d_in=1024, # must match your hook point
        d_sae=16 * 1024,
        normalize_activations="expected_average_only_in",
        # ... other common SAE parameters from SAEConfig ...
    ),
    # ...
)
sparse_autoencoder = LanguageModelSAETrainingRunner(cfg).run()
```

### Training Standard L1 SAEs

<!-- prettier-ignore-start -->
!!! warning "Warning: legacy architecture"
    Standard L1 SAEs are not considered state-of-the-art, but they are the classic SAE architecture. They are a good starting point for understanding SAEs and are easy to train. For better performance, try BatchTopK or JumpReLU.
<!-- prettier-ignore-end -->

The classic SAE architecture is the Standard L1 SAE, which uses a L1 loss term with ReLU activation. To train a Standard L1 SAE, provide a `StandardTrainingSAEConfig` instance to the `sae` field. The Standard L1 SAE uses the `l1_coefficient` parameter to control the sparsity of the SAE.

```python
cfg = LanguageModelSAERunnerConfig( # Full config would be defined here
    # ... other LanguageModelSAERunnerConfig parameters ...
    sae=StandardTrainingSAEConfig(
        l1_coefficient=5.0, # Sparsity penalty coefficient
        d_in=1024, # Must match your hook point
        d_sae=16 * 1024,
        # ... other common SAE parameters from SAEConfig if needed ...
    ),
    # ...
)
sparse_autoencoder = LanguageModelSAETrainingRunner(cfg).run()
```

### Training MatryoshkaBatchTopk SAEs

<!-- prettier-ignore-start -->
!!! tip "SOTA architecture"
    MatryoshkaBatchTopK is a state-of-the-art SAE architecture, but requires some understanding to train well.
<!-- prettier-ignore-end -->

The [MatryoshkaBatchTopK](https://arxiv.org/abs/2503.17547) architecture is an advanced version of BatchTopK that uses a series of nested reconstruction losses at different widths (called "matryoshka levels") during training. This approach helps avoid [feature absorption](https://arxiv.org/abs/2409.14507) and encourages higher-frequency features to be learned at smaller latent indices (e.g. latent 20 will be a higher frequency, more general latent, than latent 20,000). While Matryoshka SAEs can achieve better performance than standard SAE architectures, they require tuning additional hyperparameters and take longer to train due to requiring multiple forward passes per training step. The key parameter is `matryoshka_widths`, which specifies the widths of each nested level (e.g., `[4096, 8192, 16384]`). These widths should be strictly increasing, and the final width should match `d_sae`. While Matryoshka SAEs can achieve the best performance of any known architecture on many metrics, they are more susceptible to [feature hedging](https://arxiv.org/abs/2505.11756) than standard SAEs, and this gets worse the narrower the inner level of the Matryoshka SAEs. We thus recommend being cautious about using very narrow inner levels. Like BatchTopK SAEs, MatryoshkaBatchTopK SAEs save as JumpReLU SAEs for use at inference.

```python
from sae_lens import LanguageModelSAERunnerConfig, LanguageModelSAETrainingRunner, MatryoshkaBatchTopKTrainingSAEConfig

cfg = LanguageModelSAERunnerConfig( # Full config would be defined here
    # ... other LanguageModelSAERunnerConfig parameters ...
    sae=MatryoshkaBatchTopKTrainingSAEConfig(
        k=100, # Set the number of active features
        d_in=1024, # Must match your hook point
        d_sae=16 * 1024,
        matryoshka_widths=[4 * 1024, 8 * 1024, 16 * 1024], # matryoshka widths
        # ... other common SAE parameters from SAEConfig if needed ...
    ),
    # ...
)
sparse_autoencoder = LanguageModelSAETrainingRunner(cfg).run()
```

### Training Topk SAEs

<!-- prettier-ignore-start -->
!!! warning "Warning: legacy architecture"
    TopK SAEs are no longer considered state-of-the-art, and are not recommended for most use cases. We recommend using BatchTopK or JumpReLU SAEs for best performance.
<!-- prettier-ignore-end -->

A popular alternative architecture is the [TopK](https://arxiv.org/abs/2406.04093) architecture, which fixes the L0 of the SAE using a TopK activation function. To train a TopK SAE programmatically, you provide a `TopKTrainingSAEConfig` instance to the `sae` field. The primary parameter for TopK SAEs is `k`, the number of features to keep active. If not set, `k` defaults to 100 in `TopKTrainingSAEConfig`. The TopK architecture does not use an `l1_coefficient` or `lp_norm` for sparsity, as sparsity is structurally enforced.

```python
from sae_lens import LanguageModelSAERunnerConfig, LanguageModelSAETrainingRunner, TopKTrainingSAEConfig

cfg = LanguageModelSAERunnerConfig( # Full config would be defined here
    # ... other LanguageModelSAERunnerConfig parameters ...
    sae=TopKTrainingSAEConfig(
        k=100, # Set the number of active features
        d_in=1024, # Must match your hook point
        d_sae=16 * 1024,
        # ... other common SAE parameters from SAEConfig if needed ...
    ),
    # ...
)
sparse_autoencoder = LanguageModelSAETrainingRunner(cfg).run()
```

### Training AbsTopK SAEs

<!-- prettier-ignore-start -->
!!! warning "Warning: research architecture"
    AbsTopK SAEs are mainly interesting for researchers studying bidirectional features. If you are looking for a standard, state-of-the-art SAE for most use-cases, we recommend using BatchTopK or JumpReLU SAEs.
<!-- prettier-ignore-end -->

[AbsTopK SAEs](https://arxiv.org/abs/2510.00404) are a variant of TopK SAEs whose latents can fire negatively as well as positively. Instead of keeping the `k` largest pre-activations and applying a ReLU, AbsTopK keeps the `k` pre-activations with the largest magnitude and preserves their sign. This lets a single latent represent both ends of a bidirectional concept (e.g. male vs. female) rather than splitting it across two latents. To train an AbsTopK SAE, provide an `AbsTopKTrainingSAEConfig` instance to the `sae` field. It takes the same parameters as `TopKTrainingSAEConfig`, with `k` setting the number of active latents per sample. Since latent activations can be negative, check `acts != 0` rather than `acts > 0` when testing whether a latent fires.

```python
from sae_lens import LanguageModelSAERunnerConfig, LanguageModelSAETrainingRunner, AbsTopKTrainingSAEConfig

cfg = LanguageModelSAERunnerConfig( # Full config would be defined here
    # ... other LanguageModelSAERunnerConfig parameters ...
    sae=AbsTopKTrainingSAEConfig(
        k=100, # Set the number of active features
        d_in=1024, # Must match your hook point
        d_sae=16 * 1024,
        # ... other common SAE parameters from SAEConfig if needed ...
    ),
    # ...
)
sparse_autoencoder = LanguageModelSAETrainingRunner(cfg).run()
```

### Training Block-Sparse Featurizers (BSFs)

<!-- prettier-ignore-start -->
!!! warning "Warning: research architecture"
    BSFs are mainly interesting for researchers studying multi-dimensional features. If you are looking for a standard, state-of-the-art SAE for most use-cases, we recommend using BatchTopK or JumpReLU SAEs.
<!-- prettier-ignore-end -->

Block-sparse featurizers (BSFs) split the `d_sae` latents into contiguous blocks of `block_size` latents and choose sparsity per block: each block is active or inactive as a whole, based on the L2 norm of its pre-activations. Latents in an active block keep their signed pre-activations, with no ReLU, so a block can represent a multi-dimensional feature such as a circle or a plane. Latents in inactive blocks are zero. Feature activations keep the usual `(..., d_sae)` shape, with latent `i` in block `i // block_size`. Since activations can be negative, check `acts != 0` rather than `acts > 0` when testing whether a latent fires.

Three BSF architectures are available, mirroring their SAE counterparts:

- `TopKTrainingBSFConfig` (`"topk_bsf"`): keeps the `k` blocks with the largest norms for every sample.
- `BatchTopKTrainingBSFConfig` (`"batchtopk_bsf"`): keeps `k` blocks per sample on average across the batch. Like BatchTopK SAEs, these are saved as JumpReLU BSFs for inference.
- `JumpReLUTrainingBSFConfig` (`"jumprelu_bsf"`): learns a threshold on the norm of each block with a straight-through estimator, and penalizes `l0_coefficient` times the number of active blocks. The thresholds start from the first training batch at the value that gives `jumprelu_init_l0` (default 32) active blocks per sample, measured on samples whose norm is at most twice the batch median, so that rare outlier tokens with very large norms do not set them. By default the estimator uses a Gaussian kernel whose bandwidth is `jumprelu_bandwidth` times the running standard deviation of the block norms, so `jumprelu_bandwidth` is a relative width here, unlike the absolute `jumprelu_bandwidth` of JumpReLU SAEs. Set `jumprelu_bandwidth_scale_by_std=False` to make it an absolute width in units of block norm, and `jumprelu_kernel="rectangle"` to use the rectangle kernel of JumpReLU SAEs. The Gaussian kernel is the normal density with standard deviation half the bandwidth, so like the rectangle kernel it has total area 1. Set `jumprelu_init_l0` near the L0 you expect `l0_coefficient` to give. It defaults to `decoder_init_norm=1.0`: with the 0.1 used by other architectures, most blocks die in the first few thousand steps. Blocks that stop firing during training rarely recover, so watch the dead-block fraction early in training.

Decoder norms are per block for BSFs, so `fold_W_dec_norm()` scales each decoder block to unit Frobenius norm and keeps the relative norms of the rows inside each block. Like TopK SAEs, TopK and BatchTopK BSFs set `rescale_acts_by_decoder_norm=True` during training by default, which selects blocks as if every decoder block had unit norm.

```python
from sae_lens import LanguageModelSAERunnerConfig, LanguageModelSAETrainingRunner, BatchTopKTrainingBSFConfig

cfg = LanguageModelSAERunnerConfig( # Full config would be defined here
    # ... other LanguageModelSAERunnerConfig parameters ...
    sae=BatchTopKTrainingBSFConfig(
        block_size=8, # Number of latents per block
        k=16, # Average number of active blocks per sample
        d_in=1024, # Must match your hook point
        d_sae=16 * 1024, # Total number of latents, a multiple of block_size
        # ... other common SAE parameters from SAEConfig if needed ...
    ),
    # ...
)
sparse_autoencoder = LanguageModelSAETrainingRunner(cfg).run()
```

### Training Matching Pursuit SAEs

<!-- prettier-ignore-start -->
!!! warning "Warning: research architecture"
    Matching Pursuit SAEs are mainly interesting for researchers studying novel SAE architectures. If you are looking for a standard, state-of-the-art SAE for most use-cases, we recommend using BatchTopK or JumpReLU SAEs.
<!-- prettier-ignore-end -->

[Matching Pursuit SAEs](https://arxiv.org/abs/2506.03093) (MP-SAEs) use the [matching pursuit algorithm](https://en.wikipedia.org/wiki/Matching_pursuit) to encode the activations in serial. This works by selecting a single latent at a time, removing its projection from the residual, and then repeating until either:

- the residual is below a given threshold
- the same latent gets selected a second time
- the maximum number of iterations is reached.

You can think of this as like a TopK SAE, except where the top K latents are selected one after the other rather than in parallel, and where the K is dynamic.

By selecting latents iteratively, this makes the encoder highly non-linear, and thus more expressive than a traditional SAE encoder. However, selecting latents in serial is **very slow**, so this SAE architecture can easily be 10-100x slower than a traditional SAE both in training and inference. MP-SAEs can sometimes achieve better variance explained per L0 compared to traditional SAEs, but this does not necessarily mean a better SAE.

Regardless, MP-SAEs represent a fundamentally different way of encoding SAE activations, and is likely interesting as a comparison point for researchers studying novel SAE architectures. We do not recommend training an MP-SAE if your goal is just to use an SAE for a downstream task. Or at least, it should not be your first choice to try.

You can train an MP-SAE by providing a `MatchingPursuitTrainingSAEConfig` instance to the `sae` field. The primary parameters for MP-SAEs are:

- `residual_threshold`: The residual threshold for convergence.
- `max_iterations`: The maximum number of iterations. If not set, it defaults to the input dimension.
- `stop_on_duplicate_support`: Whether to stop selecting latents if the support set has not changed from the previous iteration. Defaults to True.

```python
from sae_lens import (
    LanguageModelSAERunnerConfig,
    LanguageModelSAETrainingRunner,
    MatchingPursuitTrainingSAEConfig,
)

cfg = LanguageModelSAERunnerConfig( # Full config would be defined here
    # ... other LanguageModelSAERunnerConfig parameters ...
    sae=MatchingPursuitTrainingSAEConfig(
        residual_threshold=0.1, # Residual threshold for convergence
        max_iterations=500, # Maximum number of iterations
        decoder_init_norm=1.0, # decoder_init_norm must be 1.0 for MP-SAEs
        d_in=1024, # Must match your hook point
        d_sae=16 * 1024,
        # ... other common SAE parameters from SAEConfig ...
    ),
    # ...
)
sparse_autoencoder = LanguageModelSAETrainingRunner(cfg).run()
```

**Practical tips for training Matching Pursuit SAEs**

- We recommend setting `max_iterations`, as this will greatly speed up training. MP-SAEs encode serially, so the more iterations needed in the encoding process, the slower the training will be. MP-SAEs can easily take 100x longer to train than a traditional SAE if this parameter is not set. `max_iterations` is not a parameter from the original MP-SAE paper, but we find training MP-SAEs without setting max iterations can be very slow.
- The `residual_threshold` parameter is used to control the convergence of the encoding process. This parameter is not scaled relative to the input norm, so it is up to you to determine a reasonable threshold, and a good threshold may likely be larger than 1.0. We recommend checking the `residual_norm` and `residual_threshold_converged_portion` metrics during training to see if activations are converging due to reaching the convergence threshold, and increasing `residual_threshold` if `residual_threshold_converged_portion` is very low or 0. Depending on the LLM / layer, you may need to set this to a higher value like 10 or even 50.
- If you want the MP-SAE to behave more like a true "serial TopK" SAE, set `residual_threshold` to `0`, set `stop_on_duplicate_support` to `True`, and set the `max_iterations` to the desired L0 of the SAE. It is still possible for the resulting L0 to be lower than `max_iterations` if the SAE selectes the same latent multiple times.This is equivalent to the MP-SAE implementation from the [Overcomplete library](https://github.com/KempnerInstitute/overcomplete).

**Differences between MP-SAEs paper and SAELens implementation**

- The original MP-SAEs paper does not use a decoder bias. Our implementation does use a decoder bias as we feel feel centering the SAE inputs is a good idea, but this can be disabled by setting `apply_b_dec_to_input=False` in the config.
- The MP-SAEs paper does not have a `max_iterations` parameter. However, we find that training without setting a max number of iterations is very slow. If you do not set this parameter, it will default to the input dimension. If you want to match the original paper, set this to `d_sae`.
- We have optimized the forward pass of the MP-SAE beyond what was in the original paper, but we have not yet succeeded in getting it to be as fast as a traditional SAE. Further optimization of this architecture would be welcome in a pull request!

### Training Gated SAEs

<!-- prettier-ignore-start -->
!!! warning "Warning: legacy architecture"
    Gated SAEs are no longer considered state-of-the-art, and are not recommended for most use cases. We recommend using BatchTopK or JumpReLU SAEs for best performance.
<!-- prettier-ignore-end -->

[Gated SAEs](https://arxiv.org/abs/2404.16014) are a legacy architecture designed to reduce shrinkage compared to standard L1 SAEs. To train a Gated SAE, provide a `GatedTrainingSAEConfig` to the `sae` field. Gated SAEs use the `l1_coefficient` parameter to control the sparsity of the SAE, similar to standard SAEs.

```python
from sae_lens import (
    LanguageModelSAERunnerConfig,
    LanguageModelSAETrainingRunner,
    GatedTrainingSAEConfig,
)

cfg = LanguageModelSAERunnerConfig( # Full config would be defined here
    # ... other LanguageModelSAERunnerConfig parameters ...
    sae=GatedTrainingSAEConfig(
        l1_coefficient=5.0, # Sparsity penalty coefficient
        d_in=1024, # Must match your hook point
        d_sae=16 * 1024,
        # ... other common SAE parameters from SAEConfig ...
    ),
    # ...
)
sparse_autoencoder = LanguageModelSAETrainingRunner(cfg).run()
```

## Fine-tuning an existing SAE

Use `from_pretrained_path` to initialize a new training run from a saved
training SAE. The path should point to a directory that can be loaded by
`TrainingSAE.load_from_disk`, such as a directory containing `cfg.json` and
`sae_weights.safetensors`. The runner loads the SAE weights and SAE config from
disk, then creates a fresh activation store, optimizer, scheduler, and trainer
state from the current `LanguageModelSAERunnerConfig`. The nested `sae` field is
still required when you build `LanguageModelSAERunnerConfig`, so keep it
consistent with the saved SAE. Training hyperparameters such as `l1_coefficient`
also come from the saved config, not from the nested `sae` field.

```python
import torch

from sae_lens import (
    LanguageModelSAERunnerConfig,
    LanguageModelSAETrainingRunner,
    LoggingConfig,
    StandardTrainingSAEConfig,
)

device = "cuda" if torch.cuda.is_available() else "cpu"

cfg = LanguageModelSAERunnerConfig(
    model_name="tiny-stories-1L-21M",
    hook_name="blocks.0.hook_mlp_out",
    dataset_path="apollo-research/roneneldan-TinyStories-tokenizer-gpt2",
    is_dataset_tokenized=True,
    streaming=True,
    sae=StandardTrainingSAEConfig(
        d_in=1024,
        d_sae=16 * 1024,
        apply_b_dec_to_input=True,
        normalize_activations="expected_average_only_in",
        l1_coefficient=5,
    ),
    from_pretrained_path="path/to/existing/training_sae",
    training_tokens=50_000_000,
    train_batch_size_tokens=4096,
    logger=LoggingConfig(log_to_wandb=False),
    device=device,
)

fine_tuned_sae = LanguageModelSAETrainingRunner(cfg).run()
fine_tuned_sae.save_inference_model("path/to/fine_tuned_sae")
```

Note that `from_pretrained_path` starts a brand new training run from the saved
weights. To continue an existing run exactly where it left off, use
`resume_from_checkpoint` instead — see [Checkpoints](#checkpoints).

### Fine-tuning a pretrained SAE from Hugging Face

To fine-tune an SAE from the [pretrained SAEs](pretrained_saes/index.md) list, or
from any Hugging Face repo that `SAE.from_pretrained` can load, load it with
`TrainingSAE.from_pretrained` and pass it to the runner as `override_sae`. Use the
loaded SAE's config as the runner's `sae` config, so the two always agree.

Released SAEs usually don't store their training hyperparameters, so the loaded
config has the default sparsity coefficient (`l1_coefficient`, or `l0_coefficient`
for JumpReLU SAEs). Set it yourself before training. Match the hook, context size and
`prepend_bos` that the SAE was trained with, which are stored in its metadata.

```python
import torch

from sae_lens import (
    LanguageModelSAERunnerConfig,
    LanguageModelSAETrainingRunner,
    LoggingConfig,
    TrainingSAE,
)

device = "cuda" if torch.cuda.is_available() else "cpu"

sae = TrainingSAE.from_pretrained(
    release="pythia-70m-deduped-res-sm",
    sae_id="blocks.2.hook_resid_post",
    device=device,
)
sae.cfg.l1_coefficient = 1.0  # choose the sparsity penalty for fine-tuning

cfg = LanguageModelSAERunnerConfig(
    model_name="EleutherAI/pythia-70m-deduped",
    hook_name=sae.cfg.metadata.hook_name,
    context_size=sae.cfg.metadata.context_size,
    prepend_bos=sae.cfg.metadata.prepend_bos,
    dataset_path="NeelNanda/pile-10k",  # the data to fine-tune on
    is_dataset_tokenized=False,
    streaming=True,
    sae=sae.cfg,
    training_tokens=1_000_000,
    train_batch_size_tokens=4096,
    lr=5e-5,
    logger=LoggingConfig(log_to_wandb=False),
    device=device,
)

fine_tuned_sae = LanguageModelSAETrainingRunner(cfg, override_sae=sae).run()
fine_tuned_sae.save_inference_model("path/to/fine_tuned_sae")
```

If the SAE's metadata has `model_from_pretrained_kwargs`, pass them to the runner as
`model_from_pretrained_kwargs` too, so the model produces the same activations the
SAE was trained on.

## Training multiple SAEs in parallel (experimental)

<!-- prettier-ignore-start -->
!!! warning "Experimental feature"
    Multi-SAE training is a new feature and the API may change. The V1 release intentionally omits CLI/argparse support, cached activations, `from_pretrained_path` per entry, and `compile_sae=True`. `compile_llm=True` is supported because the model is shared.
<!-- prettier-ignore-end -->

If you want to train a sweep of SAEs that share the same model — e.g., several `l1_coefficient` values at one hook point, or one SAE per layer for a layer-by-layer study — you can use [MultiSAETrainingRunner][sae_lens.MultiSAETrainingRunner] to run the LLM forward pass once per batch and feed the captured activations to every SAE in parallel. Each SAE keeps its own optimizer, learning-rate schedule, coefficient schedulers, activation scaler, and sparsity tracking, exactly as in single-SAE training; the runner just multiplexes the shared activation stream.

The runner accepts a dict of SAE configs and a hook-name spec. Pass `hook_names` as a single string when all SAEs share one hook, or as a dict when they don't. Different SAEs can use different architectures, but SAEs sharing a hook in V1 must agree on `d_in` and `hook_head_index`.

```python
from sae_lens import (
    MultiSAETrainingRunner,
    MultiSAETrainingRunnerConfig,
    StandardTrainingSAEConfig,
    TopKTrainingSAEConfig,
    LoggingConfig,
)

cfg = MultiSAETrainingRunnerConfig(
    saes={
        "h5_l1_low":  StandardTrainingSAEConfig(d_in=768, d_sae=16 * 1024, l1_coefficient=2.0),
        "h5_l1_high": StandardTrainingSAEConfig(d_in=768, d_sae=16 * 1024, l1_coefficient=5.0),
        "h10_topk":   TopKTrainingSAEConfig(d_in=768, d_sae=16 * 1024, k=64),
    },
    hook_names={
        "h5_l1_low":  "blocks.5.hook_resid_pre",
        "h5_l1_high": "blocks.5.hook_resid_pre",
        "h10_topk":   "blocks.10.hook_resid_pre",
    },
    # OR a single string when every SAE shares one hook:
    # hook_names="blocks.5.hook_resid_pre",

    model_name="gpt2",
    dataset_path="apollo-research/Skylion007-openwebtext-tokenizer-gpt2",
    training_tokens=int(1e8),
    train_batch_size_tokens=4096,
    output_path="output/sweep_run_1",
    logger=LoggingConfig(log_to_wandb=True, wandb_project="multi_sae_sweep"),
)

trained_saes = MultiSAETrainingRunner(cfg).run()  # dict[name, TrainingSAE]
```

Wandb metrics are namespaced by SAE name (e.g. `h5_l1_low/losses/overall_loss`) so per-SAE curves can be inspected side-by-side in one run. Built-in evals run sequentially per SAE; eval cost therefore scales linearly with the number of SAEs — if this becomes a bottleneck, raise `eval_every_n_wandb_logs` so evals run less often. You can also pass a custom per-SAE `evaluator` callable; it will be applied to every SAE with that SAE's single-hook view of the data provider.

Checkpointing follows the single-SAE layout but adds a per-SAE subdirectory inside each checkpoint:

```
checkpoints/<unique_id>/<n_training_samples>/
├── runner_cfg.json
├── activations_store.pt
├── h5_l1_low/
│   ├── sae_weights.safetensors
│   ├── cfg.json
│   ├── sparsity.safetensors
│   ├── trainer_state.pt
│   └── activation_scaler.json
├── h5_l1_high/...
└── h10_topk/...
```

Resume by passing `resume_from_checkpoint=<checkpoint_dir>`. The per-SAE keys in `cfg.saes` must exactly match the subdirectories saved in the checkpoint.

## CLI Runner

The SAE training runner can also be run from the command line via the `sae_lens.llm_sae_training_runner` module. This can be useful for quickly testing different hyperparameters or running training on a remote server. The command line interface is shown below. All options to the CLI are the same as the [LanguageModelSAERunnerConfig][sae_lens.LanguageModelSAERunnerConfig] with a `--` prefix. E.g., `--model_name` is the same as `model_name` in the config.

```bash
python -m sae_lens.llm_sae_training_runner --help
```

## Logging to Weights and Biases

For any real training run, you should be logging to Weights and Biases (WandB). This will allow you to track your training progress and compare different runs. To enable WandB, set `log_to_wandb=True`. The `wandb_project` parameter in the config controls the project name in WandB. You can also control the logging frequency with `wandb_log_frequency` and `eval_every_n_wandb_logs`.

A number of helpful metrics are logged to WandB, including the sparsity of the SAE, the mean squared error (MSE) of the SAE, dead features, and explained variance. These metrics can be used to monitor the training progress and adjust the training parameters. Below is a screenshot from one training run.

![screenshot](dashboard_screenshot.png)

## Best practices for real SAEs

It may sound daunting to train a real SAE but nothing could be further from the truth! You can typically train a decent SAE for a real LLM on a single A100 GPU in a matter of hours.

SAE Training best practices are still rapidly evolving, so the default settings in SAELens may not be optimal for real SAEs. Fortunately, it's easy to see what any SAE trained using SAELens used for its training configuration and just copy its values as a starting point! If there's a SAE on Huggingface trained using SAELens, you can see all the training settings used by looking at the `cfg.json` file in the SAE's repo. For instance, here's the [cfg.json](https://huggingface.co/jbloom/Gemma-2b-Residual-Stream-SAEs/blob/main/gemma_2b_blocks.12.hook_resid_post_16384/cfg.json) for a Gemma 2B standard SAE trained by Joseph Bloom. You can also get the config in SAELens as the second return value from `SAE.from_pretrained_with_cfg_and_sparsity()`. For instance, the same config mentioned above can be accessed as `cfg_dict = SAE.from_pretrained_with_cfg_and_sparsity("jbloom/Gemma-2b-Residual-Stream-SAEs", "gemma_2b_blocks.12.hook_resid_post_16384")[1]`. You can browse all SAEs uploaded to Huggingface via SAELens to get some inspiration with the [SAELens library tag](https://huggingface.co/models?library=saelens).

Some general performance tips:

- If your GPU supports it (most modern nvidia-GPUs do), setting `autocast=True` and `autocast_lm=True` in the config will dramatically speed up training, or you can set `dtype="bfloat16"` if you're OK with slightly less precision for the SAE weights (this is usually fine).
- You can try turning on `compile_sae=True` and `compile_llm=True`in the config to see if it makes training faster. Your mileage may vary though, compilation can be finicky.

## Checkpoints

Checkpoints allow you to save a snapshot of the SAE and sparsitity statistics during training. To enable checkpointing, set `n_checkpoints` to a value larger than 0. If WandB logging is enabled, checkpoints will be uploaded as WandB artifacts. To save checkpoints locally, the `checkpoint_path` parameter can be set to a local directory. You can also set `save_final_checkpoint=True` to save a final checkpoint after training is finished.

To resume training from a saved checkpoint, set `resume_from_checkpoint` to the path of the checkpoint when creating a `LanguageModelSAETrainingRunner`, or set `--resume_from_checkpoint` when running the CLI. This restores the SAE weights, optimizer state, scheduler state, activation store progress, and training counters, so the run continues exactly where it left off.

Checkpoint directories are saved under `checkpoint_path` as `<checkpoint_path>/<run_id>/<checkpoint_name>`, and contain `sae_weights.safetensors`, `trainer_state.pt`, `activations_store_state.safetensors`, and `activation_scaler.json`, all of which are required to resume.

```python

cfg = LanguageModelSAERunnerConfig(
    # ... other LanguageModelSAERunnerConfig parameters ...
    resume_from_checkpoint="checkpoints/run_id/final_100000000"
)
runner = LanguageModelSAETrainingRunner(cfg)
runner.run()

```

To instead start a fresh fine-tuning run from saved SAE weights, use `from_pretrained_path` — see [Fine-tuning an existing SAE](#fine-tuning-an-existing-sae).

## Optimizers and Schedulers

The SAE training runner uses the Adam optimizer with a constant learning rate by default. The optimizer betas can be controlled with the settings `adam_beta1` and `adam_beta2`.

The learning rate scheduler can be controlled with the `lr_scheduler_name` parameter. The available schedulers are: `constant` (default), `consineannealing`, and `cosineannealingwarmrestarts`. All schedulers can be used with linear warmup and linear decay, set via `lr_warm_up_steps` and `lr_decay_steps`.

To avoid dead features, it's often helpful to slowly increase the L1 penalty. This can be done by setting `l1_warm_up_steps` to a value larger than 0. This will linearly increase the L1 penalty over the first `l1_warm_up_steps` training steps.

## Training with TransformerBridge

Set `model_class_name = 'TransformerBridge'` to load the model as a TransformerLens `TransformerBridge` instead of a `HookedTransformer`. With TransformerLens 4.0 or later, this is the default. `TransformerBridge` runs the Hugging Face model directly rather than reimplementing it, so it supports models that `HookedTransformer` doesn't, and it replaces `HookedTransformer`, which TransformerLens 4.0 removed. TransformerLens hook names such as `hook_name = 'blocks.1.hook_resid_post'` work as before. Like `HookedTransformer.from_pretrained_no_processing`, the bridge uses the unprocessed weights, and `model_from_pretrained_kwargs` are passed to `TransformerBridge.boot_transformers`.

## Training on Huggingface Models

While TransformerLens is the recommended way to use SAELens, it is also possible to use any Huggingface AutoModelForCausalLM as the model. This is useful if you want to use a model that is not supported by TransformerLens, or if you cannot use TransformerLens due to memory or performance reasons. To use a Huggingface AutoModelForCausalLM, you can specify `model_class_name = 'AutoModelForCausalLM'` in the SAE config. Your hook points will then need to correspond to the named parameters of the Huggingface model rather than the typical TransformerLens hook points. For instance, if you were using GPT2 from Huggingface, you would use `hook_name = 'transformer.h.1'` rather than `hook_name = 'blocks.1.hook_resid_post'`. Otherwise everything should work the same as with TransformerLens models.

## Datasets, streaming, and context size

SAELens works with datasets hosted on Huggingface. However, these datsets are often very large and take a long time and a lot of disk space to download. To speed this up, you can set `streaming=True` in the config. This will stream the dataset from Huggingface during training, which will allow training to start immediately and save disk space.

The `context_size` parameter controls the length of the prompts fed to the model. Larger context sizes will result in better SAE performance, but will also slow down training. Each training batch will be tokens of size `train_batch_size_tokens x context_size`.

It's also possible to use pre-tokenized datasets to speed up training, since tokenization can be a bottleneck. To use a pre-tokenized dataset on Huggingface, update the `dataset_path` parameter and set `is_dataset_tokenized=True` in the config.

## Pretokenizing datasets

We also provider a runner, [PretokenizeRunner][sae_lens.PretokenizeRunner], which can be used to pre-tokenize a dataset and upload it to Huggingface. See [PretokenizeRunnerConfig][sae_lens.PretokenizeRunnerConfig] for all available options. We also provide a [pretokenizing datasets tutorial](https://github.com/decoderesearch/SAELens/blob/main/tutorials/pretokenizing_datasets.ipynb) with more details.

A sample run from the tutorial for GPT2 and the NeelNanda/c4-10k dataset is shown below.

```python
from sae_lens import PretokenizeRunner, PretokenizeRunnerConfig

cfg = PretokenizeRunnerConfig(
    tokenizer_name="gpt2",
    dataset_path="NeelNanda/c4-10k", # this is just a tiny test dataset
    shuffle=True,
    num_proc=4, # increase this number depending on how many CPUs you have

    # tweak these settings depending on the model
    context_size=128,
    begin_batch_token="bos",
    begin_sequence_token=None,
    sequence_separator_token="eos",

    # uncomment to upload to huggingface
    # hf_repo_id="your-username/c4-10k-tokenized-gpt2"

    # uncomment to save the dataset locally
    # save_path="./c4-10k-tokenized-gpt2"
)

dataset = PretokenizeRunner(cfg).run()
```

## List of Pretokenized datasets

Below is a list of pre-tokenized datasets that can be used with SAELens. If you have a dataset you would like to add to this list, please open a PR!

| Huggingface ID                                                                                                                                                                                 | Tokenizer               | Source Dataset                                                                             | context size | Created with SAELens                                                                                                                           |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- | ------------------------------------------------------------------------------------------ | ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| [chanind/openwebtext-gemma](https://huggingface.co/datasets/chanind/openwebtext-gemma)                                                                                                         | gemma                   | [Skylion007/openwebtext](https://huggingface.co/datasets/Skylion007/openwebtext)           | 8192         | [Yes](https://huggingface.co/datasets/chanind/openwebtext-gemma/blob/main/sae_lens.json)                                                       |
| [chanind/openwebtext-llama3](https://huggingface.co/datasets/chanind/openwebtext-llama3)                                                                                                       | llama3                  | [Skylion007/openwebtext](https://huggingface.co/datasets/Skylion007/openwebtext)           | 8192         | [Yes](https://huggingface.co/datasets/chanind/openwebtext-llama3/blob/main/sae_lens.json)                                                      |
| [apollo-research/Skylion007-openwebtext-tokenizer-EleutherAI-gpt-neox-20b](https://huggingface.co/datasets/apollo-research/Skylion007-openwebtext-tokenizer-EleutherAI-gpt-neox-20b)           | EleutherAI/gpt-neox-20b | [Skylion007/openwebtext](https://huggingface.co/datasets/Skylion007/openwebtext)           | 2048         | [No](https://huggingface.co/datasets/apollo-research/Skylion007-openwebtext-tokenizer-EleutherAI-gpt-neox-20b/blob/main/upload_script.py)      |
| [apollo-research/monology-pile-uncopyrighted-tokenizer-EleutherAI-gpt-neox-20b](https://huggingface.co/datasets/apollo-research/monology-pile-uncopyrighted-tokenizer-EleutherAI-gpt-neox-20b) | EleutherAI/gpt-neox-20b | [monology/pile-uncopyrighted](https://huggingface.co/datasets/monology/pile-uncopyrighted) | 2048         | [No](https://huggingface.co/datasets/apollo-research/monology-pile-uncopyrighted-tokenizer-EleutherAI-gpt-neox-20b/blob/main/upload_script.py) |
| [apollo-research/monology-pile-uncopyrighted-tokenizer-gpt2](https://huggingface.co/datasets/apollo-research/monology-pile-uncopyrighted-tokenizer-gpt2)                                       | gpt2                    | [monology/pile-uncopyrighted](https://huggingface.co/datasets/monology/pile-uncopyrighted) | 1024         | [No](https://huggingface.co/datasets/apollo-research/monology-pile-uncopyrighted-tokenizer-gpt2/blob/main/upload_script.py)                    |
| [apollo-research/Skylion007-openwebtext-tokenizer-gpt2](https://huggingface.co/datasets/apollo-research/Skylion007-openwebtext-tokenizer-gpt2)                                                 | gpt2                    | [Skylion007/openwebtext](https://huggingface.co/datasets/Skylion007/openwebtext)           | 1024         | [No](https://huggingface.co/datasets/apollo-research/Skylion007-openwebtext-tokenizer-gpt2/blob/main/upload_script.py)                         |
| [GulkoA/TinyStories-tokenized-Llama-3.2](https://huggingface.co/datasets/GulkoA/TinyStories-tokenized-Llama-3.2)                                                                               | llama3.2                | [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)           | 128          | [Yes](https://huggingface.co/datasets/GulkoA/TinyStories-tokenized-Llama-3.2/blob/main/sae_lens.json)                                          |

## Caching activations

The next step in improving performance beyond pre-tokenizing datasets is to cache model activations. This allows you to pre-calculate all the training activations for your SAE in advance so the model does not need to be run during training to generate activations. This allows rapid training of SAEs and is especially helpful for experimenting with training hyperparameters. However, pre-calculating activations can take a very large amount of disk space, so it may not always be possible.

SAELens provides a [CacheActivationsRunner][sae_lens.CacheActivationsRunner] class to help with pre-calculating activations. See [CacheActivationsRunnerConfig][sae_lens.CacheActivationsRunnerConfig] for all available options. This runner intentionally shares a lot of options with [LanguageModelSAERunnerConfig][sae_lens.LanguageModelSAERunnerConfig]. These options should be set identically when using the cached activations in training. The CacheActivationsRunner can be used as below:

```python
from sae_lens import CacheActivationsRunner, CacheActivationsRunnerConfig

cfg = CacheActivationsRunnerConfig(
    model_name="tiny-stories-1L-21M",
    hook_name="blocks.0.hook_mlp_out",
    dataset_path="apollo-research/roneneldan-TinyStories-tokenizer-gpt2",
    # ...
    new_cached_activations_path="./tiny-stories-1L-21M-cache",
    hf_repo_id="your-username/tiny-stories-1L-21M-cache", # To push to hub
)

CacheActivationsRunner(cfg).run()
```

To use the cached activations during training, set `use_cached_activations=True` and `cached_activations_path` to match the `new_cached_activations_path` above option in training configuration.

## Uploading SAEs to Huggingface

Once you have a set of SAEs that you're happy with, your next step is to share them with the world! SAELens has a `upload_saes_to_huggingface()` function which makes this easy to do. We also provide a [uploading saes to huggingface tutorial](https://github.com/decoderesearch/SAELens/blob/main/tutorials/uploading_saes_to_huggingface.ipynb) with more details.

You'll just need to pass a dictionary of SAEs to upload along with the huggingface repo id to upload to. The dictionary keys will become the folders in the repo where each SAE will be located. It's best practice to use the hook point that the SAE was trained on as the key to make it clear to users where in the model to apply the SAE. The values of this dictionary can be either an SAE object, or a path to a saved SAE object on disk from the `sae.save_model()` method.

A sample is shown below:

```python
from sae_lens import upload_saes_to_huggingface

saes_dict = {
    "blocks.0.hook_resid_pre": layer_0_sae,
    "blocks.1.hook_resid_pre": layer_1_sae,
    # ...
}

upload_saes_to_huggingface(
    saes_dict,
    hf_repo_id="your-username/your-sae-repo",
)
```
