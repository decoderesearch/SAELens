# CHANGELOG

## v6.61.5 (2026-12-28)

### Documentation

* docs: disallow isinstance checks for specific SAE classes (#898)

* docs: disallow isinstance checks in core library code

Co-Authored-By: Claude Opus 5.6 &lt;noreply@anthropic.com&gt;
Claude-Session: https://claude.ai/code/session_01XgiZ5bWRqbruK8wq3P1cJQ

* docs: limit isinstance rule to specific SAE classes

Co-Authored-By: Claude Opus 5.6 &lt;noreply@anthropic.com&gt;
Claude-Session: https://claude.ai/code/session_01XgiZ5bWRqbruK8wq3P1cJQ

* docs: allow isinstance checks for base classes such as Transcoder

Co-Authored-By: Claude Opus 5.6 &lt;noreply@anthropic.com&gt;
Claude-Session: https://claude.ai/code/session_01XgiZ5bWRqbruK8wq3P1cJQ

---------

Co-authored-by: Claude &lt;noreply@anthropic.com&gt; ([`7ae6469`](https://github.com/decoderesearch/SAELens/commit/7ae6469267b102afc7fcf1406b726a01cd551c19))

### Fix

* fix: keep finished eval results when an SAE fails (#897) ([`22296b3`](https://github.com/decoderesearch/SAELens/commit/22296b3d1e0595360d9bc3e79b2f872e42499946))

* fix: skip encoder metrics for SAEs without W_enc (#896) ([`d2d4d43`](https://github.com/decoderesearch/SAELens/commit/d2d4d436a7528ade4c3dafe3f9ea7bacd580583c))

## v6.61.4 (2026-12-28)

### Fix

* fix: keep user hooks when detaching transcoders and reject shared output hooks (#894) ([`7781ab0`](https://github.com/decoderesearch/SAELens/commit/7781ab0ac3ecc7b99528acd6ac3820440c87b0f2))

## v6.61.3 (2026-12-28)

### Fix

* fix: raise a clear error when pretokenizing with streaming and save_path (#895) ([`ab5a40c`](https://github.com/decoderesearch/SAELens/commit/ab5a40cde631dca26eadb9ae77a50429e722aa0e))

## v6.61.2 (2026-12-28)

### Fix

* fix: evaluate every eval_frequency steps in SyntheticSAERunner (#891) ([`cdc19b6`](https://github.com/decoderesearch/SAELens/commit/cdc19b6bab567360e7725cfb30f6e2a15d1067b5))

## v6.61.1 (2026-12-28)

### Fix

* fix: reduce only broadcast dimensions in JumpReLU and Step backward (#890) ([`3780cd3`](https://github.com/decoderesearch/SAELens/commit/3780cd36473b13cca32d0ac44f9e4ff4c44a779b))

## v6.61.0 (2026-12-28)

### Feature

* feat: block-sparse featurizers (BSFs) (#844) ([`1bcd275`](https://github.com/decoderesearch/SAELens/commit/1bcd2757b1e11bcfa580a4433f7b8fcae8579288))

## v6.60.9 (2026-12-27)

### Performance

* perf: skip AuxK when its coefficient is zero (#889) ([`f548ede`](https://github.com/decoderesearch/SAELens/commit/f548ededc89d014ecf73397ac5c53d80533d5f6f))

## v6.60.8 (2026-12-27)

### Fix

* fix: compute only the requested metrics when the evals CLI gets --compute_* flags (#886) ([`63b374a`](https://github.com/decoderesearch/SAELens/commit/63b374ae89050763b0c2f2764063f29ab068703a))

## v6.60.7 (2026-12-27)

### Fix

* fix: support trainable and low-precision features in synthetic MCC (#884) ([`e675d91`](https://github.com/decoderesearch/SAELens/commit/e675d916eac894bf6f4610b6484c7a01789919da))

* fix: fire hook_sae_output in transcoders (#887) ([`4d72284`](https://github.com/decoderesearch/SAELens/commit/4d72284f79b5bb2ef29d35670806a621d81c3f72))

## v6.60.6 (2026-12-27)

### Fix

* fix: round BatchTopK activation count to the nearest integer (#888) ([`064960e`](https://github.com/decoderesearch/SAELens/commit/064960e7c7e517a25a5f512c4ffc2a9fbca7f6b3))

## v6.60.5 (2026-12-27)

### Fix

* fix: keep SyntheticModel firing statistics in save/load and .to() (#865) ([`6186268`](https://github.com/decoderesearch/SAELens/commit/618626891d47b077148118fdd6cb37a9092160d1))

* fix: use the sequence settings from the SAE metadata in ActivationsStore.from_sae (#885) ([`7a1a9e4`](https://github.com/decoderesearch/SAELens/commit/7a1a9e46e1c401c719a62c976e2fee5b4095ebca))

* fix: reload the model in multiple_evals when model_from_pretrained_kwargs differ (#882) ([`b826613`](https://github.com/decoderesearch/SAELens/commit/b826613de490a5f65cc9fa946ac5fda681806438))

## v6.60.4 (2026-12-27)

### Fix

* fix: clear stale hierarchies when overwriting synthetic models (#879) ([`3ccc3df`](https://github.com/decoderesearch/SAELens/commit/3ccc3dfc05c1e63a6ad697290a052ca43a93c1e3))

* fix(analysis): unsqueeze 1D token tensors in compute_exclusion_mask (#876) ([`d9aaf6f`](https://github.com/decoderesearch/SAELens/commit/d9aaf6f9921f13ecdb741d4ce409c2dcb304c389))

## v6.60.3 (2026-12-27)

### Fix

* fix(transcoder): raise an error when folding activation scaling or whitening (#871) ([`b7f81c9`](https://github.com/decoderesearch/SAELens/commit/b7f81c96e22298294c37cba01c679e1be2181ad9))

## v6.60.2 (2026-12-27)

### Fix

* fix: load signed sparsify TopK SAEs as AbsTopK (#872) ([`71ca97a`](https://github.com/decoderesearch/SAELens/commit/71ca97a69f2a3ab8b56e61fe3419b11d7d99d6c1))

* fix: keep repaired correlation matrices positive definite in float32 (#869) ([`fab4522`](https://github.com/decoderesearch/SAELens/commit/fab45229386f3565d6d79e028b1253819eac58db))

## v6.60.1 (2026-12-27)

### Fix

* fix: use Neuronpedia&#39;s model name in quick list links (#880) ([`0ef1b40`](https://github.com/decoderesearch/SAELens/commit/0ef1b40f042672771ce3685a72d40e281b22b509))

* fix: apply the error term in TemporalSAE.forward (#875) ([`66b292a`](https://github.com/decoderesearch/SAELens/commit/66b292a6eaddfba230591685582ee8a0c5e849d0))

* fix: validate seqpos_slice in MultiSAETrainingRunnerConfig (#874) ([`c05c34e`](https://github.com/decoderesearch/SAELens/commit/c05c34e20e000f7f84511dfd1ce23da571356493))

* fix: record the training version in the SAE metadata (#873) ([`a3da313`](https://github.com/decoderesearch/SAELens/commit/a3da313570dde4142cd5d2b8f85521959bb6ec9a))

## v6.60.0 (2026-12-26)

### Feature

* feat: add Inkling 2 Mini SAEs to the pretrained SAE list (#878) ([`08c1e72`](https://github.com/decoderesearch/SAELens/commit/08c1e728992845fb991763da6583a0e1f772b2c6))

### Fix

* fix: reject unknown keys in HierarchyNode.from_dict and correct the docs example (#870) ([`5308993`](https://github.com/decoderesearch/SAELens/commit/5308993e32775040a1a7dc4bc4d080f0093096ec))

* fix: pick the mutual exclusion winner uniformly on the sparse path (#868) ([`7883a7e`](https://github.com/decoderesearch/SAELens/commit/7883a7ec899759ccee5ef1ef584ee60a8a220eb0))

* fix: don&#39;t deep-copy the evaluator in MultiSAETrainingRunnerConfig.to_dict (#866) ([`b285e51`](https://github.com/decoderesearch/SAELens/commit/b285e511eb7e5263089465ff3b1d62e286db6024))

* fix(config): raise ValueError when CacheActivationsRunnerConfig buffer is smaller than one batch (#867) ([`200feb7`](https://github.com/decoderesearch/SAELens/commit/200feb70997902802a2d4b53cc88533fb43a9d20))

* fix: list dataset repos as datasets in the HF sync check (#877) ([`2246072`](https://github.com/decoderesearch/SAELens/commit/2246072be4562f4d46cb8347a3b42d0061ce2000))

## v6.59.1 (2026-12-22)

### Build

* build: write the sdist in pax tar format by bumping uv_build to 0.14 (#863) ([`e8d0e57`](https://github.com/decoderesearch/SAELens/commit/e8d0e576cae52b1d84f031432b676af7111170a6))

### Fix

* fix: scale BeFOND activations by decoder norm, with a unit-norm W_dec (#864) ([`abca859`](https://github.com/decoderesearch/SAELens/commit/abca8596b254529b1f0dd81048b8555b15f01e51))

## v6.59.0 (2026-12-22)

### Feature

* feat: add inference support for BeFOND SAEs (#839) ([`69c47eb`](https://github.com/decoderesearch/SAELens/commit/69c47ebd96f3f77111f883999693c51aa1f92db7))

## v6.58.1 (2026-12-22)

### Fix

* fix: restart iterable_sequences in ActivationsStore reset_input_dataset and shuffle_input_dataset (#853) ([`326fb78`](https://github.com/decoderesearch/SAELens/commit/326fb78977861c90c732e138cb45c4d4f02c8b92))

* fix: make loaded SAE weights contiguous (#862) ([`eb0a5ae`](https://github.com/decoderesearch/SAELens/commit/eb0a5ae0a2bdf3e26bc976360410bed72b221c31))

* fix: treat an alias and its resolved name as the same hook in SAETransformerBridge (#859) ([`0297268`](https://github.com/decoderesearch/SAELens/commit/0297268bc238764579a55ff0ccbb99db2988352c))

## v6.58.0 (2026-12-22)

### Feature

* feat: add TopK transcoder and TopK skip transcoder (#854) ([`38a8582`](https://github.com/decoderesearch/SAELens/commit/38a85824f2f32055cc0e5b937094786ab0765365))

### Fix

* fix: write non-finite eval metrics as null instead of -1 (#857) ([`e9dc5ec`](https://github.com/decoderesearch/SAELens/commit/e9dc5ecbe6b00c0d7646081cdea8bdb3ddafe717))

* fix(evals): temporarily disable SAE _use_error_term during evaluation (#852) ([`727f0fc`](https://github.com/decoderesearch/SAELens/commit/727f0fcb09e90704e7e65854a5973a509a70256d))

* fix: subtract b_dec when loading sparsify SAEs (#861) ([`44ce505`](https://github.com/decoderesearch/SAELens/commit/44ce50506826e44ab46ce8926c00c43119ccd204))

## v6.57.4 (2026-12-22)

### Fix

* fix: read Gemma Scope 2 transcoder input after the pre-MLP norm (#860) ([`54c5005`](https://github.com/decoderesearch/SAELens/commit/54c500581debc0431b1b5339972d89853cf638e8))

* fix: accept unbatched 1D inputs in MatchingPursuit SAEs (#858) ([`bba7a24`](https://github.com/decoderesearch/SAELens/commit/bba7a24fb21b68b4069eba0120bec14a9825a56e))

### Test

* test: memoize HF hub metadata calls per test worker to stay under HF&#39;s rate limit (#851) ([`bd7856a`](https://github.com/decoderesearch/SAELens/commit/bd7856ab7a116b706f06e5a5a5a7cd1376bbc9d7))

## v6.57.3 (2026-12-22)

### Fix

* fix(saes): apply reshape_fn_out in MatryoshkaBatchTopKTrainingSAE for hook_z (#856) ([`179d779`](https://github.com/decoderesearch/SAELens/commit/179d779015c16595f5a3967391fca8d567fc6fe2))

## v6.57.2 (2026-12-17)

### Chore

* chore: Add Claude Code review workflow for pull requests (#850) ([`d5bd859`](https://github.com/decoderesearch/SAELens/commit/d5bd85999c5876e7e68812b1258ef5085e6fd34f))

### Fix

* fix: keep SAE dtype and device in sync after half(), cuda() and other Module casts (#848) ([`fa8e83d`](https://github.com/decoderesearch/SAELens/commit/fa8e83da60aaa8177fc26e7f557dad42567b8675))

* fix: accept alias names for SAE hook points on SAETransformerBridge (#845) ([`c407b2e`](https://github.com/decoderesearch/SAELens/commit/c407b2ed492244d4aeb942d096189db703761472))

* fix: fully detach the old SAE or transcoder when add_sae replaces it (#849) ([`47d01c4`](https://github.com/decoderesearch/SAELens/commit/47d01c47645aecd30fd51b846fc96937fb06a3f6))

* fix: avoid NaN in constant_norm_rescale for zero-norm inputs (#847) ([`227507c`](https://github.com/decoderesearch/SAELens/commit/227507c8ea97a8950fd8986491e5f9209233335e))

* fix(saes): slice feature axis with ellipsis in MatryoshkaBatchTopKTrainingSAE (#846) ([`c5e7288`](https://github.com/decoderesearch/SAELens/commit/c5e72888586b9e58d6796f6c9f0e874bd971fcd5))

## v6.57.1 (2026-12-12)

### Fix

* fix: increment n_training_steps before periodic checkpointing (#841) ([`d2a5d58`](https://github.com/decoderesearch/SAELens/commit/d2a5d58cb5e43eed6b0f4e658940e52b7465cc68))

## v6.57.0 (2026-12-12)

### Documentation

* docs: make the custom SAE guide&#39;s code examples run (#840) ([`97bbac4`](https://github.com/decoderesearch/SAELens/commit/97bbac4cb92e273b25757ef812070d1b584e5e45))

### Feature

* feat: support exclude_special_tokens in SAETransformerBridge (#843) ([`c740c21`](https://github.com/decoderesearch/SAELens/commit/c740c21812566b9aeda3c8d4a07c4a37dc829123))

### Fix

* fix: ignore zero activations in sparse hierarchy_modifier (#842) ([`98fb547`](https://github.com/decoderesearch/SAELens/commit/98fb5472122c8b1e16ef9e973a5323690bf92cd9))

## v6.56.17 (2026-12-09)

### Fix

* fix: keep JumpReLUTrainingSAE threshold non-negative after optimizer.step() (#837) ([`ca1d1f9`](https://github.com/decoderesearch/SAELens/commit/ca1d1f910a3755912747a9825554fe6f0a67f593))

## v6.56.16 (2026-12-09)

### Ci

* ci: remove the Claude code review workflow (#836) ([`968dea7`](https://github.com/decoderesearch/SAELens/commit/968dea742f341e96e8c2056d89596a5061f6a4b7))

### Fix

* fix: declare the weight processing gpt2-small-hook-z-kk was trained on (#838) ([`1e2990f`](https://github.com/decoderesearch/SAELens/commit/1e2990f6c2e07e5038f54a3086579cebff573918))

## v6.56.15 (2026-12-06)

### Fix

* fix: reject constant_norm_rescale and layer_norm when training TopK-based SAEs (#835) ([`c9b3a53`](https://github.com/decoderesearch/SAELens/commit/c9b3a536aff848adbd30f0742288f3e44e7c8ec4))

## v6.56.14 (2026-12-06)

### Fix

* fix: do not keep tokenizer-added special tokens when pretokenizing (#826) ([`7bf2339`](https://github.com/decoderesearch/SAELens/commit/7bf2339798ec68f41416509151994b930004d15f))

## v6.56.13 (2026-12-06)

### Fix

* fix: keep BatchTopK&#39;s float64 threshold when loading with load_from_disk (#834) ([`1b83c68`](https://github.com/decoderesearch/SAELens/commit/1b83c68a56b9fc35a5e7b252921c5579a8763446))

## v6.56.12 (2026-12-06)

### Fix

* fix: accept a local path for a pretokenized dataset (#823) ([`0009bc8`](https://github.com/decoderesearch/SAELens/commit/0009bc831c7091722b3d67105c6b03f54ade313d))

* fix: raise a clear error when run_evals is given a transcoder (#833) ([`7d68f44`](https://github.com/decoderesearch/SAELens/commit/7d68f449d41c0696948638051d9888b16f0ce242))

### Test

* test: run the tiny-model eval tests on TransformerBridge too (#832) ([`c76a774`](https://github.com/decoderesearch/SAELens/commit/c76a774481a034fd3ca907e6dfa23049d7a8a034))

## v6.56.11 (2026-12-06)

### Fix

* fix: draw fresh correlation matrices when no seed is given (#828) ([`f3ba4d7`](https://github.com/decoderesearch/SAELens/commit/f3ba4d7862e211128baa7721e527640b268f3bb8))

## v6.56.10 (2026-12-06)

### Fix

* fix: don&#39;t restart cosine warm restarts at peak LR after the last cycle (#827) ([`623e4b4`](https://github.com/decoderesearch/SAELens/commit/623e4b4fea7ad9e0fb0ca9b9d4578f356c35b8cf))

* fix: cast and normalise the input in the gated auxiliary loss (#825) ([`e60e0ca`](https://github.com/decoderesearch/SAELens/commit/e60e0caec99ea0ef73d7504b117d996eb03119b7))

## v6.56.9 (2026-12-06)

### Fix

* fix: resume cached activations from the checkpointed row (#824) ([`eb9601c`](https://github.com/decoderesearch/SAELens/commit/eb9601cc6317e512de2eba7fac0b2b1ee5ddf15d))

* fix: restore the activations store before prefetching when resuming (#822) ([`7777433`](https://github.com/decoderesearch/SAELens/commit/77774339cf621fe52e627969a116a748875508cb))

* fix: upload training SAE objects in their inference format (#821) ([`82f9cbe`](https://github.com/decoderesearch/SAELens/commit/82f9cbe35eaa82fc1a942cb1310cf91ee058ee64))

* fix: reject begin_batch_token_id with context_size=1 instead of yielding batches forever (#820) ([`24c952c`](https://github.com/decoderesearch/SAELens/commit/24c952c907e73a22f07e3f7a051c6db07070460a))

## v6.56.8 (2026-12-04)

### Fix

* fix: give SAEs their own hook names back after they are removed from a model (#819) ([`3cc0515`](https://github.com/decoderesearch/SAELens/commit/3cc051520cc6ebca3f4b610bbc69b149051fda30))

* fix: use full TemporalSAE reconstruction in evals (#814) ([`5c04751`](https://github.com/decoderesearch/SAELens/commit/5c04751108b420bb42c1efb81ec3bc609cf70203))

* fix: fire hook_sae_acts_post in MatchingPursuit SAEs (#818) ([`c87d081`](https://github.com/decoderesearch/SAELens/commit/c87d08188b2d6bbc48ced277392121a6a36cd30e))

## v6.56.7 (2026-12-04)

### Fix

* fix(training): preserve integer token IDs when loading cached activations (#815) ([`78161e9`](https://github.com/decoderesearch/SAELens/commit/78161e90a25ee6f2e401e7ea325e81cd88420b5f))

* fix: load cached activations that were saved with a seqpos_slice (#817) ([`fbe84cd`](https://github.com/decoderesearch/SAELens/commit/fbe84cd2cea958ef6943e87a49cc413fbf938660))

* fix: skip already passed checkpoints when resuming training (#816) ([`f58d619`](https://github.com/decoderesearch/SAELens/commit/f58d619d92e46bf05c876fa099bb496c5e60a702))

## v6.56.6 (2026-12-02)

### Fix

* fix: make relative reconstruction bias independent of eval batch size (#813) ([`e8c1c6d`](https://github.com/decoderesearch/SAELens/commit/e8c1c6dbca2d1c4f09623c43ab3c32bedde55c82))

## v6.56.5 (2026-11-27)

### Documentation

* docs: show how to fine-tune a pretrained SAE from Hugging Face (#808) ([`c06ff2f`](https://github.com/decoderesearch/SAELens/commit/c06ff2fe567e4d002936c1ae74a23ad267e00c28))

* docs: show how to steer with multiple SAE features (#807) ([`4fe97de`](https://github.com/decoderesearch/SAELens/commit/4fe97defaa6b8c6e880caeba42369dccade523cb))

### Fix

* fix: save the SAE and trainer state when LanguageModelSAETrainingRunner is interrupted (#811) ([`c46c3e5`](https://github.com/decoderesearch/SAELens/commit/c46c3e52bf566c40ee297de0b8aaa0d192e31fbc))

* fix: scale b_dec for Gemma Scope embedding SAEs (#810) ([`aea1d42`](https://github.com/decoderesearch/SAELens/commit/aea1d427a2c4a9c8c38c1e2aee50b33517349374))

## v6.56.4 (2026-11-26)

### Documentation

* docs: fix dead TransformerLens Main Demo links (#809) ([`e3a8a21`](https://github.com/decoderesearch/SAELens/commit/e3a8a21be0d723d8a092b1ca3caf52db93dd16fe))

### Fix

* fix: train TopK SAEs with sparse activations when rescaling by decoder norm (#801) ([`22f7d1e`](https://github.com/decoderesearch/SAELens/commit/22f7d1efffb12e6ed5601de290ca189af80e4a55))

## v6.56.3 (2026-11-26)

### Fix

* fix: apply cfg.seed in the SAE training runners (#800) ([`26b751b`](https://github.com/decoderesearch/SAELens/commit/26b751b686fed08cd67f7ec81926ab3f9e70ac71))

* fix: return the list URL from make_neuronpedia_list_with_features when open_browser=False (#806) ([`47f560a`](https://github.com/decoderesearch/SAELens/commit/47f560ac33f18b52baec818f247a9dca59f60d36))

* fix: eval cosine similarities are NaN for zero-norm vectors (#805) ([`3585afb`](https://github.com/decoderesearch/SAELens/commit/3585afb88af424a4bb21be5a5d21a42e4b2af6e0))

* fix: return a torch.device for HookedMamba&#39;s input token device (#804) ([`d95c9ed`](https://github.com/decoderesearch/SAELens/commit/d95c9edd17a1c3625626aafe6d8f2d178cfe35d5))

## v6.56.2 (2026-11-25)

### Fix

* fix: let BatchTopKTrainingSAE run on MPS (#802) ([`f9706dd`](https://github.com/decoderesearch/SAELens/commit/f9706dd3810b42ecf6b4a5313c7b6d206de65949))

## v6.56.1 (2026-11-20)

### Fix

* fix: _validate_seqpos rejecting valid step_size of 1 (#681) ([`d7ec154`](https://github.com/decoderesearch/SAELens/commit/d7ec154c42f4a34f94446ce95ad91f23e7dbc304))

### Test

* test: make fewer Hugging Face requests so CI stays under the rate limit (#799) ([`3235edf`](https://github.com/decoderesearch/SAELens/commit/3235edfd69aa42913b9db47c3735fdd96715a0ee))

## v6.56.0 (2026-11-19)

### Feature

* feat: rename n_batches_in_buffer to n_sequences_in_buffer (#756) ([`e456823`](https://github.com/decoderesearch/SAELens/commit/e45682358c3de8816cb718646364a08a8b40aacb))

## v6.55.8 (2026-11-19)

### Fix

* fix: run_evals and covariance_whitening crash on MPS (no float64) (#797) ([`3860f42`](https://github.com/decoderesearch/SAELens/commit/3860f4218965694355a8014e1f47fd48f3bc3844))

## v6.55.7 (2026-11-19)

### Fix

* fix: resolve list-valued hook aliases in SAETransformerBridge (#796) ([`b3d62c1`](https://github.com/decoderesearch/SAELens/commit/b3d62c12878f68b3c8e09b5929dac6f60fe77c92))

## v6.55.6 (2026-11-19)

### Fix

* fix: accept cache name filters when stopping proxy forwards (#798) ([`13995f2`](https://github.com/decoderesearch/SAELens/commit/13995f29cdf3a6f2852f37573d127caad411ece9))

* fix: keep Matryoshka decoding finite for zero-norm decoder rows (#795) ([`d587d20`](https://github.com/decoderesearch/SAELens/commit/d587d2087b7689798a99f15bc5c7c8a1a0a61fda))

* fix: add embedding SAEs to the canonical Gemma Scope res releases (#794) ([`bdb1b3a`](https://github.com/decoderesearch/SAELens/commit/bdb1b3a4250289545396aa8215e910894576aee8))

* fix: drop context_size from feature window token counts in verbose log (#792) ([`5d1bcc6`](https://github.com/decoderesearch/SAELens/commit/5d1bcc6300f2653f4a075207f1133cd4216fe3b3))

* fix: load TransformerBridge models with a device_map (#790) ([`b3bd135`](https://github.com/decoderesearch/SAELens/commit/b3bd13582d6d3c518ece5a2574f0382a55c2ffe5))

### Test

* test: run cache activations runner tests on TransformerBridge (#791) ([`f82b5a2`](https://github.com/decoderesearch/SAELens/commit/f82b5a2c23f03e10eb1b705f2b778d635bc3d832))

* test: use the default model class in test runner configs (#788) ([`a4eb502`](https://github.com/decoderesearch/SAELens/commit/a4eb502fc6a5baf4145e272902e3192f0afb6f82))

## v6.55.5 (2026-11-13)

### Fix

* fix: load old TransformerLens-format models with TransformerBridge (#789) ([`bc9f655`](https://github.com/decoderesearch/SAELens/commit/bc9f6550bbcf6e892cf5c90f378b0c4961ed7456))

## v6.55.4 (2026-11-11)

### Fix

* fix: return SAETransformerBridge from boot_native and boot_tl_legacy (#787) ([`d3025c5`](https://github.com/decoderesearch/SAELens/commit/d3025c5f0966feafa341421b707273a5dbeb35ad))

## v6.55.3 (2026-11-11)

### Fix

* fix: keep hooks working after an SAE is removed from SAETransformerBridge (#786) ([`03e8b8c`](https://github.com/decoderesearch/SAELens/commit/03e8b8c37ad09fb0becff8b125d35e8cda2e4125))

## v6.55.2 (2026-11-11)

### Fix

* fix: accept weight processing kwargs in SAETransformerBridge.boot_transformers (#785) ([`361d141`](https://github.com/decoderesearch/SAELens/commit/361d141fdd03fd56b6a1e3e358880e774da70184))

## v6.55.1 (2026-11-10)

### Fix

* fix: load sparsify SAEs with the correct W_dec orientation and d_sae (#778) ([`6758b12`](https://github.com/decoderesearch/SAELens/commit/6758b120543cf22fc697196b16bd282d3c766406))

* fix: include decoder norm in Llama Scope JumpReLU threshold (#782) ([`8d0dd11`](https://github.com/decoderesearch/SAELens/commit/8d0dd11b62f468c71994348c4482e43d0ea911bd))

* fix: keep top-k decoding finite for zero-norm decoder rows (#783) ([`1ba1c8b`](https://github.com/decoderesearch/SAELens/commit/1ba1c8bf968a5e12165e9841b14d9d9f43f25b8d))

* fix: average eval metrics in float64 so low-precision runs are not rounded (#781) ([`c660548`](https://github.com/decoderesearch/SAELens/commit/c66054837fb5cfa8c214f0b09f1e23b9c40d5700))

* fix: remove release-level keys nested in a gpt2-small-res_scefr-ajt SAE entry (#780) ([`a7f07a9`](https://github.com/decoderesearch/SAELens/commit/a7f07a96ecd07a38f9d719a6a8650b983954d062))

* fix: omit featurewise density metrics from run_evals unless requested (#779) ([`183d255`](https://github.com/decoderesearch/SAELens/commit/183d255a7ba533b862f5b00052c2da5c3751e764))

* fix: run the evals CLI on transformer-lens 4 (#784) ([`d53c55b`](https://github.com/decoderesearch/SAELens/commit/d53c55bdb2a8bfc5ed58561ff081de5990c57d46))

## v6.55.0 (2026-11-05)

### Feature

* feat: support transformer-lens 4.x (requires transformer-lens 3.0+) (#739) ([`3f96e17`](https://github.com/decoderesearch/SAELens/commit/3f96e17037f27d10a528eb85c7447d54c3adbddc))

* feat: add model_class_name=&#34;TransformerBridge&#34; for loading models (#777) ([`1f750f1`](https://github.com/decoderesearch/SAELens/commit/1f750f143c33ecf4c344b144cc8f3163024f9b57))

### Fix

* fix: apply the skip connection when HookedSAETransformer splices in a skip transcoder (#768) ([`ab7ab69`](https://github.com/decoderesearch/SAELens/commit/ab7ab69aa6b1f4ca449ac32e377eb60ab8aca14e))

## v6.54.14 (2026-11-02)

### Fix

* fix: skip excluded tokens in the zero-ablation baseline (#773) ([`b86b53a`](https://github.com/decoderesearch/SAELens/commit/b86b53aa7ef219562733977349cd638560c1c7ee))

## v6.54.13 (2026-11-02)

### Fix

* fix: densify sparse tensors in eval_sae_on_synthetic_data (#774) ([`679a0d2`](https://github.com/decoderesearch/SAELens/commit/679a0d2f4bfede6803e09a4bd3dbb66895fdc94e))

* fix: promote low-precision activations before computing eval metrics (#775) ([`32549ce`](https://github.com/decoderesearch/SAELens/commit/32549ceb9d1534d5ac791f8ecfb8b6e00c0c6ff5))

* fix: draw fresh firing probabilities when no seed is given (#776) ([`dcd9c3e`](https://github.com/decoderesearch/SAELens/commit/dcd9c3e1d38b61a14a587b43a73ea1762d7ae290))

## v6.54.12 (2026-10-20)

### Ci

* ci: pin pymdown-extensions to fix docs build and build docs on PRs (#772) ([`3c1f18d`](https://github.com/decoderesearch/SAELens/commit/3c1f18d5859c285dfec02689d18652b5b67bbba5))

### Fix

* fix: drop removed lighteval/MATH from multiple_evals default datasets (#770) ([`30b944e`](https://github.com/decoderesearch/SAELens/commit/30b944e430558cc51428d18dc004768d7e9dc1d4))

## v6.54.11 (2026-10-20)

### Fix

* fix: store pretrained SAE paths as str so the HF sync check runs again (#769) ([`b7166f1`](https://github.com/decoderesearch/SAELens/commit/b7166f1c52f17e5fcf19f718bc208a5fd6f2215c))

## v6.54.10 (2026-10-20)

### Fix

* fix: fold activation norm scaling factor into matching pursuit residual threshold (#771) ([`ed57c7c`](https://github.com/decoderesearch/SAELens/commit/ed57c7c8a4fc2c750aabd376edd9d2e00eac7006))

## v6.54.9 (2026-10-20)

### Fix

* fix: fold activation norm scaling factor into BatchTopK threshold (#764) ([`41dbc66`](https://github.com/decoderesearch/SAELens/commit/41dbc669f159538d332b5cc505f2a03191c1f0a2))

## v6.54.8 (2026-10-20)

### Fix

* fix: prefetch worker cleanup after training stops (#767) ([`ba587af`](https://github.com/decoderesearch/SAELens/commit/ba587afa59b1e6394dffffa177ca38ed0cb9f67c))

## v6.54.7 (2026-10-20)

### Fix

* fix: weight activation norm estimates by observation count (#766) ([`1815acb`](https://github.com/decoderesearch/SAELens/commit/1815acbc55b865b707a6dbbcc5a520274457219d))

## v6.54.6 (2026-10-19)

### Fix

* fix: forward model kwargs to reconstruction evaluation (#765) ([`83c7b9b`](https://github.com/decoderesearch/SAELens/commit/83c7b9bd065e90acda5d29b32bd020192a23319c))

## v6.54.5 (2026-10-14)

### Fix

* fix: honor standalone feature-density evaluation (#762) ([`d0f8fc1`](https://github.com/decoderesearch/SAELens/commit/d0f8fc1e7dbc254092769d6bef5cbb8adc7959dd))

### Performance

* perf(evals): skip unused feature-density masking (#755) ([`82fe983`](https://github.com/decoderesearch/SAELens/commit/82fe9832819839ab446d3b35990d10813c3e4db5))

## v6.54.4 (2026-10-13)

### Fix

* fix: Preserve disabled whitening when saving activation scalers (#758) ([`15d83eb`](https://github.com/decoderesearch/SAELens/commit/15d83eb1302f34f1b2e432210da090f0f0b7fc03))

## v6.54.3 (2026-10-13)

### Fix

* fix: reset sparsity stats after a full feature_sampling_window of steps (#757) ([`3ef8504`](https://github.com/decoderesearch/SAELens/commit/3ef8504a3390c4b4188877d226c8686d71f6786d))

## v6.54.2 (2026-10-13)

### Fix

* fix: load Gemma Scope 2 affine skip connections in the correct orientation (#761) ([`324939e`](https://github.com/decoderesearch/SAELens/commit/324939e149c888095deb1511d04901910b431eaa))

## v6.54.1 (2026-10-13)

### Fix

* fix: reject non-positive token batching context sizes (#759) ([`36d8663`](https://github.com/decoderesearch/SAELens/commit/36d86638a2bab9396705096d50fed943a9ce9120))

## v6.54.0 (2026-10-04)

### Feature

* feat: fold decoder norms at load time via fold_W_dec_norm=True (#735) ([`33ea55f`](https://github.com/decoderesearch/SAELens/commit/33ea55f7b31ea3b448b0c0696bf9d4deaef5da5c))

## v6.53.1 (2026-10-04)

### Documentation

* docs: point SynthSAEBench-16k docs to the v2 model (#753) ([`a4d3881`](https://github.com/decoderesearch/SAELens/commit/a4d3881306d6ea31ded22eb18af6a97a89378204))

### Fix

* fix(evals): preserve excluded tokens during SAE reconstruction (#754)

] ([`191d44e`](https://github.com/decoderesearch/SAELens/commit/191d44ebd67e8dd6e065015a12b6d0fb6bd42e54))

## v6.53.0 (2026-10-02)

### Feature

* feat: add AbsTopK bidirectional SAE variant (#736) ([`1579edc`](https://github.com/decoderesearch/SAELens/commit/1579edce2ebcef6d99eee142bf66bfac506df545))

### Test

* test: memoize HfApi.list_repo_files to avoid HF rate limits in CI (#752) ([`89307d8`](https://github.com/decoderesearch/SAELens/commit/89307d892c1e3bfb4d626c523dd233e75f70ffda))

## v6.52.0 (2026-10-02)

### Feature

* feat: Add covariance whitening normalization option (#697) ([`e378d01`](https://github.com/decoderesearch/SAELens/commit/e378d019155a551799c87e198a766336e7a9b479))

### Fix

* fix: avoid deadlock when a multi-SAE user evaluator reads from the prefetcher (#751) ([`772379e`](https://github.com/decoderesearch/SAELens/commit/772379ec6bdefe2aedeb2552b0211b9327e53268))

## v6.51.8 (2026-10-02)

### Ci

* ci: run tests in parallel with pytest-xdist (#750) ([`c69fdef`](https://github.com/decoderesearch/SAELens/commit/c69fdef342e3be782a144857074eeb283f8373f0))

### Fix

* fix: load dictionary_learning AutoEncoderTopK SAEs that save a threshold (#749) ([`896ffb4`](https://github.com/decoderesearch/SAELens/commit/896ffb42fa55d01af738a86c9225aa53b7943962))

### Test

* test: speed up slow tests (#748) ([`729393f`](https://github.com/decoderesearch/SAELens/commit/729393f56511d1291558520e737fb637fd036dde))

## v6.51.7 (2026-10-01)

### Ci

* ci: switch from Poetry to uv and speed up CI (#746) ([`af8fbed`](https://github.com/decoderesearch/SAELens/commit/af8fbed0c3663d6f57a3ff36b7a7301da912f0a6))

### Fix

* fix: load dictionary_learning JumpReluAutoEncoder SAEs in dictionary_learning_1 converter (#747) ([`2607aa0`](https://github.com/decoderesearch/SAELens/commit/2607aa027da834e9df9c4d614d1d80ab732b9902))

## v6.51.6 (2026-10-01)

### Fix

* fix: restore coefficient scheduler value when loading trainer state (#745) ([`51aafc7`](https://github.com/decoderesearch/SAELens/commit/51aafc7851ff2a4c5408b3c24123e296cf3b7c83))

## v6.51.5 (2026-10-01)

### Fix

* fix: keep checkpoint_path=None so checkpoint saving can be disabled (#743) ([`0df2c95`](https://github.com/decoderesearch/SAELens/commit/0df2c95ad1e034ee328957f2ade6434b8f782f5c))

## v6.51.4 (2026-10-01)

### Fix

* fix: promote low-precision explained variance arithmetic in training logs (#744) ([`821498c`](https://github.com/decoderesearch/SAELens/commit/821498cda0706a063c140aa50f7cb9f843afef9a))

* fix: promote low-precision explained variance arithmetic (#742) ([`5ee19f8`](https://github.com/decoderesearch/SAELens/commit/5ee19f80c5d016c1a5bc71c31d5c1cf172c800b4))

## v6.51.3 (2026-09-25)

### Fix

* fix: fix attn only hooked sae transformer (#741) ([`1de2390`](https://github.com/decoderesearch/SAELens/commit/1de2390cafcb2061532047b96810bb8044181121))

## v6.51.2 (2026-09-24)

### Fix

* fix: pin transformer-lens to &lt;4.0.0

transformer-lens 4.0 introduces breaking changes that are incompatible
with SAELens.

Co-Authored-By: Claude Fable 5.1 &lt;noreply@anthropic.com&gt; ([`3d35942`](https://github.com/decoderesearch/SAELens/commit/3d35942e9009b2cfcd2caa7d111070f31b0679b5))

## v6.51.1 (2026-09-18)

### Fix

* fix: Validate positive Matryoshka widths (#734) ([`8b4af5a`](https://github.com/decoderesearch/SAELens/commit/8b4af5a08f87ddf34c09eb36455aa1718d62e8bc))

## v6.51.0 (2026-09-11)

### Feature

* feat: add quadratic sparcity loss from GemmaScope 2 for JumpReluSAE (#732) ([`49261ae`](https://github.com/decoderesearch/SAELens/commit/49261ae63245858452dc9bb6c982b6ed83556cfa))

### Fix

* fix: load trainer state onto the configured device (#731)

* fix: load trainer state onto the configured device

* test: build the checkpointing helper&#39;s SAE as StandardTrainingSAE ([`2f4ff8c`](https://github.com/decoderesearch/SAELens/commit/2f4ff8c803e535ed011969b4a449535992a32e04))

## v6.50.1 (2026-09-11)

### Fix

* fix: preserve sequence starts at batch boundaries (#733)

* fix: preserve sequence starts at batch boundaries

* fix: track pending sequence starts without tensor reads

* test: cover separator-at-batch-boundary and empty sequence with context_size=1

Co-Authored-By: Claude Fable 5.1 &lt;noreply@anthropic.com&gt;
Claude-Session: https://claude.ai/code/session_01PsKcgMM4SeKZdZ17FkL1da

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt;
Co-authored-by: Claude Fable 5.1 &lt;noreply@anthropic.com&gt; ([`964025a`](https://github.com/decoderesearch/SAELens/commit/964025a2bc492af955327eacc9eaa41d9642afdc))

## v6.50.0 (2026-08-30)

### Feature

* feat: add jumprelu_ste_to_input, and keep the JumpReLU threshold in float32 (#728) ([`c6e1788`](https://github.com/decoderesearch/SAELens/commit/c6e17882f00cc66ca10375c1efdd44d230db3b74))

## v6.49.2 (2026-08-30)

### Fix

* fix: treat a BOS token id of 0 as set when concatenation is disabled (#724) ([`48c0ea9`](https://github.com/decoderesearch/SAELens/commit/48c0ea92aac5b3684d2c4cafd8b8dc3c19c9349a))

* fix: skip transcoder parameter dtype (#725) ([`78f3db8`](https://github.com/decoderesearch/SAELens/commit/78f3db823428bc84e44ac41cada6777f44057436))

* fix: validate Matryoshka level widths (#727) ([`a172b30`](https://github.com/decoderesearch/SAELens/commit/a172b305d539ae49c9c4155ca63d7347a3ebc353))

* fix: fix checkpoint id generation for wandb (#726) ([`a80363d`](https://github.com/decoderesearch/SAELens/commit/a80363d96b53078e662dca373829c61422fff9a0))

## v6.49.1 (2026-08-10)

### Documentation

* docs: updating recommendation on bf16 weights, they seem to be fine ([`f87c5ca`](https://github.com/decoderesearch/SAELens/commit/f87c5caaaf78ddc570bde1ca2c512d368047458e))

### Fix

* fix: remove the unused GradScaler from SAETrainer (#723)

GradScaler exists to stop fp16 gradients underflowing: fp16&#39;s smallest normal
is 6.10e-05, so loss scaling is needed to keep small gradients representable.
SAELens never autocasts to fp16 — all three autocast sites use bfloat16, whose
exponent range is identical to fp32 (min normal 1.18e-38). Nothing underflows,
so the scaler has never had anything to do.

It was not merely inert. It added a scale, an unscale and an inf/nan check to
every training step, it could silently skip optimizer steps when its inf check
tripped, and with autocast=True on an SAE holding bfloat16 parameters it raised
NotImplementedError from _amp_foreach_non_finite_check_and_unscale_cuda, making
that configuration untrainable on GPU.

Also adds the first test covering trainer-level autocast, which had none — only
autocast_lm was tested, which is why this went unnoticed.

Co-authored-by: Claude Opus 5 (1M context) &lt;noreply@anthropic.com&gt; ([`8d09350`](https://github.com/decoderesearch/SAELens/commit/8d0935024f17b686b25531b86b4fe6fd3d5fbb88))

## v6.49.0 (2026-08-09)

### Feature

* feat: Gemma-scope-2 Neuronpedia aliases, in-place decoder-norm fold, and an activations-store device seam (#721)

* Add gemma-scope-2 1b-it transcoder Neuronpedia aliases and source-set metadata

Registers the gemma-3-1b-it gemma-scope-2 transcoder releases (16k and
262k widths, incl. the transcoder_all layout) with Neuronpedia source-set
ids/aliases so SAEDashboard/Neuronpedia tooling can resolve them by
release + source set.

* Make fold_W_dec_norm fold in place to preserve parameter storage

fold_and_get_W_dec_norm now uses in-place div_/mul_ on the existing
parameter tensors instead of rebinding .data, so external references to
parameter storage (e.g. device-transfer seams and dashboard runners that
hold views) stay valid after folding. Numerics are unchanged.

* Add an activations-store device-transfer override and token device seam

Allows overriding the device activations are staged to independently of
the model device (dashboard generation keeps tokens/acts on the model
device or a configured staging device), preserving the token device seam
across store refills.

* Remove stray empty root __init__.py (breaks pytest 8.x conftest resolution)

An empty __init__.py at the repository root (accidentally added in the 2024
Mamba-support commit) makes pytest&#39;s prepend-import basedir walk continue
past the repo root, so tests/conftest.py imports as part of a bogus parent
package and `from tests.helpers import ...` fails with ModuleNotFoundError
under current pytest resolution (8.4.x). Nothing imports a top-level package
at the repo root; removing the file restores collection (1631 tests).

* Complete the gemma-scope-2 1b-it 262k Neuronpedia aliases

The 262k transcoder aliases covered layers {0, 1, 10-25} and omitted 2-9 -- the
set a lexicographic enumeration produces. The 16k transcoders were already fully
covered at 26/26, and the underlying SAE rows for the missing layers exist, so
the gap was an oversight rather than a statement about availability.

Both gemma-3-1b-it transcoder source sets are now 26/26.

* fix: restrict Neuronpedia aliases to sources that exist on neuronpedia.org

Reverts the pretrained_saes.yaml changes to a purely additive set of 44
verified aliases on gemma-scope-2-4b-it-transcoders-all:

- 16k (layers 0-4, 6, 7, 9, 10, 12) -&gt; layer_N_width_16k_l0_small_affine
- 262k (layers 0-33) -&gt; layer_N_width_262k_l0_small_affine

Each alias was verified against the Neuronpedia page metadata
(saelensRelease, saelensSaeId, hfFolderId). The gemma-3-1b-it transcoder
sources and the remaining gemma-3-4b-it 16k layers do not exist on
neuronpedia.org, so those aliases are dropped. Also restores the 10
&#34;- id:&#34; lines this branch removed from the 1b-pt and 12b-pt transcoder
releases, which silently corrupted neighboring entries via duplicate
YAML keys. ([`3495640`](https://github.com/decoderesearch/SAELens/commit/34956404b23ace2db1b801f4a185fab5de3643bc))

## v6.48.0 (2026-08-09)

### Feature

* feat: parameterize JumpReLU threshold directly instead of log_threshold (#718) ([`c05f339`](https://github.com/decoderesearch/SAELens/commit/c05f339a41a93ea89368b10dd77898fe7575c4c8))

## v6.47.1 (2026-08-05)

### Fix

* fix: run LLM autocast and the activation buffer on the model&#39;s device (#722) ([`928d44f`](https://github.com/decoderesearch/SAELens/commit/928d44fb5f2b39a5f808b1729c56648d5ce2c38d))

## v6.47.0 (2026-07-28)

### Feature

* feat: record final l0 and num dead features in SAE metadata (#717) ([`073bf9e`](https://github.com/decoderesearch/SAELens/commit/073bf9ec835f2c24af9c0ead40237486fc167150))

## v6.46.1 (2026-07-20)

### Fix

* fix: initialize resumed training progress bar at restored progress (#682)

* fix: propagate resume_from_checkpoint constructor arg and fix resumed progress bar

The LanguageModelSAETrainingRunner constructor accepted a
resume_from_checkpoint argument but never assigned it onto the config, so
run() always saw cfg.resume_from_checkpoint=None and silently trained from
scratch when the kwarg was used.

Also initialize the training progress bar at the restored n_training_samples
so a resumed run reflects actual progress instead of appearing to start over.

The existing test only asserted n_training_samples &gt;= total, which passes
whether or not resume happens. Rewrite it to resume with the total set to the
checkpoint&#39;s progress so a correct resume runs zero further steps, then assert
the final weights exactly match the checkpoint.

Co-Authored-By: Claude Opus 4.8 (1M context) &lt;noreply@anthropic.com&gt;

* test: remove unused tmp_path param

Co-Authored-By: Claude Fable 5 &lt;noreply@anthropic.com&gt;

---------

Co-authored-by: Claude Opus 4.8 (1M context) &lt;noreply@anthropic.com&gt; ([`4de7704`](https://github.com/decoderesearch/SAELens/commit/4de770410acb4cfbad592e6675e621a7c8281ddd))

* fix: don&#39;t load the dataset when reading cached activations (#716) ([`f34ac82`](https://github.com/decoderesearch/SAELens/commit/f34ac8272aad82cf32e1e7cb206954abfa082452))

## v6.46.0 (2026-07-13)

### Chore

* chore: fix HookedRootModule type imports (#715) ([`9e08bfb`](https://github.com/decoderesearch/SAELens/commit/9e08bfb3e51332d65ea014b0205f744e5061ca2a))

* chore: deploy_docs failures from HF rate limiting and lost cache progress (#713) ([`11b7eed`](https://github.com/decoderesearch/SAELens/commit/11b7eedef2c695d00f05ba59e36a284922a88823))

### Feature

* feat: preserve training architecture in SAE metadata (#714) ([`c12dacb`](https://github.com/decoderesearch/SAELens/commit/c12dacb0ae2e2d477653e9e0475a4c08e4aeba3b))

## v6.45.3 (2026-07-04)

### Fix

* fix: Add missing calls to reshape_fn_out() in TemporalSAE (#695) ([`095d280`](https://github.com/decoderesearch/SAELens/commit/095d280dc0b98c1277a4387867f3c6ac6e970ab3))

## v6.45.2 (2026-07-04)

### Fix

* fix: mse eval metric scaled inversely with eval batch token count (#711) ([`09ec191`](https://github.com/decoderesearch/SAELens/commit/09ec191058fe0f7c5f6850372a7f79e002dbeae3))

* fix: remove ignored resume_from_checkpoint param from LLM runner (#712) ([`2c54b63`](https://github.com/decoderesearch/SAELens/commit/2c54b63b209a9b8119ece54d673e98e9095308ea))

## v6.45.1 (2026-07-03)

### Fix

* fix: bug in explained_variance computing variance relative to zero instead of mean (#665) ([`4d7f530`](https://github.com/decoderesearch/SAELens/commit/4d7f530d88e7fa7413d04daf7c7270f39c07d11b))

## v6.45.0 (2026-07-03)

### Chore

* chore: Document fine tuning existing SAEs (#709) ([`d29fd78`](https://github.com/decoderesearch/SAELens/commit/d29fd78fe08c9a2ab406202f840e1345a3c16298))

* chore: Add pytest-profiling dependency, required by some tests (#687)

Required for pytest --profile-svg to work, as instructed for example in benchmark/test_cache_activations_runner.py

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`ccdfbe5`](https://github.com/decoderesearch/SAELens/commit/ccdfbe5dda0ad455e5b4620ffededa2769190113))

* chore: DRY fold decoder norms logic (#705) ([`40e5857`](https://github.com/decoderesearch/SAELens/commit/40e5857bfc650f6a1bf8e2a72fa8cfc7a5efa984))

### Feature

* feat: add exclude_special_tokens to HookedSAETransformer (#708) ([`0e64dee`](https://github.com/decoderesearch/SAELens/commit/0e64dee5fc8ea261060ece13d2aa0596c725d7c2))

## v6.44.4 (2026-06-22)

### Fix

* fix: TemporalSAE don&#39;t apply decoding bias if weights are tied and bias wasn&#39;t applied at encoding (#703) ([`0e3ca58`](https://github.com/decoderesearch/SAELens/commit/0e3ca58bdf28587a8614d658ede7ef5778f8a7b6))

### Test

* test: Verify TemporalSAE applies b_dec only when untied or applied at input

PR #703 fixed TemporalSAE to fold b_dec back in at decode/forward only when
the weights are untied or apply_b_dec_to_input is set. The existing tests
only assert output shapes and run with b_dec zero-initialized, so they pass
regardless of whether b_dec is applied. Add tests that set b_dec to a nonzero
value and assert it is applied exactly in those cases, covering both decode()
and forward().

Co-Authored-By: Claude Opus 4.8 (1M context) &lt;noreply@anthropic.com&gt; ([`398815f`](https://github.com/decoderesearch/SAELens/commit/398815fda145d7920ad956e49b5ff3ddea9b05c3))

## v6.44.3 (2026-06-16)

### Chore

* chore: Relax tolerance in Qwen Scope loader test to fix flaky CI (#706) ([`10c26c8`](https://github.com/decoderesearch/SAELens/commit/10c26c8d14ed12cb5b7f76f41244a81879f7df92))

* chore: Add pytest-randomly to enable reproducing CI test failures (#690)

Also shuffles tests order, so might uncover hidden dependencies between tests ([`ab964a9`](https://github.com/decoderesearch/SAELens/commit/ab964a9343d296e49ba23d2773495f69a2c85844))

* chore: SAE overrides tidy (#694)

* chore: Consistent override decorators in SAE and SAE config classes

* chore: overwrite-&gt;override in docstrings ([`165b95c`](https://github.com/decoderesearch/SAELens/commit/165b95c58b795b8709582f01fa52e9e15bac24da))

* chore: Update Custom SAEs guide following recent changes (#701) ([`0485aef`](https://github.com/decoderesearch/SAELens/commit/0485aef2c258f13ff845085f7bcd1bd3b8d62339))

* chore: Fix copy-pasted &#34;transformer_lens&#34; in bug template (#683) ([`ef7fcac`](https://github.com/decoderesearch/SAELens/commit/ef7fcacfa210dc53834d57cb2a62b9267962d28d))

* chore: SAE comments tidy (#693)

* chore: More precise comment wording, initialize_weights isn&#39;t abstract

Similar to wording in JumpReLUSAE

* chore: Fix base SAE class name in comments ([`5fa595d`](https://github.com/decoderesearch/SAELens/commit/5fa595d512ad76b2ea31df9cc018b93468d12702))

* chore: Remove misplaced comment (#696)

Could alterntively be moved up, but seems redundant ([`95e4c68`](https://github.com/decoderesearch/SAELens/commit/95e4c680964332cdb2f23d97608aa20f093c644a))

* chore: Comments tidy (#686)

* tidy: Non-DRY comment was out of sync, didn&#39;t cover layer_norm case

* doc: Mention year in references to Anthropic updates ([`ce29888`](https://github.com/decoderesearch/SAELens/commit/ce29888a9f250b53892c5b038ba77d8e0dbfdc21))

* chore: Fix outdated path in comment (#689) ([`6d0955f`](https://github.com/decoderesearch/SAELens/commit/6d0955fe3bf437f30974ef0794b945b2f157958b))

### Documentation

* docs: Fix docstrings/comment in TemporalSAE (#702) ([`b100d70`](https://github.com/decoderesearch/SAELens/commit/b100d70230e7a3af26088f02809cfcb5bda1c9e5))

* docs: update slack link ([`d0e63fc`](https://github.com/decoderesearch/SAELens/commit/d0e63fc3851ecda7e3b2d914bf9472e417e0b197))

### Fix

* fix: layer_norm cleanup similar to the one for constant_norm_rescale (#698) ([`e712428`](https://github.com/decoderesearch/SAELens/commit/e712428db203fdc03b2c827bf7d31f7c3ec1472d))

* fix: training CLI fixes (#700)

* refactor: Reuse SAE_TRAINING_CLASS_REGISTRY.keys() to DRY

* test: Failing test reveals the hard-coded --architecture choices in the training CLI is out-of-date

* fix: CLI allows all registered training architectures, no longer hard-coded

* test: Ensure expected architecture in config parsed from CLI args

* doc: Fix outdated doc references to old CLI name

* chore: Update simple-parsing

* fix: Help strings were wrong for many arguments in training CLI. Fixes #699

* chore: Amend training configs docstrings, adds missing help for more training CLI arguments

* chore: DRY, remove default values specified in docstrings

Less noise in CLI args description
Defaults already show CLI args description, in mkdocs, and in help() signatures

* chore: Add missing parameter to docstring, also shows in training CLI help

* test: Add failing test for --architecture showing in training CLI help

* fix: --architecture/sae training CLI argument now shows in help

Besides fixing the issue, the code is simplified using simple-parsing&#39;s subgroups feature ([`e54c32a`](https://github.com/decoderesearch/SAELens/commit/e54c32a650602a22693f81f530539cc35e7048eb))

### Unknown

* Add missing hooks (#704) ([`a2eb4b2`](https://github.com/decoderesearch/SAELens/commit/a2eb4b21eb2bf64fece3451051daa6ec3d00be1c))

## v6.44.2 (2026-05-27)

### Fix

* fix: extract_layer_from_tlens_hook_name handles trailing-int hook names (#680)

The regex required a trailing `.` after the layer index, so HF-style
named-module paths like `model.language_model.layers.30` (where the
index is the final segment) returned None. That silently disabled
`stop_at_layer` early-exit in ActivationsStore for HF models, running
every layer after the hook layer and wasting both FLOPs and KV-cache
memory.

Loosen the regex to also match `.&lt;int&gt;` at end of string. ([`703c021`](https://github.com/decoderesearch/SAELens/commit/703c0212cea952bf16f92ea3979b3706965f15eb))

## v6.44.1 (2026-05-27)

### Fix

* fix: propagate compile, compile run_with_cache, prune HookedProxyLM hooks (#679)

Fix a bug where compile_llm was a no-op, and improving compilation performance when using AutoModelForCausalLM ([`5d32ea5`](https://github.com/decoderesearch/SAELens/commit/5d32ea59ac799ec14ad6ead5c4655ab48c8d4f96))

## v6.44.0 (2026-05-20)

### Feature

* feat: add MultiSAETrainingRunner for parallel SAE training (#678)

* feat: add MultiSAETrainingRunner for parallel SAE training

Train multiple SAEs from a single LLM forward pass, reusing the existing
single-SAE training stack. MultiSAETrainer holds a dict of SAETrainer
instances and routes per-SAE activations from a shared multi-hook
ActivationsStore. The new ActivationsStore.from_config_multi_hook factory
captures activations at multiple hooks in one run_with_cache and pipes them
through the unmodified mixing_buffer via a concat-along-feature wrapper that
guarantees a shared shuffle permutation across hooks. Bit-exact equivalence
tests pin the multi path against running N independent SAETrainers/stores.

Co-Authored-By: Claude Opus 4.7 (1M context) &lt;noreply@anthropic.com&gt;

* fix: annotate headers dict for requests 2.34+ stricter typing

requests 2.34 ships bundled type stubs typing the headers kwarg as
MutableMapping[str, str | bytes] (invariant in the value type), so the
inferred dict[str, str] from {**hf_headers, &#34;Range&#34;: &#34;...&#34;} is no longer
assignable. Annotating the local variable as dict[str, str | bytes]
matches the new constraint without changing runtime behaviour.

Co-Authored-By: Claude Opus 4.7 (1M context) &lt;noreply@anthropic.com&gt;

* refactor: address automated code review feedback

- Move `from dataclasses import asdict` to module top (CLAUDE.md).
- Replace `assert llm_device is not None` with an explicit RuntimeError
  so the invariant holds under `python -O`.
- Pass `device=layerwise.device` to `torch.zeros` in
  `get_multi_hook_activations` to avoid a silent CPU allocation when
  the model is on a non-CPU device.
- Drop the view/reshape try/except in the multi-hook path; just
  `reshape`. `view` failing on non-contiguous tensors is expected and
  shouldn&#39;t be logged as ERROR.
- Wrap the eval block in `_run_and_log_evals` in try/finally so SAEs
  return to `train()` mode even if the evaluator raises.
- Rename `SAETrainer._build_train_step_log_dict` to
  `build_train_step_log_dict` (public) — removes the private-attribute
  access from `MultiSAETrainer`.
- Pop internal `_hook_*_per_sae` fields in
  `MultiSAETrainingRunnerConfig.to_dict` so saved configs don&#39;t expose
  redundant computed state.
- Remove unused `verbose` config field.
- Use `dict.fromkeys` for hook-name deduplication in
  `ActivationsStore.from_config_multi_hook` to match the runner.
- Call `random_params` in the test `_make_sae` helper and drop the
  manual weight-offset hack in the same-hook independence test.
- Build a fresh `ActivationsStore` for the post-training reconstruction
  check instead of poking the private `_dataloader` attribute.
- Drop &#34;see plan: out-of-scope&#34; phrase from the module docstring.

Co-Authored-By: Claude Opus 4.7 (1M context) &lt;noreply@anthropic.com&gt;

* feat: save sparsity.safetensors in multi-SAE final outputs

The multi-SAE runner&#39;s final output dirs were missing the per-SAE
sparsity.safetensors file that the single-SAE runner writes. The
`_maybe_get_log_feature_sparsity` stub always returned None on the
premise that the trainer ref was gone after fit() — but the trainer
is still in scope in run(). Pass it into `_save_final_outputs` and
pull each per-SAE trainer&#39;s `log_feature_sparsity` directly.

Co-Authored-By: Claude Opus 4.7 (1M context) &lt;noreply@anthropic.com&gt;

* refactor: address multi-SAE PR review feedback

- get_multi_hook_activations: derive autocast device_type from the
  model&#39;s input device instead of hardcoding &#34;cuda&#34; (would raise on
  CPU/MPS when autocast_lm=True).
- MultiSAETrainingRunnerConfig.to_dict: exclude internal fields via a
  name set rather than post-hoc pops, so a future field rename fails
  loudly instead of silently leaking private keys.
- PerSAEEvaluator: type the data-provider argument as
  Iterator[torch.Tensor] instead of Any.
- Drop the dead callable/non-tensor branch in the multi-SAE pbar loss
  formatting — TrainStepOutput.loss is always a Tensor.
- Note the per-hook memory cost of n_batches_for_norm_estimate.

Co-Authored-By: Claude Opus 4.7 (1M context) &lt;noreply@anthropic.com&gt;

* test: expand coverage for multi-SAE training paths

Codecov flagged large untested regions. Adds tests exercising the
previously-uncovered wandb logging, evaluation, and resume paths:

- Runner integration test with mocked wandb covering per-SAE metric
  aggregation, the built-in + user evaluator, sparsity-reset logging,
  prefetching, and special-token exclusion.
- Real resume-from-checkpoint test (the old one only checked that
  checkpoints were written, never the resume path).
- override_saes mismatch, interrupt-checkpoint, and per-SAE
  hook_head_indices dict validation tests.
- MultiSAETrainer load_checkpoint missing-subdir error and pbar refresh.
- Single-SAE SAETrainer wandb fit test covering _log_train_step,
  _run_and_log_evals, and the sparsity-window reset path.

Coverage: multi_sae_training_runner 79-&gt;95%, multi_sae_trainer
74-&gt;100%, sae_trainer 89-&gt;97%.

Co-Authored-By: Claude Opus 4.7 (1M context) &lt;noreply@anthropic.com&gt;

* refactor: address multi-SAE PR review feedback

- Share InterruptedException/interrupt_callback in sae_lens/training/_interruption
- Construct SAEs directly from configs instead of from_dict round-trip
- Replace hasattr duck-typing with isinstance(PrefetchingIterator) for paused()
- Drop the None sentinel on _hook_head_indices; always a dict
- Remove unnecessary torch.zeros allocation in get_multi_hook_activations
- Move _FakeWandbArtifact / captured_wandb_logs fixture to tests/conftest.py
- Strip docstrings from test functions per CLAUDE.md

Co-Authored-By: Claude Opus 4.7 (1M context) &lt;noreply@anthropic.com&gt;

* refactor: address second-round multi-SAE PR feedback

- Hoist get_special_token_ids import out of _resolve_exclude_special_tokens
- Use uuid.uuid4() instead of wandb.util.generate_id() for checkpoint dirs so
  multi-SAE no longer pulls in wandb just to make a path unique
- Drop redundant asdict(self.logger) in to_dict (asdict recurses)
- Replace unreachable runtime guard on cfg.llm_device with an assert
- Add @torch.no_grad() to _estimate_scaling_factors for consistency with
  get_multi_hook_activations
- Type tmp_path as Path (not Any) in multi-SAE trainer tests

Co-Authored-By: Claude Opus 4.7 (1M context) &lt;noreply@anthropic.com&gt;

---------

Co-authored-by: Claude Opus 4.7 (1M context) &lt;noreply@anthropic.com&gt; ([`0c7395d`](https://github.com/decoderesearch/SAELens/commit/0c7395df3814b8fffcb955695a633ed9aab3bdbb))

## v6.43.0 (2026-05-01)

### Feature

* feat: add Qwen Scope TopK SAEs (#677) ([`8e8fc2c`](https://github.com/decoderesearch/SAELens/commit/8e8fc2ce002086645aebc420e530d077396a114f))

## v6.42.0 (2026-04-28)

### Feature

* feat: prefetch LLM activation batches in a background thread (#674) ([`a89ca50`](https://github.com/decoderesearch/SAELens/commit/a89ca5001e8ec5e72a3bd2be7fad4b7b85effbd9))

## v6.41.2 (2026-04-27)

### Fix

* fix: more cross-device tensor bugs in evals (#676) ([`9311085`](https://github.com/decoderesearch/SAELens/commit/93110856b0c0bd6a6dcb0a2d45a01cba5a2272ca))

## v6.41.1 (2026-04-27)

### Fix

* fix: move eval mask onto sae.device for cross-device runs (#675) ([`28738cf`](https://github.com/decoderesearch/SAELens/commit/28738cf85feb01ad58f37445294cefe6e5bb323d))

## v6.41.0 (2026-04-27)

### Feature

* feat: support sharded HF models via device_map (#673) ([`546e03b`](https://github.com/decoderesearch/SAELens/commit/546e03b6173f6951473b48e4b8c12aab238d2f28))

## v6.40.0 (2026-04-27)

### Documentation

* docs: improving SynthSAEBench docs and tutorials (#671)

* improving SyntSAEBench docs and tutorials

* adding matryoshka and matching pursuit SAEs to the synthetic notebook

* fixes from CR

* more doc updates

* fixing reference

* fixing bias param in docs

* more fixes from CR

* fixing typo

* more fixes from Claude

* fixing another typo ([`269a356`](https://github.com/decoderesearch/SAELens/commit/269a356d759265752046303603d0532045628a45))

### Feature

* feat: support placing the SAE and LLM on different devices (#672)

* feat: support placing the SAE and LLM on different devices

Adds an `llm_device` config field so the LLM can be placed on a different
device from the SAE during training. `device` now refers to the SAE&#39;s
device (and is the default for everything else); `llm_device` defaults to
`device` so single-GPU setups are unchanged.

`act_store_device` now defaults to `None` and resolves to the SAE device,
which has more memory headroom in the multi-GPU case where the LLM is
already filling its GPU. The legacy &#34;with_model&#34; string is still accepted
and resolves to `llm_device`.

Also fixes a latent bug where autocast/GradScaler were passed a fully
qualified device string (e.g. &#34;cuda:1&#34;) instead of the device type (&#34;cuda&#34;).

Co-Authored-By: Claude Opus 4.7 (1M context) &lt;noreply@anthropic.com&gt;

* docs: address PR review — document llm_device, fix helpers TypedDict

- Add llm_device and update device/act_store_device entries in the
  LanguageModelSAERunnerConfig class docstring.
- Update LanguageModelSAERunnerConfigDict.act_store_device to
  str | None to match the field type.

Co-Authored-By: Claude Opus 4.7 (1M context) &lt;noreply@anthropic.com&gt;

* removing useless test

* fix: move token_ids to act_store device for filtering

When the LLM and SAE live on different devices, token_ids came off the
LLM (e.g. cuda:0) while exclude_special_tokens was constructed on the
activation-store device (e.g. cuda:1). torch.isin then errored on the
device mismatch. Move token_ids alongside the activations so filtering
runs on a single device.

Adds a CUDA-gated regression test that exercises the split-device path
through get_filtered_llm_batch.

Co-Authored-By: Claude Opus 4.7 (1M context) &lt;noreply@anthropic.com&gt;

* test: drop cuda-only test that never runs on CI

The added regression test for split-device token filtering was gated on
torch.cuda.is_available(), which means it would always be skipped on the
GPU-less CI runners.

Co-Authored-By: Claude Opus 4.7 (1M context) &lt;noreply@anthropic.com&gt;

---------

Co-authored-by: Claude Opus 4.7 (1M context) &lt;noreply@anthropic.com&gt; ([`275cee6`](https://github.com/decoderesearch/SAELens/commit/275cee6223bbd177654a6a43722ed2f38bc15fdc))

### Unknown

* Minor SynthSAEBench Notebook Typos (#670)

Corrected typos and grammatical errors in markdown cells. ([`d2ed4f0`](https://github.com/decoderesearch/SAELens/commit/d2ed4f01e3bc52ce5d50760d16cdbc40f42210f9))

* Update link for pre-trained SAEs in READMEs (#668)

Seems that the link currently leads to an image? Added correct link. ([`2e982e8`](https://github.com/decoderesearch/SAELens/commit/2e982e8eacae0ab5625583359baa617d12c4fcda))

* Update link to importable SAEs page (#669)

Similar fix to #668 . Sorry for making another issue, Github web interface doesn&#39;t let me combine them. ([`30170cd`](https://github.com/decoderesearch/SAELens/commit/30170cd34c3085b94e0fc44894bf27518cb0eaaf))

## v6.39.0 (2026-03-19)

### Chore

* chore: document how to customize feature geometry in synth SAE stuff (#664) ([`d9d1e28`](https://github.com/decoderesearch/SAELens/commit/d9d1e281486bc0c6e3d7b364525967a756b7686e))

### Feature

* feat: Add parameter to set number of batches used for norm estimation (#662) ([`b321814`](https://github.com/decoderesearch/SAELens/commit/b321814678c402d46ea059f671dab5f9b124372d))

## v6.38.0 (2026-03-14)

### Feature

* feat: support chat datasets and chat formatting (#658)

* feat: support chat datasets and chat formatting

* changes from CR

* changes from CR

* changes from CR

* changes from CR

* bust cache for build

* more CR fixes ([`32461c0`](https://github.com/decoderesearch/SAELens/commit/32461c0104cabcf487b626d41d3903398c583f7e))

## v6.37.7 (2026-03-13)

### Fix

* fix: SAETransformerBridge hook name resolution and hook_z compatibility enhancement (#657) ([`a82692e`](https://github.com/decoderesearch/SAELens/commit/a82692e65bfea1c6d602662f7c1aa55d04321114))

## v6.37.6 (2026-02-27)

### Fix

* fix: add gemma 3 12b entries for neuronpedia (#655)

* feat: add neuronpedia entries in pretrained_saes

* fix: add neuronpedia entries for 27b-it transcoders

* fix: add gemma 3 12b entries for neuronpedia ([`468b9cc`](https://github.com/decoderesearch/SAELens/commit/468b9cc89551d3677b5f1fc0ee52c06cf8cf36df))

## v6.37.5 (2026-02-27)

### Chore

* chore: adding more exploration to the synth-sae-bench notebook (#653) ([`97784ab`](https://github.com/decoderesearch/SAELens/commit/97784abf2235a3b1c8527d93a5db8bf4d99338df))

### Fix

* fix: update pretrained yaml to add neuronpedia entries for gemma-3-27b-it 262k transcoders (#654)

* fix: add neuronpedia entries for 27b-it transcoders ([`b185915`](https://github.com/decoderesearch/SAELens/commit/b18591515fc2efba54a6958e1ae8f6e110fc3994))

## v6.37.4 (2026-02-23)

### Performance

* perf: report metrics only when the metrics will be read (#652) ([`3f05736`](https://github.com/decoderesearch/SAELens/commit/3f0573694e9fbb8a0cb502f5a88456b511be95e2))

## v6.37.3 (2026-02-20)

### Fix

* fix: Handle HF ModelOutput logits in HookedProxyLM (#651) ([`110de31`](https://github.com/decoderesearch/SAELens/commit/110de3126c0e24e9e6459d5fb6a110024eb0875b))

## v6.37.2 (2026-02-19)

### Chore

* chore: fixing broken link in docs (#649) ([`bcb817e`](https://github.com/decoderesearch/SAELens/commit/bcb817e4ec57875df57e68bc8a6f36485799d0c3))

* chore: updating docs for synthsaebench (#646)

* updating docs for synthsaebench

* Update docs/synthsaebench.md

Co-authored-by: Copilot &lt;175728472+Copilot@users.noreply.github.com&gt;

* Update docs/synthetic_data.md

Co-authored-by: Copilot &lt;175728472+Copilot@users.noreply.github.com&gt;

* Update docs/synthetic_data.md

Co-authored-by: Copilot &lt;175728472+Copilot@users.noreply.github.com&gt;

* changes from CR

* adding synth sae bench tutorial notebook

* updating tutorial notebook

* changes from CR

* changes from CR

* adding link to paper

* changes from CR

---------

Co-authored-by: Copilot &lt;175728472+Copilot@users.noreply.github.com&gt; ([`d44e201`](https://github.com/decoderesearch/SAELens/commit/d44e201241a85b7263341c39fe013229804b2426))

### Fix

* fix: relax transformers dep to allow v5 (#650) ([`610d6e5`](https://github.com/decoderesearch/SAELens/commit/610d6e5c01686abdfc41e432728c4bf36c9409c1))

## v6.37.1 (2026-02-14)

### Fix

* fix: fold scaling factor when loading Llama Scope SAEs (#645) ([`696d08b`](https://github.com/decoderesearch/SAELens/commit/696d08bde53b4e15f0c2c7913c5cf299a4a94d4b))

## v6.37.0 (2026-02-13)

### Feature

* feat: Matryoshka auxiliary loss (#643)

* adding matryoshka topk aux loss

* adding tests

* changes from CR

* don&#39;t add b_dec during mat topk recons

* fixing rescaling issues

* changes from CR

* removing unused method ([`f5c5110`](https://github.com/decoderesearch/SAELens/commit/f5c511067beef6537d4afde50e0cd8796fb33e32))

## v6.36.2 (2026-02-11)

### Fix

* fix: do not add b_dec into topk aux loss (#644)

* fix: do not add b_dec into aux loss

* changes from CR ([`6ec9736`](https://github.com/decoderesearch/SAELens/commit/6ec9736c0e360db7f420a67d77cbf76cb3470f36))

## v6.36.1 (2026-02-09)

### Fix

* fix: reset random state after synthetic model init (#642) ([`cbf423c`](https://github.com/decoderesearch/SAELens/commit/cbf423ce4f36d8f80aa7fbdd8229449bb27fb365))

## v6.36.0 (2026-02-07)

### Chore

* chore: update tests for `transformers` v5.0.0 compatibility (#639)

* pre transformers v5 upgrade minor test fix

* Add support for transformers v5.0.0

- Add hf_to_tokens() test helper and update tests in test_activations_store.py to use HookedTransformer.to_tokens() for v4/v5 BOS compatibility
- Fix pyright/type issue by annotating tokenizer.special_tokens_map.values() in util.py and corresponding comparison test file
- update pyproject.toml to use transformers v5.0.0 and upstream transformer_lens branch that supports it (will be replaced with the appropriate released transformer-lens version when available)

* fix for huggingface_hub&gt;=1.0 API change with RepositoryNotFoundError

* apply some review suggestions, fix annotation typo, adjust temporary pyproject.toml changes

* explicitly comment out standard transformer-lens and transformer deps to avoid temporary conflicts until upstream PR is merged

* prepare pyproject.toml to use v4 transformers again now that we have vetted v5 in CI ([`dae4706`](https://github.com/decoderesearch/SAELens/commit/dae4706c7719c915a047ad1b2110c35aec4758ae))

* chore: Add save_inference_move to doc (#625) ([`3f90c7b`](https://github.com/decoderesearch/SAELens/commit/3f90c7b6d7eeed81db4e3444a4ea0f0c677e1650))

### Feature

* feat: add option to scale child magnitudes based on parent magnitudes (#641) ([`78b92fc`](https://github.com/decoderesearch/SAELens/commit/78b92fc03d9866b4c9acceb9674d29cd277a3cd2))

## v6.35.0 (2026-02-04)

### Feature

* feat: training and evaluating SAEs on large-scale synthetic models (#638) ([`961cdb1`](https://github.com/decoderesearch/SAELens/commit/961cdb1e3ecafd36170d8e3022878268445c41b3))

## v6.34.2 (2026-02-02)

### Fix

* fix: properly handle hook_sae_error and hook_sae_output in SAE wrapper (#637)

The _SAEWrapper now correctly handles the error term computation and
hook calls:

- Creates new HookPoints for hook_sae_error and hook_sae_output instead
  of copying from the SAE, since the wrapper controls these hooks
- Computes error term from clean reconstruction (without hook
  interventions) so that feature ablations have their intended effect
- Calls hook_sae_error and hook_sae_output at the appropriate times

Also fixes SAETransformerBridge to register wrapper&#39;s internal hooks
in _hook_registry so they appear in cache and can be targeted by
fwd_hooks.

Adds tests verifying error term is unchanged when latents are ablated. ([`1d35eca`](https://github.com/decoderesearch/SAELens/commit/1d35eca8f2b87a75c0c51e1ad50d99ac5bfffcbb))

## v6.34.1 (2026-02-02)

### Fix

* fix: avoid deprecation warnings in normal usage of HookedSAETransformer (#636) ([`bfad65e`](https://github.com/decoderesearch/SAELens/commit/bfad65ea4d1391ef333e3215db00109179388ddb))

## v6.34.0 (2026-02-01)

### Feature

* feat: support Transcoders in HookedSAETransformer (#635)

Properly handle transcoders in HookedSAETransformer and SAETransformerBridge ([`1fa3245`](https://github.com/decoderesearch/SAELens/commit/1fa3245aafdcdef4de1d437ad723f403950c127d))

## v6.33.0 (2026-02-01)

### Chore

* chore: cleaning up types and adding tests (#633) ([`ad9869e`](https://github.com/decoderesearch/SAELens/commit/ad9869e17ddd3bd831fc9482d5f5dbb5c9252212))

### Feature

* feat: adding stats for correlation/superposition for synth data (#634) ([`927144a`](https://github.com/decoderesearch/SAELens/commit/927144aedc8ba1298511361786653155a36a7ba6))

## v6.32.1 (2026-01-31)

### Fix

* fix: do not apply hook_z reshaping to gemma scope 2 (#632) ([`1dc44a9`](https://github.com/decoderesearch/SAELens/commit/1dc44a9a43572f20b7275319c86c88f4649083fd))

## v6.32.0 (2026-01-30)

### Feature

* feat: SAETransformerBridge (#631) ([`878653e`](https://github.com/decoderesearch/SAELens/commit/878653e72730523ff719cc8d4734baf168ea30c6))

## v6.31.0 (2026-01-29)

### Feature

* feat: Add log_weights_to_wandb option to logging config (#629) ([`25caed5`](https://github.com/decoderesearch/SAELens/commit/25caed582d5e40aa27c2fae722373dabe18eae45))

## v6.30.2 (2026-01-26)

### Chore

* chore: Use correct reference link in temporal_sae.py (#626) ([`1d6f6f0`](https://github.com/decoderesearch/SAELens/commit/1d6f6f098833400287ca99d228dc799f0cc65a9d))

### Fix

* fix: raise error when context_size &gt; training_tokens (#627)

Fixes #581 ([`64ab87b`](https://github.com/decoderesearch/SAELens/commit/64ab87bed0b1c14a90d779f114d88937c7f2f3d4))

* fix: add leave=False to nested tqdm progress bars for Jupyter (#628)

Fixes #495

Nested progress bars without leave=False cause newlines on every
update in Jupyter notebooks. This adds the parameter to progress
bars that run inside other loops:
- activation_scaler.py: norm estimation during training
- evals.py: reconstruction and sparsity batches during eval ([`da5420e`](https://github.com/decoderesearch/SAELens/commit/da5420e970103eb4752dad1a0b99c3becfa6245f))

## v6.30.1 (2026-01-20)

### Fix

* fix: correct TLens hook names for gemma scope 2 and fix non-affine transcoders (#624) ([`a70ad12`](https://github.com/decoderesearch/SAELens/commit/a70ad1292c4f8f67931771f952868771a00718b5))

## v6.30.0 (2026-01-13)

### Feature

* feat: add neuronpedia entries in pretrained_saes (#623) ([`dc059ae`](https://github.com/decoderesearch/SAELens/commit/dc059ae49acc0f59894c7a4adc06687f97b99d3e))

## v6.29.1 (2026-01-12)

### Performance

* perf: allow using sparse tensors and autocasting for synthetic data (#622) ([`bd7d1e5`](https://github.com/decoderesearch/SAELens/commit/bd7d1e57ce5496fd364ac4deac8befcfe1d92e3b))

## v6.29.0 (2026-01-11)

### Feature

* feat: scalable low-rank correlation matrices for synthetic data SAEs (#621)

* allow low rank correlation matrices for sampling

* vectorizing generate_random_correlation_matrix

* adding helper for generating low rank correlation matrices

* changes from CR

* more CR changes

* fixing tensor shapes in docs ([`92f0ef7`](https://github.com/decoderesearch/SAELens/commit/92f0ef7137679c277023a5f2bf3904781ffedd70))

## v6.28.2 (2026-01-10)

### Chore

* chore: show-hf-hook-in-docs (#619) ([`1f6c480`](https://github.com/decoderesearch/SAELens/commit/1f6c480d775530076f27b8f7c4db4429eee2bccc))

* chore: improved usage docs (#618) ([`d29066c`](https://github.com/decoderesearch/SAELens/commit/d29066cc82337e09acc61646d3d0580ab4ef9056))

### Performance

* perf: vectorizing toy model hierarchy enforcement in hierarchy_modifier() (#620) ([`6ce12db`](https://github.com/decoderesearch/SAELens/commit/6ce12db50505222150189f16fcffbf9b715cebc8))

## v6.28.1 (2026-01-08)

### Chore

* chore: improve prompt for claude code reviews ([`818ed71`](https://github.com/decoderesearch/SAELens/commit/818ed71ab7b1117031e9de944cecfdb3d5f6b788))

### Fix

* fix: better warning message when trying to load a listed SAE from Huggingface (#617)

* fix: better warning message when trying to load a listed SAE directly from huggingface

* fix: add return type annotation to mock_sae_lens_loader

Co-authored-by: David Chanin &lt;chanind@users.noreply.github.com&gt;

---------

Co-authored-by: claude[bot] &lt;41898282+claude[bot]@users.noreply.github.com&gt;
Co-authored-by: David Chanin &lt;chanind@users.noreply.github.com&gt; ([`e077582`](https://github.com/decoderesearch/SAELens/commit/e0775827bbc49439b2acc32e2f646fc0b0fea6e9))

## v6.28.0 (2026-01-08)

### Chore

* chore: use sticky comments for claude code review (#616) ([`26bf6be`](https://github.com/decoderesearch/SAELens/commit/26bf6bec6cdc3641b017dc046117da3465edf521))

### Feature

* feat: Support for Training Toy SAEs on Synthetic Data (#615)

* WIP toy models

* renaming toy model -&gt; synthetic

* more shuffling

* adding hierarchy modifier

* allow passing multiple modifiers to the activations generator

* adding firing prob helpers and simplifying trainer

* adding mcc eval

* updating hierarchy helpers

* renaming train helper

* simplifying feature dictionary

* adding toy model tutorial

* adding toy model tutorial

* adding docs

* changes from CR

* adding more test coverage

* fixing formatting

* more CR fixes

* adding extra validation to correlation matrix

* more improvements from CR ([`9d942d8`](https://github.com/decoderesearch/SAELens/commit/9d942d847e5d3ae56340ffbe7e62af4175ff3dd9))

## v6.27.3 (2026-01-05)

### Performance

* perf: simplify activation store loading batches (#614)

* perf: simplify activation store loading batches

* fixing benchmark typing

* change from CR ([`4dd0a95`](https://github.com/decoderesearch/SAELens/commit/4dd0a955ad0b4f05d3f97fffc1ed3bb4837a8def))

## v6.27.2 (2026-01-04)

### Fix

* fix: stop mixing buffer from growing indefinitely on high mix fraction (#613) ([`a385f4a`](https://github.com/decoderesearch/SAELens/commit/a385f4aeb9779772e99cba07bb323023fe4721be))

## v6.27.1 (2026-01-02)

### Fix

* fix: handle empty or nearly empty sequences when disable_concat_sequences=True (#611) ([`0e4b3e9`](https://github.com/decoderesearch/SAELens/commit/0e4b3e9397a30659a2f25b469130c197bdc20bba))

## v6.27.0 (2026-01-01)

### Documentation

* docs: adding docs for extending SAELens with custom runners (#610)

* adding docs for extending SAELens with custom runners

* updating docs

* fixing docs typo ([`3c0f86d`](https://github.com/decoderesearch/SAELens/commit/3c0f86db678d0bc97040272ef2a645b3416fcacf))

### Feature

* feat: allow control of the mixing portion used by the activations store (#609)

* feat: allow explicit control of the mixing portion used by the activation store

* disable shuffling when mix_fraction = 0

* cleaning up test

* updating docs from CR

* fixing test ([`f8f0094`](https://github.com/decoderesearch/SAELens/commit/f8f009476c5f2efa322ffacf3c6216fb11f1c8df))

## v6.26.2 (2025-12-28)

### Fix

* fix: properly convert batchtopk SAEs from dictionary_learning library in SAE.from_pretrained. (#608)

* fix: loading of some batchtopk SAEs from pretrained.

Prior to this commit, the following code:

```
import torch
from sae_lens import SAE
from sae_lens.analysis.hooked_sae_transformer import
HookedSAETransformer

release, sae_id, model_name = &#34;llama-3.1-8b-instruct-andyrdt&#34;,
&#34;resid_post_layer_23_trainer_1&#34;, &#34;meta-llama/Llama-3.1-8B-Instruct&#34;
sae = SAE.from_pretrained(release, sae_id, device=&#39;cpu&#39;)
```

would fail with the error:

```
    RuntimeError: Error(s) in loading state_dict for StandardSAE:
        Unexpected key(s) in state_dict: &#34;threshold&#34;.
```
It seems likely that many other BatchTopKSAEs, particularly those by the
same author, would suffer from the same.

Below is a partial history of this issue generated by Claude Code
and then perused by me for correctness and edited by me for brevity.

The andyrdt SAEs use `dict_class: BatchTopKSAE` in their config, which in
particular has a field named &#34;threshold&#34;. However, the architecture detection in
`get_dictionary_learning_config_1_from_hf` only recognized `MatryoshkaBatchTopKSAE`
as needing the `jumprelu` architecture, not plain `BatchTopKSAE`.

1. **Before commit 58d0cd7** (SAEBench Matryoshka SAEs):
   - The loader did not add `threshold` to state_dict
   - BatchTopKSAE loaded as StandardSAE with architecture=&#34;standard&#34;
   - The threshold parameter was silently discarded
   - SAEs loaded successfully but **incorrectly**: activations were computed
     with plain ReLU instead of threshold-masked JumpReLU
   - This meant wrong latent activations, but no error

2. **After commit 58d0cd7**:
   - The commit added threshold handling: `if &#34;threshold&#34; in encoder: state_dict[&#34;threshold&#34;] = threshold`
   - It also added architecture detection for `MatryoshkaBatchTopKSAE` -&gt; `jumprelu`
   - But `BatchTopKSAE` still fell through to `architecture: standard`
   - Now the loader includes `threshold` in state_dict, but StandardSAE
     rejects the unexpected key
   - SAEs fail to load entirely

There&#39;s a remark in the batchtopk training that they are saved as
jumprelu SAEs for inference, which seems to have been severely
misleading for these. My guess about this (which the repo owners should
know the ground truth about) is that the andyrdt SAEs were trained not
using this repo, so their conversion to JumpReLU and inclusion of
&#39;threshold&#39; parameter was simply never supported in the first place.

* add a test to load config for andyrdt saes

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`144c9e5`](https://github.com/decoderesearch/SAELens/commit/144c9e5cc51848b5bbcde4d1df65dc26d3e8e988))

## v6.26.1 (2025-12-28)

### Fix

* fix: enable remaining gemma scope 2 transcoders (#607) ([`7a5b4a7`](https://github.com/decoderesearch/SAELens/commit/7a5b4a7ae24ac4f717de9b8ab2358bffd776326d))

### Unknown

* core: fix docs code highlighting issue with 1password plugin (#606) ([`95ebc89`](https://github.com/decoderesearch/SAELens/commit/95ebc89da6e7a18c510f19daedbe9885d8042303))

## v6.26.0 (2025-12-26)

### Feature

* feat: Matching Pursuit SAEs (#601)

* implementing matching pursuit SAE implementation

* optimizing matching pursuit function

* handle 3d inputs

* dtype nonsense

* adding aux loss based on topk saes

* try using more no-grad to reduce mem usage

* further memory improvements for backwards pass

* check convergence less often

* more optimizations

* adding max iterations option

* removing gram option

* removing aux loss from mp saes

* forcing decoder init norm to be 1.0 for mp saes

* adding another test

* adding docs for trainin MP-SAEs

* updating docs further

* changes from Claude CR

* fixing test

* final tweaks pre merge

* adding  option

* fixing docs

* tweaking tests

* fixing docstrings ([`b317d08`](https://github.com/decoderesearch/SAELens/commit/b317d08b9c68938f60219d086cd7c1d573023124))

## v6.25.1 (2025-12-23)

### Performance

* perf: improve memory usage when loading SAEs from pretrained (#603)

* perf: improve memory usage when loading SAEs from pretrained

* fixing tests

* adding more tests

* changes from CR

* more test fixes

* more tests

* updating docstrings ([`25a7ad0`](https://github.com/decoderesearch/SAELens/commit/25a7ad0c56e1f325ce154e1be5cf2521da5dace1))

## v6.25.0 (2025-12-22)

### Feature

* feat: adds some neuronpedia entries for 27b-it (#602) ([`895a90d`](https://github.com/decoderesearch/SAELens/commit/895a90d83986fe3eeeda10f66e0902fcfb53514a))

## v6.24.2 (2025-12-21)

### Chore

* chore: expand user dir when caching saes in docs build (#599) ([`7dcacaa`](https://github.com/decoderesearch/SAELens/commit/7dcacaaf8606504d87a0e4cc5384b1498d89c695))

* chore: improve docs caching in CI (#598) ([`728cb2b`](https://github.com/decoderesearch/SAELens/commit/728cb2b4875b2266c4f2157d3c024427caf5131c))

* chore: cache saes config info when building docs in CI (#597)

* chore: cache saes config info when building docs in CI

* reduce max workers ([`a44e1b1`](https://github.com/decoderesearch/SAELens/commit/a44e1b127cd4144e151fcaac9ba71e0b6385d7bd))

### Fix

* fix: gemma 3 270m workaround is no longer needed (#600) ([`c090df3`](https://github.com/decoderesearch/SAELens/commit/c090df38ce13c20374da3522ea3782d2789e4938))

## v6.24.1 (2025-12-20)

### Fix

* fix: skip invalid gemma scope 2 transcoders (#596) ([`d388d32`](https://github.com/decoderesearch/SAELens/commit/d388d328fb0b4f8b6b273e416ee922256dbd7aba))

## v6.24.0 (2025-12-19)

### Documentation

* docs: cleaner pretrained saes table (#594) ([`6c6c408`](https://github.com/decoderesearch/SAELens/commit/6c6c4082535554699238ec5e11693ab219fd0abf))

### Feature

* feat: Gemma Scope 2 (#595)

* adding loaders for gs

* adding transcoder loading

* fixing transcoder loading / adding config tests

* adding d_out to transcoder cfg

* support loading CLTs

* update loaders for new gemma-scope configs

* updating pretrained_saes.yaml

* add some neuronpedia entries to the pretrained yaml

* fix: gemma 270m doesnt have pt, 270m SAE directory workaround

* fix: 270m doesn&#39;t have pt

* change gg/gs -&gt; google

* add fallback to infer confg dict if missing from repo

* fixing gemma-scope-2 SAE ids

* fixing linting

* hackily fixing new typing issue

---------

Co-authored-by: Johnny Lin &lt;hijohnnylin@gmail.com&gt; ([`10d3aea`](https://github.com/decoderesearch/SAELens/commit/10d3aeac13d7d30c8c235f4c02de0b7e58f823f0))

## v6.23.0 (2025-12-18)

### Chore

* chore: remove unused CI disk space  (#593)

* chore: delete extra models after download in CI

* use a github action to clean up disk space at start of CI ([`ec2613c`](https://github.com/decoderesearch/SAELens/commit/ec2613cb966ddad8070b20ccc70a92f85f0efff4))

### Feature

* feat: SAEBench Matryoshka SAEs (#592)

* Load SAEBench Matryoshka SAEs

The Matryoshka SAEs trained for SAEBench aren&#39;t supported by the
dictionary learning loader. This commit implements a loader and adds
some of the SAEs to the pretrained SAE config.

An automated test is included, and the following script was used to test
loading the individual SAEs and check their fraction of variance
explained is within range.

```
import torch
from transformer_lens import HookedTransformer
from sae_lens.evals import get_sparsity_and_variance_metrics
from sae_lens.training.activation_scaler import ActivationScaler
from sae_lens.training.activations_store import ActivationsStore
from sae_lens import SAE
from itertools import product

device = &#34;cuda&#34; if torch.cuda.is_available() else &#34;cpu&#34;

sae_ids = [f&#34;blocks.12.hook_resid_post__trainer_{i}&#34; for i in range(6)]
releases = [
    &#34;saebench_gemma-2-2b_width-2pow12_date-0108&#34;,
    &#34;saebench_gemma-2-2b_width-2pow14_date-0107&#34;,
    &#34;saebench_gemma-2-2b_width-2pow16_date-0107&#34;,
]

model = HookedTransformer.from_pretrained(&#34;gemma-2-2b&#34;, device=device)

for release, sae_id in product(releases, sae_ids):
    sae = SAE.from_pretrained(
        release = release,
        sae_id = sae_id,
        device = device,
    )

    activation_store = ActivationsStore.from_sae(
        model=model,
        sae=sae,
        dataset=&#34;NeelNanda/pile-10k&#34;,
        dataset_trust_remote_code=False,
        streaming=False,
        store_batch_size_prompts=8,
        device=device,
    )

    with torch.no_grad():
        variance_metrics, _ = get_sparsity_and_variance_metrics(
            sae=sae,
            model=model,
            activation_store=activation_store,
            activation_scaler=ActivationScaler(),
            n_batches=32,
            compute_l2_norms=False,
            compute_sparsity_metrics=True,
            compute_variance_metrics=True,
            compute_featurewise_density_statistics=False,
            eval_batch_size_prompts=32,
            model_kwargs={},
        )

    explained_variance = variance_metrics[&#34;explained_variance&#34;]
    sparsity = variance_metrics[&#34;l0&#34;]
    print(f&#34;{release:&lt;45} {sae_id:&lt;40} {sparsity:&lt;10} {explained_variance:&lt;15}&#34;)
```

* minor changes to PR code

---------

Co-authored-by: pleask &lt;pleask@pleask.dur.ac.uk&gt;
Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`58d0cd7`](https://github.com/decoderesearch/SAELens/commit/58d0cd7318852648f2e401d5cc25e8b6654ad06d))

## v6.22.3 (2025-11-24)

### Chore

* chore: updating claude permissions ([`797acc3`](https://github.com/decoderesearch/SAELens/commit/797acc3cda7b1f4b97784c8d1cba3df97e8e55bd))

* chore: Add Claude Code GitHub Workflow (#589)

* &#34;Claude PR Assistant workflow&#34;

* &#34;Claude Code Review workflow&#34; ([`34ed031`](https://github.com/decoderesearch/SAELens/commit/34ed0317157c70a68868abebe3dddf5dddd43af2))

### Fix

* fix: Add epsilon to fold_W_dec_norm to prevent NaN from division by zero (#590)

* fix: Add epsilon to fold_W_dec_norm to prevent NaN from division by zero

When decoder weights have zero norm (dead latents), the division in
`fold_W_dec_norm` produces NaN values. This adds `.clamp(min=1e-8)` to
prevent division by zero in all implementations.

Also adds regression tests that verify `fold_W_dec_norm` handles zero-norm
decoder rows without producing NaN values.

Fixes #588

🤖 Generated with [Claude Code](https://claude.com/claude-code)

Co-authored-by: David Chanin &lt;chanind@users.noreply.github.com&gt;

* fixing formatting

---------

Co-authored-by: claude[bot] &lt;41898282+claude[bot]@users.noreply.github.com&gt;
Co-authored-by: David Chanin &lt;chanind@users.noreply.github.com&gt; ([`006a75b`](https://github.com/decoderesearch/SAELens/commit/006a75b5b1c450bcc28ba296b54506d503c599de))

## v6.22.2 (2025-11-19)

### Fix

* fix: allow None context_size in SAEs if explicitly overridden (#587)

* fix: allow None context_size in SAEs if explicitly overridden

* adding test ([`082c777`](https://github.com/decoderesearch/SAELens/commit/082c7773568ce7173faf6d120c4f285e84f4df13))

## v6.22.1 (2025-11-14)

### Chore

* chore: skip temporal sae from HF on CI to save disk space (#586) ([`b34447d`](https://github.com/decoderesearch/SAELens/commit/b34447d6dbbaf8bad638b067f4819f66d3232c69))

### Fix

* fix: jaxtyping annotation error (#585)

* fix: jaxtyping annotating error

* removing jaxtyping annotations

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`eb86497`](https://github.com/decoderesearch/SAELens/commit/eb864974e7b2e3dd15fb4136e685e737c711faba))

## v6.22.0 (2025-11-11)

### Feature

* feat: add neuronpedia links to pretrained yaml (#583)

* fix: add neuronpedia entry for gf sae

* fix: add neuronpedia entry for gf sae ([`853af37`](https://github.com/decoderesearch/SAELens/commit/853af370db47a51f1c3b8b555328bc45a387d28c))

## v6.21.0 (2025-11-02)

### Feature

* feat: gpt-oss-20b andyrdt (#580) ([`c82f75d`](https://github.com/decoderesearch/SAELens/commit/c82f75d948c8efc5792ae382b194bc7f2b9fc97f))

## v6.20.1 (2025-10-28)

### Fix

* fix: update pypi publisher ([`2541e2c`](https://github.com/decoderesearch/SAELens/commit/2541e2c3e0e74f868b5082c67e852ab2409588d8))

## v6.20.0 (2025-10-27)

### Feature

* feat: Temporal SAE integration (#575)

* clauded temporal SAE integration

* setting up tests and removing intermediate files

* use SAELens names for weights

* updating implementation

* disallow folding w dec norm for temporal saes

* added temporal sae

* Revert &#34;added temporal sae&#34;

This reverts commit c6447901110b26b5d09e5504847a11a86acab8f1.

* added warning to standalone decoding

* updated loading temporal sae to safetensors format

* fixing syntax issues

* testing sae inference

* fix: 1. W_enc not initialized for tied weights and 2. added scaling factor.

* added end-to-end comparison with original implementation of TemporalSAE

* fixed linting

* fix: set temporal hook_name, fix lint

* add neuronpedia entries to yaml

* use gemma-2-2b instead of google/gemma-2-2b in pretrained yaml

* make W_enc optional for Temporal SAE

* adapted tests

* ruff formatting

* fixed layer index of temporal Llama SAEs

* fix: temporal pretrained yaml

* fix: undo formatting change

* Fix hook_resid_post ID in pretrained_saes.yaml

* fix: final corrections for temporal SAEs llama yaml

* moving scaling into temporal SAEs for now

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt;
Co-authored-by: Johnny Lin &lt;hijohnnylin@gmail.com&gt; ([`888c586`](https://github.com/decoderesearch/SAELens/commit/888c58696ceeabf22e9980149dca52c1bb655e37))

## v6.19.0 (2025-10-27)

### Chore

* chore: update more urls in docs given new repo url (#578) ([`137e3c7`](https://github.com/decoderesearch/SAELens/commit/137e3c7ecdeee45bbbc4038bd925f3adb57492cb))

* chore: Update image source in README.md ([`8d8fc97`](https://github.com/decoderesearch/SAELens/commit/8d8fc97c38ce6729270294ddeb667b824dcd3177))

* chore: update URLs for new repo (#577) ([`a8f9adf`](https://github.com/decoderesearch/SAELens/commit/a8f9adf69e199fa169a68b2b4fe614a54f971ea8))

### Feature

* feat: adding support for loading goodfire llama 3 SAEs (#579) ([`f5beb32`](https://github.com/decoderesearch/SAELens/commit/f5beb329dfc784fbbc595bde2bec43c410dcedf4))

## v6.18.0 (2025-10-22)

### Feature

* feat: add LLMRunnerConfig.from_dict() method (#574) ([`8f16fa5`](https://github.com/decoderesearch/SAELens/commit/8f16fa54c95c2eacc7f3d3e7e77a7d9348f131d3))

## v6.17.0 (2025-10-18)

### Feature

* feat: Resume training from checkpoints (#561)

* setting up saving / resuming from checkpoints in training

* adding some tests for checkpointing

* more tests

* adding docs

* reverting notebooks, not sure why they changed

* try busting CI cache

* fixing tests

* fixing tests

* changes from CR ([`dee399c`](https://github.com/decoderesearch/SAELens/commit/dee399c4ccdc9e29ed1f539c4af03c17aba48c4a))

## v6.16.3 (2025-10-18)

### Fix

* fix: sync matryoshka implementation with dictionary_learning (#571) ([`9809d8a`](https://github.com/decoderesearch/SAELens/commit/9809d8a9a2ea3de4e45f27a336bb9242126f6a14))

## v6.16.2 (2025-10-18)

### Fix

* fix: improve batchtopk handling of 3d+ inputs (#570) ([`92ef848`](https://github.com/decoderesearch/SAELens/commit/92ef8484428d2e52a88983abedef283347c2e00f))

## v6.16.1 (2025-10-16)

### Fix

* fix: pretrained_sae_loader doc file link (#569) ([`61638d2`](https://github.com/decoderesearch/SAELens/commit/61638d269670f9e686bea373d4e3f0f432ed54e3))

## v6.16.0 (2025-10-14)

### Feature

* feat: include step num in train step input (#568) ([`d7cecc4`](https://github.com/decoderesearch/SAELens/commit/d7cecc456cf61a4b9a7b5cce8c9a55b1623bdbc5))

## v6.15.0 (2025-10-13)

### Feature

* feat: adding support for training Matryoshka BatchTopK SAEs (#567)

* feat: adding MatryoshkaBatchTopKSAE

* Apply suggestion from @anthonyduong9

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* changes from CR

* Update sae_lens/llm_sae_training_runner.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

---------

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt; ([`43977ad`](https://github.com/decoderesearch/SAELens/commit/43977ad2c1054d4868ec124f7a5c398c4a8e0f2b))

## v6.14.2 (2025-10-10)

### Fix

* fix: Make run_evals() default behavior match the CLI behavior (#560)

* Make run_evals() default behavior match the CLI behavior

* minor tweaks to PR and linting and formatting

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`c2b0c94`](https://github.com/decoderesearch/SAELens/commit/c2b0c94eb3599d9a3936d418dae26ccd5537d6f5))

## v6.14.1 (2025-10-10)

### Fix

* fix: notebooks should use cfg.metadata.prepend_bos, not cfg.prepend_bos (#566) ([`64bcaa8`](https://github.com/decoderesearch/SAELens/commit/64bcaa8edb15a2fa7ea58571098780db9343d4f1))

## v6.14.0 (2025-10-10)

### Feature

* feat: rescale topk SAE decoder during training (#565)

* feat: rescale topk SAE decoder during training

* updating docstring for BatchTopKSAEConfig

* fixing test

* Update tests/saes/test_topk_sae.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update sae_lens/saes/topk_sae.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update sae_lens/saes/topk_sae.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/saes/test_standard_sae.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/saes/test_topk_sae.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/saes/test_topk_sae.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/saes/test_topk_sae.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/saes/test_batchtopk_sae.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/saes/test_batchtopk_sae.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/saes/test_batchtopk_sae.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/saes/test_batchtopk_sae.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/saes/test_sae.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* changes from CR

---------

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt; ([`e6d8738`](https://github.com/decoderesearch/SAELens/commit/e6d8738280cd97531ed48105d450d6b62ecec0cf))

## v6.13.1 (2025-10-08)

### Chore

* chore: report 5mb disk usage swings in tests (#563)

* report 50mb disk usage swings in tests

* switching to smaller datasets and having smaller threshold for printing disk usage ([`7ef8946`](https://github.com/decoderesearch/SAELens/commit/7ef89464501008fabdd1346c826fd0638215dbfa))

* chore: track disk usage in tests and clean up some space (#562)

* track disk usage in tests to figure out where disk is going

* more logging

* more reporting

* using older method of outputting disk space in CI

* output diff in disk space from tests

* reducing disk usage

* adding tmate debugging

* tweaking caches ([`f3d587f`](https://github.com/decoderesearch/SAELens/commit/f3d587f21eceedf2d3987ccdb055e1bddc15d354))

### Documentation

* docs: simplifying jumprelu docs ([`1e556b1`](https://github.com/decoderesearch/SAELens/commit/1e556b102e502bd94dae29c50f3c5c6834772f09))

* docs: adding tips in the docs for which SAE architectures to use (#556) ([`382010c`](https://github.com/decoderesearch/SAELens/commit/382010c53f95feefc9f5d239f1814d5fd4d5b8cc))

* docs: adding docs for making custom SAE classes (#537) ([`be87864`](https://github.com/decoderesearch/SAELens/commit/be878649968892a5bd52aa2f05f433beb9e8ec61))

### Fix

* fix: Make prepend_bos=True work for disable_concat_sequences case (#559)

* Make prepend_bos=True work for disable_concat_sequences case

* fixing formatting

* more tests and fixed linting

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`28da94e`](https://github.com/decoderesearch/SAELens/commit/28da94efdb3d99fde05df575c677e62389899ac7))

## v6.13.0 (2025-10-04)

### Chore

* chore: adding a test for folding scaling factor all architectures (#555) ([`795363b`](https://github.com/decoderesearch/SAELens/commit/795363b64dce401db6adc9f05fffd6dd83f47920))

### Feature

* feat: optional sparse-decoding for topK SAEs (#550)

* Add kernel skeleton and remove redundant b_enc param from TopK class

* Add option in topK to save SAE activations as a sparse tensor

* Add sparse activation config flag &amp; update tests

* Linting changes

* Making sparse COO tensors compatible with HookedTransformer (WIP)

* Changes to make sparse SAE intermediate implementation transparent to TransformerLens Hooks

* Add formatting script (for future optimization)

* Address PR review comments

* allow multidim sparsity in topk saes

* fix logging with sparse feature acts

* switch TopK to use dense tensors by default in case users are extending / using this module

* bust CI cache to hopefully get CI to not run out of disk...

* disable autocase for sparse.mm

* default TopK SAEs to disable sparse training until we can improve performance

* updating docs for topk config

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`3d61660`](https://github.com/decoderesearch/SAELens/commit/3d616600bf2a2956f5af246f970267af577bb8d2))

## v6.12.3 (2025-09-26)

### Fix

* fix: properly convert old SAELens TopK SAEs on load (#554)

* fix: properly convert old SAELens TopK SAEs on load

* fixing other loading test ([`9e71055`](https://github.com/decoderesearch/SAELens/commit/9e71055b1e93405e657abd32792fd4a8ce5d84bc))

## v6.12.2 (2025-09-26)

### Fix

* fix: typo in sae.py leading to misleading warning (#552) ([`52afbda`](https://github.com/decoderesearch/SAELens/commit/52afbdab2b7dbfad2c2e71d7546f0d67e18ae954))

## v6.12.1 (2025-09-10)

### Fix

* fix: andy&#39;s last name starts with a not r 😓 ([`3376126`](https://github.com/decoderesearch/SAELens/commit/337612674e5f370864bf41eb6f13a4bb2b7fb111))

## v6.12.0 (2025-09-10)

### Feature

* feat: add misaligned persona SAEs (#548)

* feat: add andyrdt llama/qwen SAEs

* update np names

* skip redundant/long test ([`4ec6d52`](https://github.com/decoderesearch/SAELens/commit/4ec6d52da6fdc8b45f6be69a4b5b35ca62caaf19))

## v6.11.1 (2025-09-08)

### Documentation

* docs: removing unnecessary fields from sae-table generation (#542) ([`3432f00`](https://github.com/decoderesearch/SAELens/commit/3432f0059bc1d90119fe48f88e17ac07aea3a620))

### Fix

* fix: allow float for batchtopk k param (#547) ([`c332b6c`](https://github.com/decoderesearch/SAELens/commit/c332b6ca3b78a7df59886385210ce915db66c6a6))

## v6.11.0 (2025-09-03)

### Feature

* feat: support Anthropic&#39;s JumpReLU training setup (#541)

* feat: support Anthropic&#39;s JumpReLU training setup

* Update sae_lens/saes/jumprelu_sae.py

Co-authored-by: Copilot &lt;175728472+Copilot@users.noreply.github.com&gt;

* improving tests

* Update docs/training_saes.md

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* feedback from CR

---------

Co-authored-by: Copilot &lt;175728472+Copilot@users.noreply.github.com&gt;
Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt; ([`3d81e2d`](https://github.com/decoderesearch/SAELens/commit/3d81e2d9290eca485fd6b1f83039432673e21037))

## v6.10.0 (2025-09-01)

### Feature

* feat: add `output_path` option to LLM training runner (#536)

* feat: adding an explit output_path param to llm runner

* allow setting  for checkpoint paths

* changes from CR ([`03cabd8`](https://github.com/decoderesearch/SAELens/commit/03cabd8ef1f7b21fe0cc1abc6783292e0ddf7b11))

## v6.9.1 (2025-08-30)

### Fix

* fix: add config loader for mntss clt by layer (#535)

* feat: add mntss clts to pretrained yaml

* fix: make config loader for mntss CLTs

* fix: pyright

* changes from CR

* bust hf cache

* fixing linting

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`c2a678f`](https://github.com/decoderesearch/SAELens/commit/c2a678f42c9255ae70879b7ae8367ca7f8d8e00f))

## v6.9.0 (2025-08-29)

### Feature

* feat: add mntss clts to pretrained yaml (#534) ([`26f29f9`](https://github.com/decoderesearch/SAELens/commit/26f29f928fecabec10178e1926cd10df7e9fa95b))

## v6.8.0 (2025-08-27)

### Feature

* feat: Migrate Neuronpedia usages to either the library or remove it (#528)

* Remove automated_interpretability and all usages

* fix: missed removing other autointerp package in pyproject.toml ([`571c81f`](https://github.com/decoderesearch/SAELens/commit/571c81f7ea050e44e9f85b1991e09139cc0344d6))

## v6.7.0 (2025-08-27)

### Feature

* feat: Load CLTs from mntss as single-layer transcoders (#526)

* load each layer of mntss CLTs as its own transcoder

* rename mntss clt loader

* fixing mntss loading

* fixing linting ([`60c3848`](https://github.com/decoderesearch/SAELens/commit/60c3848675b527c76cba1ffd72b4abdc197cb20b))

## v6.6.5 (2025-08-27)

### Chore

* chore: reduce disk usage in CI (#533)

* chore: skip caching .venv to save disk space

* try skipping hf cache

* trying to just skip all caching

* more debugging logging for disk space

* more debugging logging for disk space

* more debugging

* less logging, more speed

* reducing disk usage of some tests

* breaking hf cache ([`a2b4cb1`](https://github.com/decoderesearch/SAELens/commit/a2b4cb1239c7086f4efe522678b4c866448b6dfc))

### Documentation

* docs: migration doc - note that non-essential config values are moved into cfg.metadata (#529) ([`52b5ac8`](https://github.com/decoderesearch/SAELens/commit/52b5ac8a6691a299447bd6eb371f0dfbe56c707d))

### Fix

* fix: Stable Kullback-Leibler in evals.py  (#532)

* Update evals.py

* chore: fmt

* test that kl calculation matches original behavior

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`72a40e8`](https://github.com/decoderesearch/SAELens/commit/72a40e8d0d914877c17a985037f5c7e934c897ce))

## v6.6.4 (2025-08-20)

### Fix

* fix: move automated-interpretability to an optional dependency in sae-lens (#525)

* move automated-interpretability to an optional dependency in sae-lens

* moving automated-interpretability imports into functions that use them

* adding automated-interpretability to dev deps for CI

* adding helpful error message if user tries to run stuff that requires automated-interp

* fixing tests ([`6b09859`](https://github.com/decoderesearch/SAELens/commit/6b0985974621e91517ad81eef3d2c63909f9c5c4))

## v6.6.3 (2025-08-18)

### Fix

* fix: fixing mwhanna 14b transcoder loading (#523) ([`3a4b415`](https://github.com/decoderesearch/SAELens/commit/3a4b415bc7b9db0c1f205ac279094a63e8c8eb95))

## v6.6.2 (2025-08-18)

### Fix

* fix: fixing mwhanna 8b qwen transcoder paths (#522)

* fixing mwhanna 8b qwen transcoder paths

* catch just the not found error in huggingface hub ([`256617a`](https://github.com/decoderesearch/SAELens/commit/256617a75070aab81cd3a6048131901e87760908))

## v6.6.1 (2025-08-18)

### Fix

* fix: compare unscaled input with unscaled output in var explained (#521)

* fix: compare unscaled input with unscaled output in var explained

* move sparsify loading into a closure to avoid doubling memory usage ([`10d04ae`](https://github.com/decoderesearch/SAELens/commit/10d04ae41440d68001f76cfb6974294493fa762e))

* fix: relaxing saelens deps (#519)

* relaxing saelens deps

* fixing types

* fixing tests

* fixing formatting

* pin sparsify version in tests

* hopefully fixing sparsify test

* trying to fix sparsify test another way... ([`66f575a`](https://github.com/decoderesearch/SAELens/commit/66f575a063bd3202f1f89cd05122ff7759adaa8c))

## v6.6.0 (2025-08-14)

### Feature

* feat: adding mwhanna qwen transcoders to pretrained list (#515)

* adding mwhanna qwen transcoders to pretrained list

* bust cache to hopefully fix disk space issue in CI

* fix: update transformerlens version, add -lowl0 to pretrained_saes repo_id, add neuronpedia IDs

* fix: test for neuronpedia id on qwen

* adding a mlp.hook_in hook for mwhanna transcoders

* updating model_from_pretrained_kwargs for mwhanna saes

---------

Co-authored-by: Johnny Lin &lt;hijohnnylin@gmail.com&gt; ([`6e1a04f`](https://github.com/decoderesearch/SAELens/commit/6e1a04fbf4d2eca6f885a33f2fa1649f6619283f))

## v6.5.3 (2025-08-11)

### Fix

* fix: dont apply b_dec to Gemma Scope transcoder inputs (#516)

* fix: dont apply b_dec to transcoder input

* fixing tests

* change from cr ([`57888fa`](https://github.com/decoderesearch/SAELens/commit/57888fa583f7916c20f4ea87379e7727ad27b72a))

## v6.5.2 (2025-08-09)

### Fix

* fix: allow `sae_lens.evals` command to work with legacy datasets (#514)

* Fix  command

* fixing type issue

* fixing test

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`daeca02`](https://github.com/decoderesearch/SAELens/commit/daeca02fd5874c30de103016b4d8ec0e919d43e0))

## v6.5.1 (2025-08-03)

### Fix

* fix: Revert &#34;upgrades python-semantic-release to latest (#510)&#34; (#512)

This reverts commit c361af6893907a16b8d77ebec73b026fed1eb76d. ([`e717cb4`](https://github.com/decoderesearch/SAELens/commit/e717cb4501d40270a16396f920418df49f4125e7))

## v6.5.0 (2025-08-03)

### Feature

* feat: load GemmaScope transcoders with SAE.from_pretrained (#509)

* working addition of gemma 2 transcoders

* working transcoder implementation and tests

* removed skip transcoders

* restored broken loading functions

* updated for formatting and linting

* increased test tolerance

* removed transcoder training code

* final changes from CR

* fixing remaining tests and linting

---------

Co-authored-by: Curt Tigges &lt;curttigges@Curts-MacBook-Pro.local&gt;
Co-authored-by: Curt Tigges &lt;curttigges@Curts-MBP-2.lan&gt;
Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`72f38ef`](https://github.com/decoderesearch/SAELens/commit/72f38ef5662baa193844fbeb75de0c7ce6bb87e7))

## v6.4.0 (2025-07-31)

### Feature

* feat: deprecates eval_hook (#511) ([`0c91973`](https://github.com/decoderesearch/SAELens/commit/0c919734cf0175311da421d9841645ed54eba90f))

### Unknown

* upgrades python-semantic-release to latest (#510) ([`c361af6`](https://github.com/decoderesearch/SAELens/commit/c361af6893907a16b8d77ebec73b026fed1eb76d))

## v6.3.1 (2025-07-26)

### Fix

* fix: adds batchtopk to architecture choices (#508) ([`9c758f7`](https://github.com/decoderesearch/SAELens/commit/9c758f77bd62d9384d9173bb0cab0260f1252eda))

### Unknown

* upgrades python-semantic-release (#507)

* upgrades python-semantic-release

* downgrades to v9 ([`596889a`](https://github.com/decoderesearch/SAELens/commit/596889a49a605bbd66a7beda47256711efca9ce7))

* deletes TrainSAEOutput (#506) ([`7ceb4ab`](https://github.com/decoderesearch/SAELens/commit/7ceb4ab73ff3d73b330a86935edb377a2681c539))

## v6.3.0 (2025-07-18)

### Feature

* feat: adds fields for sequence logic in ActivationsStore (#492)

* adds fields for sequence logic in ActivationsStore

* adds docstrings to LanguageModelSAERunnerConfig

* groups params for ActivationsStore together

* adds disable_concat_sequences to concat_and_batch_sequences()

* adds disable_concat_sequences to PretokenizedDatasetMetadata

* replaces exclude_bos_between_sequences with sequence_separator_token

* updates test name

* fixes tests

* adds params to ActivationsStore.from_sae()

* adds fields to SAEMetdata ([`25fc5c3`](https://github.com/decoderesearch/SAELens/commit/25fc5c38e78525dee2490305ff914a5f6637bd7e))

## v6.2.0 (2025-07-17)

### Chore

* chore: updating docs for v6 release (#502) ([`07196e1`](https://github.com/decoderesearch/SAELens/commit/07196e156b26bed746336e7cefdae8a29d0d80aa))

### Feature

* feat: adds aux loss coefficient to TopK training config (#497)

* adds aux loss coefficient to TopK training config

* fixes aux loss coefficient ([`ce310f5`](https://github.com/decoderesearch/SAELens/commit/ce310f5b04f532422a57ce585ff824a0162cd003))

### Unknown

* Replace allclose with testing assert close (#480)

* replaces torch.allclose() with torch.testing.assert_close()

* removes type: ignore comment

* makes changes to augment generated messages

* extracts repeated code to helpers

* removes unnecessary args

* updates after rebase ([`f39763f`](https://github.com/decoderesearch/SAELens/commit/f39763f5d1530b4eb1805cc45699bc72f0cc0eed))

## v6.1.0 (2025-07-16)

### Chore

* chore: add more test coverage (#504)

* chore: more tests for pretrained_sae_loaders

* adding some more tests for llm_sae_training_runner evals

* more load_model tests

* adding more tests

* adding more tests and removing unused methods

* more minor tests

* deleting more unused code

* deleting more unused code and adding more tests

* tweaking equivalence test ([`f4ba87a`](https://github.com/decoderesearch/SAELens/commit/f4ba87ad91c780a3f09e7801c2d837b3489fbca8))

### Feature

* feat: BatchTopK SAE training (#505)

* feat: BatchTopK SAE training

* Update sae_lens/saes/batchtopk_sae.py

Co-authored-by: Copilot &lt;175728472+Copilot@users.noreply.github.com&gt;

* removing unused post-act fn from topk/batchtopk

* removing mention of &#39;noise&#39; from comments

* adding batchtopk to ALL_ARCHITECTURES

* fixing tests / simplifying config munging

* more docs tweaks

---------

Co-authored-by: Copilot &lt;175728472+Copilot@users.noreply.github.com&gt; ([`7b7c283`](https://github.com/decoderesearch/SAELens/commit/7b7c283bddaa235012592bf4ca519f821b861136))

### Unknown

* removes Deploy alpha branch docs step (#503)

* removes Deploy alpha branch docs step

* reverts changes to index.md

* removes alpha and beta from build.yml ([`2991a94`](https://github.com/decoderesearch/SAELens/commit/2991a9438ddba0fc991ac4f42155862d34640e76))

## v6.0.0 (2025-07-14)

### Breaking

* feat: v6.0.0 release

BREAKING CHANGE: v6 release ([`6dbb447`](https://github.com/decoderesearch/SAELens/commit/6dbb447be9233e4a08333785b330ce8faae504da))

### Unknown

* SAELens v6  (#500)

* Reorganized folders

* fixing toolkit paths

* First draft of base and standard SAEs

* Working implementation of separated standard SAE

* working, tested equivalents to old sae types

* training SAE wrapper now passing tests

* SAEs passing most tests

* All tests passing with restructured SAE classes

* HookedSAETransformer now passing tests

* formatting fixes

* importing changes to topk SAE aux loss from #432

* extracts logging fields to class (#444)

* extracts logging fields to class

* applies make format

* fixes comment

* changes default value for wandb_project

* fixing equivalence tests

* getting tests passing again

* removing proxy classes

* fixing type errors

* move tests around

* allow running deploy on alpha and beta branches

BREAKING CHANGE: incompatible config structure

* updating workflow to run on pushes to alpha and beta

* updating semantic release config to hopefully run alpha/beta builds

* feat: refactor config

BREAKING CHANGE: refactor config options

* 6.0.0-rc.1

Automatically generated by python-semantic-release

* Refactor arch configs (#468)

* wip: refactoring architecture configs

* move to separate config classes per architecture

* wip: fixing tests

* working on getting more tests passing

* fixing more tests / typing issues

* adding support for converting from old config formats

* fixing more tests

* fixing more tests

* fixing more tests and typings

* fixing more tests

* fixing linting

* ensuring runner config is also uploaded if available

* fix init to match old heuristic init

* Update sae_lens/config.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update sae_lens/config.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update sae_lens/training/sae_trainer.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/refactor_compatibility/test_jumprelu_sae_equivalence.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/refactor_compatibility/test_jumprelu_sae_equivalence.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update sae_lens/util.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* changes from CR

* fixing formatting

* Update sae_lens/config.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* changes from CR

* fixing registry.py naming

* Update sae_lens/saes/sae.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* rename meta -&gt; metadata

* fixing tests

* updating docs

* fixing docs

* fixing tests

---------

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* chore: versioned docs (#485)

* feat: arch configs

* 6.0.0-rc.2

Automatically generated by python-semantic-release

* chore: improving mkdocs setup with mike (#487)

* updating docs to install pre-release version of saelens

* feat: Decouple training from LLM activation store / LLM evals (#496)

* Refactor activations store to be an iterator

* fixing some activations store tests

* wip: removing hook_layer param

* adding early stopping support to the HF model proxy wrapper

* WIP removing dependency of act store and model from trainer

* fixing tests

* fixing activations cache runner

* fixing linting and types

* Update benchmark/test_language_model_sae_runner.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update benchmark/test_language_model_sae_runner.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update benchmark/test_language_model_sae_runner.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update benchmark/test_language_model_sae_runner.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update benchmark/test_language_model_sae_runner_multiple_devices.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update benchmark/test_language_model_sae_runner_multiple_devices.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/training/test_mixing_buffer.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/training/test_sae_trainer.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/training/test_sae_trainer.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/training/test_sae_trainer.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/training/test_sae_trainer.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update sae_lens/llm_sae_training_runner.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update sae_lens/llm_sae_training_runner.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update sae_lens/load_model.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update sae_lens/training/activation_scaler.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update sae_lens/training/sae_trainer.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/training/test_activation_scaler.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/training/test_activation_scaler.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* fixes from CR

* fixing type checking - thanks Anthony!

* fixing formatting

* fixing notebook

* Update sae_lens/util.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/training/test_sae_trainer.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update sae_lens/util.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* changes from CR

---------

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* 6.0.0-rc.3

Automatically generated by python-semantic-release

* feat: Final 6.0.0 changes (#499)

* fixing metadata issues in SAELens

* changing from_pretrained() to directly return the SAE instead of a tuple of objects

* fixing call error

* fixing test_sae_fold_w_dec_norm_all_architectures

* removing unused file

* fixing bugs around serializing and unserializing configs

* deleting layer_norm normalization - this is never used

* removing mse_normalization, tanh-relu, and noise_scale, as these are basically never used

* fixing test

* fixing eval_all_loadable_saes benchmark

* letting claude write some tests for neuronpedia integration

* claude continuing to go ham on neuronpedia tests

* fixing LLM CLI runner

* fixing linting

* turning SAEMetadata into more of a dict-like class to decouple it from LLM-trained SAEs

* cleaning up tutorials

* adding migration docs

* further doc updates

* Update docs/migrating.md

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update sae_lens/saes/sae.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update docs/training_saes.md

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update tests/test_llm_sae_training_runner.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update sae_lens/training/sae_trainer.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* changes from CR

* fixing formatting

* fixing typing in test

* fixing connor_rob_hook_z SAE loading

* fixing hook_z reshaping for pretrained saes more robustly

---------

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* 6.0.0-rc.4

Automatically generated by python-semantic-release

* try bumping cache to solve CI disk space issue

* allow old usage of SAE.from_pretrained() to continue to work (#501)

* feat: make from_pretrained() gracefully fall back to original behavior

* 6.0.0-rc.5

Automatically generated by python-semantic-release

---------

Co-authored-by: Curt Tigges &lt;curttigges@Curts-MacBook-Pro.local&gt;
Co-authored-by: Curt Tigges &lt;curttigges@Curts-MBP.lan&gt;
Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;
Co-authored-by: github-actions &lt;github-actions@github.com&gt; ([`b866149`](https://github.com/decoderesearch/SAELens/commit/b866149822188e8c4c5191bb2edecbbc892c1504))

## v5.11.0 (2025-07-12)

### Feature

* feat: adds sparsify_huggingface_loader() (#476)

* adds sparsify_huggingface_loader()

* adds sparsify_disk_loader()

* adds test

* adds test for sparsify_huggingface_loader()

* adds type: ignore for weird error ([`976aa4b`](https://github.com/decoderesearch/SAELens/commit/976aa4b5f3232e5bad8c5abb4610dce3d6f56711))

### Unknown

* fixes alias already exists error (#493) ([`abcf9a6`](https://github.com/decoderesearch/SAELens/commit/abcf9a603acf9344d249f0a595e89be45b77b7cf))

## v5.10.7 (2025-06-10)

### Fix

* fix: permanent invite links ([`3928618`](https://github.com/decoderesearch/SAELens/commit/3928618eccb37f862492a03bd8314a960994fd68))

## v5.10.6 (2025-06-09)

### Chore

* chore: fix mike alias error ([`0c42989`](https://github.com/decoderesearch/SAELens/commit/0c4298907309a3277960150669c482deeac0a11e))

### Fix

* fix: links ([`5f04566`](https://github.com/decoderesearch/SAELens/commit/5f04566471607ccd2a361b0bb8767da62e626495))

## v5.10.5 (2025-05-28)

### Fix

* fix: running doc build on release (#489) ([`13e0647`](https://github.com/decoderesearch/SAELens/commit/13e064737ee4ada0cb0b7973b71ea2ead3398595))

## v5.10.4 (2025-05-28)

### Chore

* chore: improving mkdocs setup with mike (#487) ([`d4f7aea`](https://github.com/decoderesearch/SAELens/commit/d4f7aeaee2d97310807d22799eb62dcc57dd4bb1))

* chore: versioned docs (#485) ([`e64e411`](https://github.com/decoderesearch/SAELens/commit/e64e41114c4aa3ebe6d3cb7c3784ed72cb9dae25))

* chore: Remove unused files (#481)

* removes make_hf_repo.sh

* removes eval_metrics_resid_mid_oai.csv

* removes check_open_ai_sae_metrics.ipynb

* removes content dir

* removes unused files in docs dir ([`3bc1285`](https://github.com/decoderesearch/SAELens/commit/3bc128567dc0bbb7c1305f967b31ad906f055c58))

### Fix

* fix: adding a link to the pre-release docs from main docs page (#488) ([`ed47131`](https://github.com/decoderesearch/SAELens/commit/ed4713153cf5f586f97c2be528f72a46c33841aa))

## v5.10.3 (2025-05-19)

### Fix

* fix: fix abnormally large llamascope L0. (#483)

* make llamascope (base model) compatible with sae.fold_activation_norm_scaling_factor

* make llamascope (base model) compatible with sae.fold_activation_norm_scaling_factor ([`4cafc09`](https://github.com/decoderesearch/SAELens/commit/4cafc09e2bd0c6e265fa2b1234f23fb587b2842a))

## v5.10.2 (2025-05-12)

### Fix

* fix: add more matryoshka SAEs to neuronpedia inference (#478) ([`e59354b`](https://github.com/decoderesearch/SAELens/commit/e59354bfca032f1b7fd3ccf6cf24fe416fec0b95))

## v5.10.1 (2025-05-07)

### Fix

* fix: heuristic init should place latents anywhere in the space (#474)

* fix: heuristic init should place latents anywhere in the space

* Update tests/training/test_sae_initialization.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

---------

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt; ([`38ca106`](https://github.com/decoderesearch/SAELens/commit/38ca1067a45df683f456268a0fc2e2a586255bc6))

## v5.10.0 (2025-05-05)

### Chore

* chore: deletes dict_to_nested() (#470) ([`73d4659`](https://github.com/decoderesearch/SAELens/commit/73d465992c8c956cd81d6e8e77dad8aa73af2ccf))

### Feature

* feat: Add configuration for decoder norms under decoder_heuristic_init. (#471) ([`3395e3d`](https://github.com/decoderesearch/SAELens/commit/3395e3dcf47f112a5b610be03c45e12d4eb4d1c6))

## v5.9.2 (2025-04-29)

### Chore

* chore: fixing incorrect citation format (#464) ([`be0e55f`](https://github.com/decoderesearch/SAELens/commit/be0e55f69d360a0100027de1cf3f1a1606cf5552))

### Fix

* fix: Use the whole batch when estimating norm scaling factor. (#467)

The code was taking the first sample from the batch instead of the
first layer. ([`de98213`](https://github.com/decoderesearch/SAELens/commit/de98213f321b4b8b5ee0b11184d742e90efe3b94))

## v5.9.1 (2025-04-16)

### Chore

* chore: update maintainer citation (#461) ([`929fe06`](https://github.com/decoderesearch/SAELens/commit/929fe0657a31340584ec6078b51ff4905b881967))

### Fix

* fix: replaces clone of sparsify with eai-sparsify-package (#462)

* replaces clone of sparsify with eai-sparsify-package

* bumps version ([`67c290c`](https://github.com/decoderesearch/SAELens/commit/67c290cae2581c5948baa3a926fb2181a66026ef))

## v5.9.0 (2025-04-11)

### Feature

* feat: custom loading converters for SAE.from_pretrained() and SAE.load_from_disk() (#433)

* WIP

* polishing loaders and docs

* Update docs/index.md

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update docs/index.md

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update sae_lens/sae.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* Update sae_lens/training/training_sae.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* changes from cr

* fixing type checking

* fixing circular import

---------

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt; ([`e117ed8`](https://github.com/decoderesearch/SAELens/commit/e117ed838bcd0694cc24f950942d0c9d19b23266))

## v5.8.1 (2025-04-06)

### Fix

* fix: adding missing 9b matryoshka SAE (#460) ([`1f742fd`](https://github.com/decoderesearch/SAELens/commit/1f742fd590724a9e23bac15ceb329fc4afd3481e))

## v5.8.0 (2025-04-04)

### Chore

* chore: Added a tokenized dataset for llama3.2 to docs (#452) ([`b6a96b5`](https://github.com/decoderesearch/SAELens/commit/b6a96b536cc602db09292ae3ba27aa0a411a65f7))

### Feature

* feat: Use conventional explained variance definition (#443)

* Use conventional explained variance definition

* fixing linting and polishing PR

* fixing test

* adding an identity test for evals

* changes from CR

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`6d1b42a`](https://github.com/decoderesearch/SAELens/commit/6d1b42aaeb747b4070e9f8f7c55403103b3bf9c9))

## v5.7.1 (2025-04-04)

### Chore

* chore: adding HF_TOKEN to docs build in CI (#458) ([`db632e5`](https://github.com/decoderesearch/SAELens/commit/db632e51be8dd90fb7f1fd3215771dbd8357fab2))

### Fix

* fix: removing strangely missing gemma 2 9b SAE (#459) ([`ff718a4`](https://github.com/decoderesearch/SAELens/commit/ff718a4d8a2f3ceca01a01f5316511199476871a))

### Unknown

* reenable build step ([`ecec830`](https://github.com/decoderesearch/SAELens/commit/ecec830774160990b44097d7332d8397d0477f48))

## v5.7.0 (2025-04-04)

### Chore

* chore: stop streaming datasets in tests (#454)

* chore: stop streaming datasets in tests

* try running fewer python versions in parallel in tests to keep from spamming hf

* test setting HF token ([`986cec0`](https://github.com/decoderesearch/SAELens/commit/986cec08b5aeb07acbac40acea61b839772949eb))

* chore: adds cron job to check pretrained_saes.yaml (#453)

* adds cron job to check pretrained_saes.yaml

* makes names more descriptive

* deletes extraneous file

* fixes filename

* adds missing in Hugging Face condition to create issue ([`910e52b`](https://github.com/decoderesearch/SAELens/commit/910e52bcaec5f246735639616cf088896dda778c))

* chore: removes .flake8 (#449)

* converts .flake8 to pyproject.toml

* Revert &#34;converts .flake8 to pyproject.toml&#34;

This reverts commit 764679d383fcd0fd70487dffb759cd42ff58ddfd.

* removes .flake8

* deletes requirements.txt ([`2cb39cb`](https://github.com/decoderesearch/SAELens/commit/2cb39cb087f9570a4a3ce4ee9a80fe1c428f9500))

* chore: adds Ruff rule to check for banned imports (#450) ([`46569b9`](https://github.com/decoderesearch/SAELens/commit/46569b95e0b43c7cb27d425348178a3c7f798ce7))

* chore: move tsea.py into tutorial submodule (#420)

* move tsea.py into tutorial submodule

* adding newline ([`1de69ce`](https://github.com/decoderesearch/SAELens/commit/1de69ce9c52a02d397f4117a03f15f6a4bac89eb))

### Documentation

* docs: Slack link was expired ([`4f79969`](https://github.com/decoderesearch/SAELens/commit/4f799697aff91abdc034e1499b60257257845291))

### Feature

* feat: adding matryoshka-dc saes ([`748845e`](https://github.com/decoderesearch/SAELens/commit/748845ee2d5db4d33172c37cbfd8cf24182a5439))

### Fix

* fix: temporarily disable broken build check to force release ([`a1e5a9f`](https://github.com/decoderesearch/SAELens/commit/a1e5a9f3768297f8354416b1152e8ad5933a29b3))

* fix: removes deleted gemma-scope-9b-pt-res-canonical SAE (#457) ([`39dc66e`](https://github.com/decoderesearch/SAELens/commit/39dc66e85ae3dc8710e3eb73a6946f603a2c3d53))

### Unknown

* Merge pull request #455 from jbloomAus/adding-dc-matryoshka-saes

feat: adding matryoshka-dc saes ([`9702f36`](https://github.com/decoderesearch/SAELens/commit/9702f362686b3eb127abc65dfe7c5ad2156765d8))

* add neuronpedia ID for some layers of matryoshka-dc ([`4dfcf0b`](https://github.com/decoderesearch/SAELens/commit/4dfcf0b95378a6807ac15f6357ea34277e66c23f))

* Merge pull request #448 from jbloomAus/update_slack

docs: Slack link was expired ([`aa76a12`](https://github.com/decoderesearch/SAELens/commit/aa76a12c9ee2e386c851999ddbf3787cc5140257))

## v5.6.1 (2025-03-17)

### Fix

* fix: Ensure activation scaling factor set before initializing b_dec  when needed (#440)

Co-authored-by: Keltin Grimes &lt;kgrimes@sei.cmu.edu&gt; ([`1145a62`](https://github.com/decoderesearch/SAELens/commit/1145a62ae94ceac4b0ff3f60485aa311b1f08991))

* fix: base k_aux on d_in instead of d_sae in topk aux loss (#432)

* fix: base k_aux on d_in instead of d_sae in topk aux loss

* detaching error before aux loss and fixing tests

* changes from cr

* fixing tests ([`5325c06`](https://github.com/decoderesearch/SAELens/commit/5325c06309c543078e35f63e4e9fb5402811aec7))

## v5.6.0 (2025-03-12)

### Feature

* feat: Add support for dataset name in PretokenizeRunner (#438)

Summary of updates:
- Added optional dataset name parameter
- Updated metadata to track dataset name and column name
- Added test for loading dataset with name argument and checking metadata
- Updated tests to use PretokenizeRunner instead of depricated pretokenizer_runner

Co-authored-by: Keltin Grimes &lt;kgrimes@sei.cmu.edu&gt; ([`1dc4ef6`](https://github.com/decoderesearch/SAELens/commit/1dc4ef655a0bc2e7e70c8f8682e86da99bb6b7cd))

### Fix

* fix: fix bug with PretokenizeRunner with streaming=True (#442)

* Fixed issue with PretokenizeRunner with streaming=True

* raise error if streaming with num_proc &gt; 1

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`40a5924`](https://github.com/decoderesearch/SAELens/commit/40a59240f1999c716415d81fccc891170ef19d03))

## v5.5.2 (2025-02-25)

### Fix

* fix: Merge pull request #435 from jbloomAus/np_r1

fix: Pretrained YAML for ds r1 ([`871cdf0`](https://github.com/decoderesearch/SAELens/commit/871cdf0ec08d77bc6bd44f3e88119d291b200b5c))

* fix: deepseek ([`ddb1042`](https://github.com/decoderesearch/SAELens/commit/ddb10426e6260466cb16a05bfbf908e314c7ce0f))

## v5.5.1 (2025-02-25)

### Fix

* fix: Merge pull request #434 from jbloomAus/np_r1

fix: neuronpedia links for DS R1 ([`cd85f6d`](https://github.com/decoderesearch/SAELens/commit/cd85f6dd6b372c99b5f0c2b07d5778976f044c8f))

* fix: neuronpedia links for DS R1 ([`c335c91`](https://github.com/decoderesearch/SAELens/commit/c335c911bb3b88221b10f9e8848f19e6c054cb40))

## v5.5.0 (2025-02-22)

### Chore

* chore: skip failing test so CI passes ([`4f4a7b7`](https://github.com/decoderesearch/SAELens/commit/4f4a7b7265bae33a5e28adb9263d113b8b6c20dd))

* chore: fixing docs sae table for deepseek SAE (#421)

* chore: fixing docs sae table for deepseek SAE

* Update sae_lens/toolkit/pretrained_sae_loaders.py

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt;

* adding test from CR

---------

Co-authored-by: Anthony Duong &lt;42191920+anthonyduong9@users.noreply.github.com&gt; ([`8760f9e`](https://github.com/decoderesearch/SAELens/commit/8760f9e0fc3d57f57b279d03d98a9ff93fba9043))

### Feature

* feat: Merge pull request #431 from Hzfinfdu/main

Supports llama scope r1 distill SAEs ([`cf754b3`](https://github.com/decoderesearch/SAELens/commit/cf754b3a52f8dbefd2e609041785f650c46a538d))

### Fix

* fix: force build ([`be45fa3`](https://github.com/decoderesearch/SAELens/commit/be45fa374f99e47e3009483c93a117af3e00e14e))

* fix: force build ([`a8f38e1`](https://github.com/decoderesearch/SAELens/commit/a8f38e1243002c808d6ee5019565c31553b9a477))

### Unknown

* add all sae paths and meta data to pretrained_saes.yaml ([`f099d15`](https://github.com/decoderesearch/SAELens/commit/f099d15dde3483687de263d145c3e44cbcbd47b8))

* add all sae paths and meta data to pretrained_saes.yaml ([`52f0133`](https://github.com/decoderesearch/SAELens/commit/52f01331afd9297adfc1a4420cbd9706a41ddf7b))

* fix format errors ([`f99bbbf`](https://github.com/decoderesearch/SAELens/commit/f99bbbf5244885b5cda73604f6f8348777224a51))

* add support of llamascope R1 distilled ([`131263d`](https://github.com/decoderesearch/SAELens/commit/131263dbff4dd898ac57c0977b46130c03f86779))

## v5.4.2 (2025-02-11)

### Chore

* chore: remove ToyModelSAERunnerConfig (#424) ([`9af8bc0`](https://github.com/decoderesearch/SAELens/commit/9af8bc08818a02f34d89d77758f26f733cbd4c29))

* chore: Update config.py to remove duplicate of `train_batch_size_tokens: int = 4096` in line 162 and line 188 (#411) ([`220471b`](https://github.com/decoderesearch/SAELens/commit/220471bce38e5c8b29489b9c7b11821bae011189))

### Fix

* fix: properly parse CLI dict options as json (#423)

* fix: properly parse CLI dict options as json

* Update config.py ([`a5ac0f0`](https://github.com/decoderesearch/SAELens/commit/a5ac0f0ea5fa9d5d1895956e5ba1358fdd65bc8a))

## v5.4.1 (2025-02-03)

### Chore

* chore: moves files in tests/unit to tests (#417) ([`251d3cd`](https://github.com/decoderesearch/SAELens/commit/251d3cd853e19ae54d09959a1b853e45c09b57b0))

* chore: removing overlooked legacy file (#416) ([`02360b0`](https://github.com/decoderesearch/SAELens/commit/02360b06931cdc9b67f2b81bc96929253f7a7e19))

* chore: delete legacy files (#415)

* deleting legacy files

* moving tsea stuff into tutorials dir ([`157e2ad`](https://github.com/decoderesearch/SAELens/commit/157e2ad127467b4d7bda555b24a526e85d437a50))

### Fix

* fix: ensure flattened_mask is on correct device in evals (#418) ([`38370d4`](https://github.com/decoderesearch/SAELens/commit/38370d41c02507d84f95fa58e5b070d46fb88d7f))

## v5.4.0 (2025-02-02)

### Feature

* feat: ignore special tokens in SAE training (#413)

* feat: allow masking special tokens during training

* filter out special tokens in activations store before passing to trainer

* ignore special tokens in evals too ([`9e269df`](https://github.com/decoderesearch/SAELens/commit/9e269df65a3227eb1d5d451231c04243271c895b))

## v5.3.4 (2025-01-31)

### Chore

* chore: fix sae loading in logits_lens_with_features.ipynb example (#406)

when load `sae` through `SAE.from_pretrained`, `sae_id` should change with `layer` not always `blocks.0.hook_resid_pre` ([`36dab85`](https://github.com/decoderesearch/SAELens/commit/36dab85319464218500963bd7159e6ace6cbf230))

### Fix

* fix: remove restrictive typeguard dependency (#414)

merging as this is a problem in the current production release and should be uncontroversial ([`77de73c`](https://github.com/decoderesearch/SAELens/commit/77de73c625fedb154384f88d4ca80ad9016a66b7))

### Unknown

* added NP name to R1 distillation SAE ([`8ccc556`](https://github.com/decoderesearch/SAELens/commit/8ccc5563ab91c30c2dfb887d7380d2e528577b5a))

* Merge pull request #412 from jbloomAus/feature/qresearch-r1-distill-l19-sae

Added qresearch SAE for distilled R1 LLaMa ([`32f4a60`](https://github.com/decoderesearch/SAELens/commit/32f4a60ca209a04bbb09b1b1666108aa6a2709a1))

* Update pyproject.toml ([`84ee3d4`](https://github.com/decoderesearch/SAELens/commit/84ee3d42c0d8202b3b3fad52c8d4ba5c76b1a678))

* several updates to fix typing issues ([`9482155`](https://github.com/decoderesearch/SAELens/commit/948215562b1c44e39d97306a3a5c769b0b1f4f07))

* Added qresearch SAE for distilled R1 LLaMa ([`08191f4`](https://github.com/decoderesearch/SAELens/commit/08191f46e929e7779ca0958364d25c0b5ac2a8c6))

## v5.3.3 (2025-01-23)

### Fix

* fix: removing invalid gemma scope SAEs from the supported SAEs llist (#408) ([`60c97f5`](https://github.com/decoderesearch/SAELens/commit/60c97f5174545f8da0c6af5b52605633cf5e34a5))

## v5.3.2 (2025-01-17)

### Fix

* fix: fixing jumprelu threshold when folding dec norm (#404) ([`06b6669`](https://github.com/decoderesearch/SAELens/commit/06b66695ddcab4ee37969ba07e59b0ed76615748))

## v5.3.1 (2025-01-14)

### Chore

* chore: Fixed bug in the neuronpedia_integration cell in notebook  (#402)

* corrected basic loading tutorial

* fix formatting

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`4935b83`](https://github.com/decoderesearch/SAELens/commit/4935b8351d8b2bdcbcc6b4f3a5c61b33ab82cf9e))

### Fix

* fix: removing deleted saebench SAEs from pretrained_saes.yaml (#403) ([`65e1986`](https://github.com/decoderesearch/SAELens/commit/65e1986132d5dda94c01ad7d61d6a49a6c1f31aa))

## v5.3.0 (2024-12-29)

### Feature

* feat: Replace assert statements with exception code (#400)

* replaces assert statements with exception code

* replaces assert statements with exception code in less obvious cases

* removes unnecessary if and else statements ([`324be25`](https://github.com/decoderesearch/SAELens/commit/324be2581435fffa4bc9e31a0d329aefce6cc91f))

## v5.2.1 (2024-12-15)

### Fix

* fix: width for llamascope 32x was incorrect ([`355691f`](https://github.com/decoderesearch/SAELens/commit/355691f5becf1b20a8a2082869fff98a2314310d))

### Unknown

* Merge pull request #398 from jbloomAus/np_yaml

fix: width for llamascope 32x was incorrect ([`0617dba`](https://github.com/decoderesearch/SAELens/commit/0617dba96bf4acd64354b95e41d7abe68b6f7693))

* Update Llama Scope NP ids ([`26899cd`](https://github.com/decoderesearch/SAELens/commit/26899cdcb5f4831682162505abeb980e375888bb))

## v5.2.0 (2024-12-06)

### Chore

* chore: fix tokenizer typing for bos_token_id (#399) ([`b3b67d6`](https://github.com/decoderesearch/SAELens/commit/b3b67d6c26d7a088f02bd78f4082ec134a6fd6a0))

* chore: Replace isort black and flake8 with ruff (#393)

* replaces in cache_activations_runner.py

* replaces isort, black, adn flake8 with Ruff

* adds SIM lint rule

* fixes for CI check

* adds RET lint rule

* adds LOG lint rule

* fixes RET error

* resolves conflicts

* applies make format

* adds T20 rule

* replaces extend-select with select

* resolves conflicts

* fixes lint errors

* update .vscode/settings.json

* Revert &#34;update .vscode/settings.json&#34;

This reverts commit 1bb5497d7495f7fb0843bc4eb885ba90cf6b4f47.

* updates .vscode/settings.json

* adds newline ([`52dbff9`](https://github.com/decoderesearch/SAELens/commit/52dbff9d4311b873641c17cadcdc8a7f2c562269))

### Feature

* feat: Save estimated norm scaling factor during checkpointing (#395)

* refactor saving

* save estimated_norm_scaling_factor

* use new constant names elsewhere

* estimate norm scaling factor in `ActivationsStore` init

* fix tests

* add test

* tweaks

* safetensors path

* remove scaling factor on fold

* test scaling factor value

* format

* format

* undo silly change

* format

* save fn protocol

* make save fn static

* test which checkpoints have estimated norm scaling factor

* fix test

* fmt ([`63a15a0`](https://github.com/decoderesearch/SAELens/commit/63a15a010c3f018ae227584a0bc2866b04fe4f79))

### Fix

* fix: force build ([`53180e0`](https://github.com/decoderesearch/SAELens/commit/53180e000928695748dc56787f9995f3ee35096c))

* fix: typo in pretrained yaml ([`9db9e36`](https://github.com/decoderesearch/SAELens/commit/9db9e3660f866322a756ca7f596077537a5fa25e))

### Unknown

* Merge pull request #397 from jbloomAus/np_yaml

fix: typo in pretrained yaml ([`19bcb2e`](https://github.com/decoderesearch/SAELens/commit/19bcb2e3245962add858c289802cf9fb57c014b4))

## v5.1.0 (2024-11-30)

### Feature

* feat: Replace print with controllable logging (#388)

* replaces in pretrained_sae_loaders.py

* replaces in load_model.py

* replaces in neuronpedia_integration.py

* replaces in tsea.py

* replaces in pretrained_saes.py

* replaces in cache_activations_runner.py

* replaces in activations_store.py

* replaces in training_sae.py

* replaces in upload_saes_to_huggingface.py

* replaces in sae_training_runner.py

* replaces in config.py

* fixes error for CI

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`2bcd646`](https://github.com/decoderesearch/SAELens/commit/2bcd646bf69a116d5a7df14d2fe07988539a930b))

## v5.0.0 (2024-11-29)

### Breaking

* feat: Cleaned up CacheActionsRunnerConfig (#389)

BREAKING CHANGE: Superfluous config options have been removed

* Cleaned up CacheActionsRunnerConfig

Before `CacheActivationConfig` had a inconsistent config file for some
interopability with `LanguageModelSAERunnerConfig`. It was kind of
unclear which parameters were necessary vs redundant, and just was
fairly unclear.

Simplified to the required arguments:

- `dataset_path`: Tokenized or untokenized dataset
- `total_training_tokens`
- `model_name`
- `model_batch_size`
- `hook_name`
- `final_hook_layer`
- `d_in`

I think this scheme captures everything you need when attempting to
cache activations and makes it a lot easier to reason about.

Optional:

```
activation_save_path # defaults to &#34;activations/{dataset}/{model}/{hook_name}
shuffle=True
prepend_bos=True
streaming=True
seqpos_slice
buffer_size_gb=2 # Size of each buffer. Affects memory usage and saving freq
device=&#34;cuda&#34; or &#34;cpu&#34;
dtype=&#34;float32&#34;
autocast_lm=False
compile_llm=True
hf_repo_id # Push to hf
model_kwargs # `run_with_cache`
model_from_pretrained_kwargs
```

* Keep compatiability with old config

- Renamed to keep values same where possible
- Moved _from_saved_activations (private api for CachedActivationRunner)
  to cached_activation_runner.py
- Use properties instead of `__post_init__` ([`d81e286`](https://github.com/decoderesearch/SAELens/commit/d81e2862ce914c0b0f86c544fa8f4320c82032ac))

## v4.4.5 (2024-11-24)

### Fix

* fix: add missing np ([`9d26da4`](https://github.com/decoderesearch/SAELens/commit/9d26da40a35dcd335038df8724f94558a80766e0))

### Unknown

* Merge pull request #387 from jbloomAus/np_yaml

fix: add missing neuronpedia yaml entries ([`deae2a7`](https://github.com/decoderesearch/SAELens/commit/deae2a7e81552b9f055baf7da1084231a3a5811c))

## v4.4.4 (2024-11-24)

### Fix

* fix: add missing np ([`3192463`](https://github.com/decoderesearch/SAELens/commit/31924632d0e49c57fb3cf939a789e0b2aa10152d))

### Unknown

* Merge pull request #386 from jbloomAus/np_yaml

fix: add missing neuronpedia yaml entries ([`e35f998`](https://github.com/decoderesearch/SAELens/commit/e35f998f3d51ec5491347a3157838c96794f09d9))

## v4.4.3 (2024-11-24)

### Fix

* fix: add missing np ([`9b2a19c`](https://github.com/decoderesearch/SAELens/commit/9b2a19c86dea6c8b7d34736cdfaec28c40859440))

### Unknown

* Merge pull request #385 from jbloomAus/np_yaml

fix: add missing neuronpedia yaml entry ([`7ac5253`](https://github.com/decoderesearch/SAELens/commit/7ac5253d0f9c3fcc180b82e087070b96498da988))

## v4.4.2 (2024-11-24)

### Fix

* fix: update neuronpedia yaml entries ([`465c958`](https://github.com/decoderesearch/SAELens/commit/465c958e88b5be7578faafd1eb4e72c05da9fafc))

### Unknown

* Merge pull request #383 from jbloomAus/np_yaml

fix: update neuronpedia yaml entries ([`93b3dd2`](https://github.com/decoderesearch/SAELens/commit/93b3dd28e86d44c00b2a4db04745a472a4911c4d))

## v4.4.1 (2024-11-19)

### Fix

* fix: remove typeguard dependency (#380) ([`c555d9b`](https://github.com/decoderesearch/SAELens/commit/c555d9b4b3089bc2d0c4eecafa5e9df20f55ab50))

## v4.4.0 (2024-11-19)

### Feature

* feat: Topk SAE training (#370)

* feat: topk training

* adding tests

* adding docs for training topk saes

* fixing typing

* more tests

* adding topk to hidden pre test

* changes from CR

* temporarily adding typeguard so tests will pass ([`aa8f42b`](https://github.com/decoderesearch/SAELens/commit/aa8f42bf06d9c68bb890f4881af0aac916ecd17c))

## v4.3.5 (2024-11-18)

### Chore

* chore: adding test that all config params pass to sae (#379) ([`2a43b68`](https://github.com/decoderesearch/SAELens/commit/2a43b68fc7b7cd7f08dd3dc65d672992f7396eb1))

### Fix

* fix: Force build for the pretrained_saes.yaml update ([`8752dcc`](https://github.com/decoderesearch/SAELens/commit/8752dcc6b5b5de69b8b7f328073b24d20009bb94))

### Unknown

* Merge pull request #378 from jbloomAus/add-new-saebench-saes

Added new SAEBench gemma 2 2b SAEs ([`637b27b`](https://github.com/decoderesearch/SAELens/commit/637b27b3c1b8c8cb84bbed45ef77ab74784c2c05))

* reformat ([`6940c9b`](https://github.com/decoderesearch/SAELens/commit/6940c9bc29703e8778b01700931efc8ce9c25518))

* Fixed tests ([`5cddabd`](https://github.com/decoderesearch/SAELens/commit/5cddabddfb6c980285e6f189ca2ee5da18220936))

* corrected issues ([`209507b`](https://github.com/decoderesearch/SAELens/commit/209507b6300f558c05a9285666726a817ce9b29a))

* Added new SAEBench gemma 2 2b SAEs ([`f7cec02`](https://github.com/decoderesearch/SAELens/commit/f7cec026a531bf69e926bf4c70712325bb445e1c))

## v4.3.4 (2024-11-14)

### Fix

* fix: hotfix scale decoder norm is not passed to training sae (#377)

* fix: hotfix scale decoder norm is not passed to training sae

* remove default params from TrainingSAEConfig ([`38876b4`](https://github.com/decoderesearch/SAELens/commit/38876b45506aa763b847eb639c7a595d5985685d))

## v4.3.3 (2024-11-12)

### Fix

* fix: fixing jumprelu encode and save/load (#373)

* fix: jumprelu encode and save/load

* fixing tests

* changes from CR ([`17506ac`](https://github.com/decoderesearch/SAELens/commit/17506ac3d0a9401a766bf9ca7ad40f4ef26c85f4))

## v4.3.2 (2024-11-12)

### Chore

* chore: fixing whitespace so docs render as list not paragraph (#374) ([`156ddc9`](https://github.com/decoderesearch/SAELens/commit/156ddc9fbdc92217147257886f38a2d719e45bff))

* chore: add codecov.yaml and exclude legacy files (#372) ([`aa98caf`](https://github.com/decoderesearch/SAELens/commit/aa98caf9658a99fcb5c4295719110475b46f5862))

### Fix

* fix: add neuronpedia ids for llamascope ([`23b4912`](https://github.com/decoderesearch/SAELens/commit/23b491246426e03cae522282c1d491696bfe6433))

### Unknown

* Merge pull request #375 from jbloomAus/add_np_llamascope

fix: add neuronpedia ids for llamascope ([`60542fa`](https://github.com/decoderesearch/SAELens/commit/60542fa6f5c88ee9d08fc056f984863c9e07de66))

* Merge pull request #371 from jbloomAus/fix-llamascope-details

fixed llamascope sae names and loader ([`fecfe5d`](https://github.com/decoderesearch/SAELens/commit/fecfe5df8d478d1029b316071b3e05d08a5d4cf5))

* fixed llamascope sae names and loader ([`8f6bcb0`](https://github.com/decoderesearch/SAELens/commit/8f6bcb0f54345de7d1416da1b84efd27ddeba6ff))

* Merge pull request #369 from Hzfinfdu/main

Add Llama Scope SAEs &amp; improvements to evaluating ce scores. ([`a1546e6`](https://github.com/decoderesearch/SAELens/commit/a1546e6a9eaa32fe3c2cad0301e5bbb0946b9000))

* fix format for PR ([`1443b58`](https://github.com/decoderesearch/SAELens/commit/1443b58c45c314c803cd54af4a54ef96b373fdc2))

* feature(evals): mask ignore_tokens in replacement hooks for evaluation ([`ae67eaa`](https://github.com/decoderesearch/SAELens/commit/ae67eaab3173cf028e22f242b0f56d9413277b23))

* add support for Llama Scope SAEs ([`aaf2f29`](https://github.com/decoderesearch/SAELens/commit/aaf2f29bc45af69d6af791758b550cd38b063036))

## v4.3.1 (2024-11-10)

### Fix

* fix: fixing type errors after bad merge ([`4a08d0d`](https://github.com/decoderesearch/SAELens/commit/4a08d0d4126a183a7516146de798fcc2030d40fa))

* fix: only scale sparsity by dec norm if specified in the config (#365) ([`ceb2d3f`](https://github.com/decoderesearch/SAELens/commit/ceb2d3f8950fd0d0ed00a394fff56bc92aa93821))

## v4.3.0 (2024-11-10)

### Chore

* chore: updating training docs with tips / jumprelu (#366)

* chore: updating training docs with tips / jumprelu

* fixing missing space char ([`f739500`](https://github.com/decoderesearch/SAELens/commit/f73950052fe96e4cd07453b3393722b3f0c5da62))

### Feature

* feat: Support arbitrary huggingface causal LM models (#226)

* adding load_model helper for huggingface causal LM models

* polishing huggingface integration

* adding more tests

* updating docs

* tweaking docstrings

* perf fix: dont calculate loss by default

* better handling of HF tuple outputs

* fixing test

* changes from CR

* fixing default model params for huggingface models

* move hf model to device on load ([`044d4be`](https://github.com/decoderesearch/SAELens/commit/044d4be8b75f487da6f278adda657a6dcb7dbe7c))

### Performance

* perf: faster cleanup of datasets when caching activations (#367)

previously I used dataset.save_to_disk to write the final dataset, but
this can be slow. Instead I manually move the shards to the standard hf
format which allows us not to resave the entire dataset ([`a3663b7`](https://github.com/decoderesearch/SAELens/commit/a3663b79b4889f58e402790afb5701879392279c))

## v4.2.0 (2024-11-09)

### Chore

* chore: adding &#39;Load this SAE&#39; popup to docs table (#362) ([`1866aa7`](https://github.com/decoderesearch/SAELens/commit/1866aa75350b18d48c4f382fd395e68c0b098574))

* chore: more flexible training losses (#357)

* retun and log a dict from train step

* updating trainer loss pbar

* avoid unnecessary gpu sync

* fixing tests

* adding logging for unnormalized l1 loss ([`0c1179c`](https://github.com/decoderesearch/SAELens/commit/0c1179cc668d8ccea2cd8b4653ccc9ceabadec19))

### Feature

* feat: adding a CLI training runner (#359) ([`998c277`](https://github.com/decoderesearch/SAELens/commit/998c2779ebd4dda2375cc1d1f24f77889ec2cafc))

## v4.1.1 (2024-11-06)

### Chore

* chore: Update training_a_sparse_autoencoder.ipynb (#358)

Changed &#34;She lived in a big, happy little girl.&#34; to &#34;She lived in a big, happy little town.&#34; ([`b8703fe`](https://github.com/decoderesearch/SAELens/commit/b8703fe8332b6eb6c49df778f6550c59d2276458))

### Fix

* fix: load the same config from_pretrained and get_sae_config (#361)

* fix: load the same config from_pretrained and get_sae_config

* merge neuronpedia_id into get_sae_config

* fixing test ([`8e09458`](https://github.com/decoderesearch/SAELens/commit/8e094581c4772e33ec4577349ed0d02c6c90ed27))

## v4.1.0 (2024-11-03)

### Feature

* feat: Support training JumpReLU SAEs (#352)

* adds JumpReLU logic to TrainingSAE

* adds unit tests for JumpReLU

* changes classes to match tutorial

* replaces bandwidth constant with param

* re-add logic to JumpReLU logic to TrainingSAE

* adds TrainingSAE.save_model()

* changes threshold to match paper

* add tests for TrainingSAE when archicture is jumprelu

* adds test for SAE.load_from_pretrained() for JumpReLU

* removes code causing test to fail

* renames initial_threshold to threshold

* removes setattr()

* adds test for TrainingSAE.save_model()

* renames threshold to jumprelu_init_threshold

* adds jumprelu_bandwidth

* removes default value for jumprelu_init_threshold downstream

* replaces zero tensor with None in Step.backward()

* adds jumprelu to architecture type ([`0b56d03`](https://github.com/decoderesearch/SAELens/commit/0b56d035ce0fa12722d62cc1bc559bd4fd35e9f3))

## v4.0.10 (2024-10-30)

### Fix

* fix: normalize decoder bias in fold_norm_scaling_factor (#355)

* WIP: fix fold_norm_scaling

* fixing test ([`6951e74`](https://github.com/decoderesearch/SAELens/commit/6951e7437f0bf9a33727c2929982917d9f51e7d2))

## v4.0.9 (2024-10-24)

### Fix

* fix: typo in layer 12 YAML ([`d634c8b`](https://github.com/decoderesearch/SAELens/commit/d634c8b2e8665bc3156c46fc8b1b439e26c289c9))

### Unknown

* Merge pull request #349 from jbloomAus/np_id_fix_2

fix: use the correct layer for new gemma scope SAE sparsities ([`4c32de0`](https://github.com/decoderesearch/SAELens/commit/4c32de0de3efe9f35007df00c6b5aad102552150))

## v4.0.8 (2024-10-24)

### Fix

* fix: use the correct layer for new gemma scope SAE sparsities ([`a78b93e`](https://github.com/decoderesearch/SAELens/commit/a78b93e33ecfee5ff5e5b08cdf9076cdeabec573))

### Unknown

* Merge pull request #348 from jbloomAus/np_id_fix

fix: use the correct layer for new gemma scope SAE sparsities ([`1f6823a`](https://github.com/decoderesearch/SAELens/commit/1f6823a4881a26df18b7c23e2f3a29a8cc93bcf6))

## v4.0.7 (2024-10-23)

### Fix

* fix: Test JumpReLU/Gated SAE and fix sae forward with error term (#328)

* chore: adding tests a slight refactoring for SAE forward methods

* refactoring forward methods using a helper to avoid firing hooks

* rewording intermediate var

* use process_sae_in helper in training sae encode

* testing that sae.forward() with error term works with hooks

* cleaning up more unneeded device=cpu in tests ([`ae345b6`](https://github.com/decoderesearch/SAELens/commit/ae345b642ceeeb87851af1ffa180979cc3670c9b))

## v4.0.6 (2024-10-23)

### Chore

* chore: Add tests for evals (#346)

* add unit tests for untested functions

* adds test to increase coverage

* fixes typo ([`06594f9`](https://github.com/decoderesearch/SAELens/commit/06594f97cb56f9f013ae420c147db09300ef9be4))

### Fix

* fix: pass device through to SAEConfigLoadOptions properly (#347) ([`531b1c7`](https://github.com/decoderesearch/SAELens/commit/531b1c7cac6971a3a5e9178710e9b3773d415a00))

## v4.0.5 (2024-10-22)

### Fix

* fix: last NP id fix, hopefully ([`a470460`](https://github.com/decoderesearch/SAELens/commit/a47046055664ee7a42322c41e1067d286e475d9b))

### Unknown

* Merge pull request #345 from jbloomAus/last_np_id_fix

fix: last NP id fix, hopefully ([`d5a7906`](https://github.com/decoderesearch/SAELens/commit/d5a7906a676d688c44ff71245c1f3f3ba8419b1a))

## v4.0.4 (2024-10-22)

### Fix

* fix: np ids should contain model id ([`da5c622`](https://github.com/decoderesearch/SAELens/commit/da5c6224cd91027367cc3842be885a4f6ef5af78))

### Unknown

* Merge pull request #344 from jbloomAus/fix_np_ids_again

fix: np ids should contain model id ([`88d9a0b`](https://github.com/decoderesearch/SAELens/commit/88d9a0baec99596f0fb346a26c257758c9187662))

## v4.0.3 (2024-10-22)

### Fix

* fix: fix duplicate np ids ([`bcaf802`](https://github.com/decoderesearch/SAELens/commit/bcaf80291dc4ef5247df5c1223ee53bb38085da6))

* fix: yaml was missing some gemmascope np ids, update np id formats ([`3f43590`](https://github.com/decoderesearch/SAELens/commit/3f435903ff436ce93e78b444e8fd6bb63636ebf0))

### Unknown

* Merge pull request #343 from jbloomAus/fix_duplicate_np_ids

fix: fix duplicate np ids ([`4060d07`](https://github.com/decoderesearch/SAELens/commit/4060d0705903f5eb6c991ae9601a986af7c9c48d))

* Merge pull request #342 from jbloomAus/fix_yaml_missing_gemmascope_and_np_ids

fix: yaml was missing some gemmascope np ids, update np id formats ([`db2fa5f`](https://github.com/decoderesearch/SAELens/commit/db2fa5fd0e462c48b25005a9b49010cc6a962cce))

## v4.0.2 (2024-10-22)

### Fix

* fix: previous saebench yaml fixes were incomplete for pythia-70m-deduped ([`b0adf2d`](https://github.com/decoderesearch/SAELens/commit/b0adf2ddc39cd4ffd3bf9e4fa4eda8505e2ce17b))

### Unknown

* Merge pull request #341 from jbloomAus/fix_pythia70md_again

fix: previous saebench yaml fixes were incomplete for pythia-70m-deduped ([`72e3ef4`](https://github.com/decoderesearch/SAELens/commit/72e3ef4488f517e0992ff2648cb270fd2c4454ee))

## v4.0.1 (2024-10-20)

### Chore

* chore: reduce test space usage in CI (#336)

* chore: reduce test space usage in CI

* busting caches

* try reducing sizes further

* try using smaller datasets where possible

* tokenizing a super tiny dataset for tests ([`36e1d86`](https://github.com/decoderesearch/SAELens/commit/36e1d8662329981772b5b205f1a811b35e7f1d50))

### Fix

* fix: changes dtype default value in read_sae_from_disk() (#340) ([`5820585`](https://github.com/decoderesearch/SAELens/commit/5820585c33d880391fbdeb3faa69771889663f25))

### Unknown

* Merge pull request #339 from jbloomAus/fix/saeb-bench-model-names

updated SAE Bench pythia model names (and loader device cfg) ([`2057455`](https://github.com/decoderesearch/SAELens/commit/20574550118726d9e1c54f7ae1204e5e0f9daa9e))

* updated SAE Bench pythia model names (and loader device cfg) ([`2078eac`](https://github.com/decoderesearch/SAELens/commit/2078eaca0811356ecef1e84e5d9446032dcd59f1))

* Merge pull request #324 from jbloomAus/improving-evals

chore: Misc basic evals improvements (eg: consistent activation heuristic, cli args) ([`10f4773`](https://github.com/decoderesearch/SAELens/commit/10f4773bae2f18c37af72b3192403903e9425caa))

* Updated tests to be correct ([`d1b4f5d`](https://github.com/decoderesearch/SAELens/commit/d1b4f5d973e4c6715e404bf3e084102ff94fe24a))

* Organized basic eval metrics and eliminated NaNs ([`f6be1a6`](https://github.com/decoderesearch/SAELens/commit/f6be1a67725be22b64ad1b926e0c21a0556d0348))

* format with updated env ([`97622b5`](https://github.com/decoderesearch/SAELens/commit/97622b5e335fd7e866e908fc247ca1ec3c4c2bf8))

* format ([`31b2e9d`](https://github.com/decoderesearch/SAELens/commit/31b2e9df67d9c7f769cb99a592a1c02595421e52))

* fix other test from rebase ([`530a426`](https://github.com/decoderesearch/SAELens/commit/530a426424c0eddf6bbd961808753de05ba26b69))

* fix tests ([`92019ac`](https://github.com/decoderesearch/SAELens/commit/92019acc03356c3e8435cbb2ad59242b06c648cf))

* set type to int for ctx lens ([`e4b5be6`](https://github.com/decoderesearch/SAELens/commit/e4b5be6464e2959411e31611c87d72215d5a782a))

* update evaluating SAEs tutorial ([`d2bebbc`](https://github.com/decoderesearch/SAELens/commit/d2bebbc589482d782ddc11a11c9698a7bd1d29d1))

* moving SAE to correct device ([`b881b05`](https://github.com/decoderesearch/SAELens/commit/b881b05194e88ab831eafb71a4d75947c1711ddf))

* Added dataset_trust_remote_code arg ([`53dbde6`](https://github.com/decoderesearch/SAELens/commit/53dbde6ee1520494e12009bb1a39fe603d1a55de))

* Added trust_remote_code arg ([`b738924`](https://github.com/decoderesearch/SAELens/commit/b738924c2122ce6abece6ac584c0733af4e84a6e))

* Updated eval config explanations ([`d439927`](https://github.com/decoderesearch/SAELens/commit/d439927db290c1a4dc8c84b9fa9c36db559e997a))

* Added updated plots for feature metrics ([`7a4ce2d`](https://github.com/decoderesearch/SAELens/commit/7a4ce2de34d351e9beaee3a73edaad4846dcfe1c))

* Initial draft of evals tutorial ([`42309c8`](https://github.com/decoderesearch/SAELens/commit/42309c872173666518eb89c82d4313f43cc2d625))

* first pass evals notebook ([`8005ff9`](https://github.com/decoderesearch/SAELens/commit/8005ff91e6d722b412cd53505c956991a362e6d2))

* add verbose mode ([`15f1b59`](https://github.com/decoderesearch/SAELens/commit/15f1b59ec6506eeea7d0c5695681aaa7fe2b6244))

* add more cli args ([`bc17fa5`](https://github.com/decoderesearch/SAELens/commit/bc17fa502c67fd94609ecdafd46bdd048e93db3a))

* fix featurewise weight based metric type ([`d504a96`](https://github.com/decoderesearch/SAELens/commit/d504a963e37afe4d3f50fcb0daf9227027b3a97f))

* add featurewise weight based metrics ([`ed365c4`](https://github.com/decoderesearch/SAELens/commit/ed365c4889dd4e0ed39eff9e386472c4edbe8bc7))

* fix during training eval config ([`333d71c`](https://github.com/decoderesearch/SAELens/commit/333d71cb7b187a21fb1b6c5fd384c8a6dbd72aca))

* add feature density histogram to evals + consistent activation heuristic ([`9341398`](https://github.com/decoderesearch/SAELens/commit/9341398f2e16406acb166e09489909b474b57d17))

* keep track of tokens used seperately ([`c168c2b`](https://github.com/decoderesearch/SAELens/commit/c168c2b88af9102192848869a2b7fc879313cf5d))

* use evals code in CI ([`87601ba`](https://github.com/decoderesearch/SAELens/commit/87601ba7ee0b0e9a0626b349551401cda34e3daa))

* add cossim and relative reconstruction bias ([`c028072`](https://github.com/decoderesearch/SAELens/commit/c028072c2d6f0321f73950142e4cf3657c1d7d5d))

* add sae_lens version ([`a3123c8`](https://github.com/decoderesearch/SAELens/commit/a3123c84d767bf78f3d49d8d0ae16d2e47ae5989))

* remove redundant string in keys ([`a2dd2e0`](https://github.com/decoderesearch/SAELens/commit/a2dd2e029138cf22fdebb8bd20926cce9b1f3a89))

## v4.0.0 (2024-10-15)

### Breaking

* feat: Use hf datasets for activation store (#321)

BREAKING CHANGE: use huggingface for cached activations

* refactored load activations into new function

* activation store

* cache activation runner

* formatting and get total_size

* doing tests

* cleaner load buffer

* cleaner load dataset

* cleanup cache activation runner

* add comments

* failing test

* update

* fixed! set shuffle param in get_buffer

* fixed linting

* added more tests

* refactor tests &amp; cleanup

* format config.py

* added hook name mismatch test

* set deperacted to -1

* fix tempshards test

* update test name

* add benchmark: safetensors vs dataset

* added stop iteration at end of dataset

* don&#39;t double save

* add push to hub

* fix save

* fomatting

* comments

* removed unecessary write

* cleanup pushing to hub, same as PretokenizeRunnerConfig

* use num_buffers by default (rather than 64)

* update comment

* shuffle and save to disk

* cleanup error checking

* added cfg info

* delete to iterable

* formatting

* delete deprectated params

* set format of dataset

* fix tests

* delete shuffle args

* fix test

* made dynamic dataset creation shorter

* removed print statements

* showcase hf_repo_id in docs

---------

Co-authored-by: Tom Pollak &lt;tompollak100@gmail.com&gt;
Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`ff335f0`](https://github.com/decoderesearch/SAELens/commit/ff335f0a5dad1b2348854a3f20254f9de7310d83))

### Feature

* feat: support othellogpt in SAELens (#317)

* support seqpos slicing

* add basic tests, ensure it&#39;s in the SAE config

* format

* fix tests

* fix tests 2

* fix: Changing the activations store to handle context sizes smaller than dataset lengths for tokenized datasets.

* fix: Found bug which allowed for negative context lengths. Removed the bug

* Update pytest to test new logic for context size of tokenized dataset

* Reformat code to pass CI tests

* Add warning for when context_size is smaller than the dataset context_size

* feat: adding support for start and end position offsets for token sequences

* Add start_pos_offset and end_pos_offset to the SAERunnerConfig

* Add tests for start_pos_offset and end_pos_offset in the LanguageModelSAERunnerConfig

* feat: start and end position offset support for SAELens.

* Add test for CacheActivationsRunnerConfig with start and end pos offset

* Test cache activation runner wtih valid start and end pos offset

* feat: Enabling loading of start and end pos offset from saes. Adding
tests for this

* fix: Renaming variables and a test

* adds test for position offests for saes

* reformats files with black

* Add start and end pos offset to the base sae dict

* fix test for sae training runner config with position offsets

* add a benchmark test to train an SAE on OthelloGPT

* Remove double import from typing

* change dead_feature_window to int

* remove print statements from test file

* Rebase on seqpos tuple implementation and remove start/end pos offset

* Reword docstring for seqpos to be clearer.

* Added script to train an SAE on othelloGPT

---------

Co-authored-by: callummcdougall &lt;cal.s.mcdougall@gmail.com&gt;
Co-authored-by: jbloomAus &lt;jbloomaus@gmail.com&gt;
Co-authored-by: liuman &lt;zhenninghimme@gmail.com&gt; ([`7047f87`](https://github.com/decoderesearch/SAELens/commit/7047f877979952836e6778827248918818716b96))

* feat: add get_sae_config() function (#331)

* extracts code to get_connor_rob_hook_z_config()

* extracts code into get_dictionary_learning_config_1()

* extract repeated lines to above conditions

* fixes incorrect function name

* extracts code in generate_sae_table.py to function

* removes unnecessary update()

* replaces calls to specific loaders with get_sae_config()

* replaces **kwargs with dataclass

* refactors attribute access

* renames SAEConfigParams to SAEConfigLoadOptions

* gets rid of indent

* replaces repo_id, folder_name with release, sae_id

* extracts to get_conversion_loader_name()

* extracts if-else to dict

* move blocks to sensible place

* extracts to get_repo_id_and_folder_name()

* adds tests for get_repo_id_and_folder_name()

* adds tests for get_sae_config()

* removes mocking

* fixes test

* removes unused import ([`d451b1d`](https://github.com/decoderesearch/SAELens/commit/d451b1dbad5ebd273bd69bbebfff89c6b947634e))

### Fix

* fix: force new build ([`26fead6`](https://github.com/decoderesearch/SAELens/commit/26fead6ce86e7595d2a78e0a2a9fa5c2fe6961b3))

* fix: add neuronpedia links for gemmascope 32plus ([`1087f19`](https://github.com/decoderesearch/SAELens/commit/1087f1999d04ee281be8cfda9832a6376151d0d1))

### Unknown

* Merge pull request #332 from jbloomAus/pretrained_yaml_gs_32plus

fix: add neuronpedia links for gemmascope 32plus ([`42ba557`](https://github.com/decoderesearch/SAELens/commit/42ba5575f1e786a860f073943daf817e882ba76c))

* Add Curt to citation (#329) ([`24b8560`](https://github.com/decoderesearch/SAELens/commit/24b8560c9272530c0090c6bb945653cacc68b7f5))

## v3.23.4 (2024-10-10)

### Fix

* fix: add-neuronpedia-ids-correct-gemma-2-2b-model-name (#327) ([`6ed1400`](https://github.com/decoderesearch/SAELens/commit/6ed1400709a20e5813324c7cd2c4bfb62a881fe6))

## v3.23.3 (2024-10-08)

### Fix

* fix: properly manage pyproject.toml version (#325) ([`432df87`](https://github.com/decoderesearch/SAELens/commit/432df87d97c5e5b4fd62ba835a01acd4ffd1758a))

## v3.23.2 (2024-10-07)

### Chore

* chore: adds black-jupyter to dependencies (#318)

* adds black-jupyter to dependencies

* formats notebooks ([`ed5d791`](https://github.com/decoderesearch/SAELens/commit/ed5d79148fa161c2e69e959f4ea7a8d9d3a87290))

### Fix

* fix: `hook_sae_acts_post` for Gated models should be post-masking (#322)

* first commit

* formatting ([`5e70edc`](https://github.com/decoderesearch/SAELens/commit/5e70edc0a167d895931cf85a4b068970599128b8))

## v3.23.1 (2024-10-03)

### Chore

* chore: Change print warning messages to warnings.warn messages in activations-store (#314) ([`606f464`](https://github.com/decoderesearch/SAELens/commit/606f4648db6dd5fdee377d5c9e6a5f54a4a848b4))

### Fix

* fix: Correctly load SAE Bench TopK SAEs (#308) ([`4fb5bbe`](https://github.com/decoderesearch/SAELens/commit/4fb5bbe4f066ede1f0bc13bf0146dea2ffd29ea9))

## v3.23.0 (2024-10-01)

### Chore

* chore: deletes print() in unit tests (#306) ([`7d9fe10`](https://github.com/decoderesearch/SAELens/commit/7d9fe10d4173ea90030866bf7621151fdbf7d24c))

### Feature

* feat: allow smaller context size of a tokenized dataset (#310)

* fix: Changing the activations store to handle context sizes smaller than dataset lengths for tokenized datasets.

* fix: Found bug which allowed for negative context lengths. Removed the bug

* Update pytest to test new logic for context size of tokenized dataset

* Reformat code to pass CI tests

* Add warning for when context_size is smaller than the dataset context_size

---------

Co-authored-by: liuman &lt;zhenninghimme@gmail.com&gt; ([`f04c0f9`](https://github.com/decoderesearch/SAELens/commit/f04c0f92df19922f38d41bb9e7dd623ff7818073))

### Fix

* fix: Add entity argument to wandb.init (#309) ([`305e576`](https://github.com/decoderesearch/SAELens/commit/305e576290b1e82412d1c0376e63084271cce3d3))

## v3.22.2 (2024-09-27)

### Fix

* fix: force new build for adding llama-3-8b-it ([`ed23343`](https://github.com/decoderesearch/SAELens/commit/ed2334382c87d6245bb826d92aee5693ced48eb8))

### Unknown

* Merge pull request #307 from jbloomAus/feature/llama-3-8b-it

Feature/llama 3 8b it ([`f786712`](https://github.com/decoderesearch/SAELens/commit/f7867128818ec58922840ff59e919c6a4b22f614))

* corrected entry ([`0415c93`](https://github.com/decoderesearch/SAELens/commit/0415c93584cbc8156154d4e8ace4ec85cd85c34b))

* added support through yaml ([`57e4a52`](https://github.com/decoderesearch/SAELens/commit/57e4a529e311317053458ebe53437c5a931c15f8))

## v3.22.1 (2024-09-26)

### Chore

* chore: delete dashboard_runner.py (#303) ([`df0aba7`](https://github.com/decoderesearch/SAELens/commit/df0aba7e89efa1bcfa049a1053c3e29d0b111258))

### Fix

* fix: fixing canrager SAEs in SAEs table docs (#304) ([`54cfc67`](https://github.com/decoderesearch/SAELens/commit/54cfc67796ccec25e6157a1c66a06d260a63902c))

## v3.22.0 (2024-09-25)

### Feature

* feat: Add value error if both d sae and expansion factor set (#301)

* adds ValueError if both d_sae and expansion_factor set

* renames class

* removes commented out line ([`999ffe8`](https://github.com/decoderesearch/SAELens/commit/999ffe80c263d58232e2a9c03d1223695c08b8ce))

## v3.21.1 (2024-09-23)

### Fix

* fix: log-spaced-checkpoints-instead (#300) ([`cdc64c1`](https://github.com/decoderesearch/SAELens/commit/cdc64c137fd6da5c201c33740d64a2e4514ab6b2))

## v3.21.0 (2024-09-23)

### Feature

* feat: Add experimental Gemma Scope embedding SAEs (#299)

* add experimental embedding gemmascope SAEs

* format and lint ([`bb9ebbc`](https://github.com/decoderesearch/SAELens/commit/bb9ebbc72ed70b2485a581f86fee50645549f048))

### Unknown

* Fix gated forward functions (#295)

* support seqpos slicing

* fix forward functions for gated

* remove seqpos changes

* fix formatting (remove my changes)

* format

---------

Co-authored-by: jbloomAus &lt;jbloomaus@gmail.com&gt; ([`a708220`](https://github.com/decoderesearch/SAELens/commit/a70822074c94c3bafe8502b54bc6e553483d08e3))

## v3.20.5 (2024-09-20)

### Fix

* fix: removing missing layer 11, 16k, l0=79 sae (#293)

Thanks! ([`e20e21f`](https://github.com/decoderesearch/SAELens/commit/e20e21f7942f889daf78d88a59dc23dda7d3f0e8))

## v3.20.4 (2024-09-18)

### Chore

* chore: Update README.md (#292) ([`d44c7c2`](https://github.com/decoderesearch/SAELens/commit/d44c7c21396fbfcf4a4a2c024987c810221c9cf4))

### Fix

* fix: Fix imports from huggingface_hub.utils.errors package (#296)

* Fix imports from huggingface_hub.utils.errors package

* Load huggingface error classes from huggingface_hub.utils ([`9d8ba77`](https://github.com/decoderesearch/SAELens/commit/9d8ba7716650fa86f8abd9af8587aba03f033e63))

## v3.20.3 (2024-09-13)

### Fix

* fix: Improve error message for Gemma Scope non-canonical ID not found (#288)

* Update sae.py as a nicer Gemma Scope error encouraging canonical

* Update sae.py

* Update sae.py

* format

---------

Co-authored-by: jbloomAus &lt;jbloomaus@gmail.com&gt; ([`9d34598`](https://github.com/decoderesearch/SAELens/commit/9d34598385cc8ae023dad7f21f3fdc490a0f981d))

## v3.20.2 (2024-09-13)

### Fix

* fix: Update README.md (#290) ([`1d1ac1e`](https://github.com/decoderesearch/SAELens/commit/1d1ac1e4c811f6062c1c4eb777d790a86957a082))

## v3.20.1 (2024-09-13)

### Fix

* fix: neuronpedia oai v5 sae ids ([`ffec7ed`](https://github.com/decoderesearch/SAELens/commit/ffec7ed2ee015846839c3ba128f48fe7edbe53b6))

### Unknown

* Merge pull request #291 from jbloomAus/fix_np_oai_ids

fix: neuronpedia oai v5 sae ids ([`253191e`](https://github.com/decoderesearch/SAELens/commit/253191ee98e2a16637fe3f70183e81b8bd0b7705))

* fix the ids for att&#34; ([`9e81c1c`](https://github.com/decoderesearch/SAELens/commit/9e81c1c216a599fdc80ac061895457e5eddce8fe))

## v3.20.0 (2024-09-12)

### Feature

* feat: Add SAE Bench SAEs (#285)

* add ignore tokens in evals

* remove accidental hard coding

* fix mse

* extract sae filtering code

* add sae_bench saes

* use from pretrained no processing by default

* use open web text by default

* add estimate of number of SAEs print statements

* add unit tests

* type fix ([`680c52b`](https://github.com/decoderesearch/SAELens/commit/680c52b95abfb039687f5328c52b1b41f8c3e05d))

## v3.19.4 (2024-09-05)

### Fix

* fix: add OAI mid SAEs for neuronpedia ([`a9cb852`](https://github.com/decoderesearch/SAELens/commit/a9cb852ae89256a8912e260e9c1dcaf7eaa8bef4))

* fix: Gemma Scope 9b IT ids for Neuronpedia ([`dcafbff`](https://github.com/decoderesearch/SAELens/commit/dcafbffc15bdb46b77b7277f751cb915833bedf6))

### Unknown

* Merge pull request #282 from jbloomAus/oai_mid_fix

fix: add OAI mid SAEs for neuronpedia ([`643f0c5`](https://github.com/decoderesearch/SAELens/commit/643f0c5cdf0d441a38d4c4279e42828fd6896aae))

* Merge pull request #281 from jbloomAus/fix_np_gemmascope_ids

fix: Gemma Scope 9b IT ids for Neuronpedia ([`e354918`](https://github.com/decoderesearch/SAELens/commit/e354918e24f2e4df2a3a0b8a49833774801484d2))

## v3.19.3 (2024-09-04)

### Fix

* fix: more gemma scope canonical ids + a few canonical ids were off.  (#280)

* fix model name in config for it models

* add 9b non-standard sizes

* fix att 131k canonical that were off

* fix mlp 131k canonical that were off ([`aa3e733`](https://github.com/decoderesearch/SAELens/commit/aa3e733a352052b7b27b48b9617cea99099b4c0a))

## v3.19.2 (2024-09-04)

### Fix

* fix: centre writing weights defaults (#279)

* add model_from_pretrained_kwargs to SAE config

* default to using no processing when training SAEs

* add centre writing weights true as config override for some SAEs

* add warning about from pretrained kwargs

* fix saving of config by trainer

* fix: test ([`7c0d1f7`](https://github.com/decoderesearch/SAELens/commit/7c0d1f70e5169b1209fccf2280ebeb82b5e5917b))

## v3.19.1 (2024-09-04)

### Chore

* chore: Update usage of Neuronpedia explanations export (#267)

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`f100aed`](https://github.com/decoderesearch/SAELens/commit/f100aedfda14f11206b69f5e210dd5d6e31832d4))

### Fix

* fix: reset hooks before saes in tutorial (#278) ([`2c225fd`](https://github.com/decoderesearch/SAELens/commit/2c225fd1d5c35325f075c0580d65101990e50e94))

### Unknown

* updating howpublished url in docs (#270) ([`25d9ba4`](https://github.com/decoderesearch/SAELens/commit/25d9ba4fe5d7b9b347aafac38792b95379b8151c))

## v3.19.0 (2024-09-03)

### Chore

* chore: Cleanup basic tutorial (#271)

* saelens: remove unnecessary html outputsaving, to save some space

* saelens: update top comment on basic tutorial ([`396e66e`](https://github.com/decoderesearch/SAELens/commit/396e66eee1c699decdf71c52a12d65c793b1c994))

* chore: update get neuronpedia quicklist function in logit lens tutorial (#274) ([`5b819b5`](https://github.com/decoderesearch/SAELens/commit/5b819b52b6e3784bb571d39a337d28b57fc3c14e))

* chore: Corrected outdated code to call API (#269)

Co-authored-by: dhuynh95 &lt;daniel.huynh@mithrilsecurity.io&gt; ([`7b19adc`](https://github.com/decoderesearch/SAELens/commit/7b19adcbbc4a7413bc1fdeba1965b61764e54c1b))

* chore: updating mkdocs deps (#268)

* chore: updating mkdocs deps

* adding type: ignore to wandb calls ([`75d142f`](https://github.com/decoderesearch/SAELens/commit/75d142fd457d75bece89a16afeec782073cc2128))

### Feature

* feat: only log ghost grad if you&#39;ve enabled it (#272)

* saelens: improve log output to only include ghost grad logs if you&#39;re using them

* sae: update ghostgrad log tests ([`da05f08`](https://github.com/decoderesearch/SAELens/commit/da05f08c051e3c7c9256ab6b2cebb76f2a81cfbd))

## v3.18.2 (2024-08-25)

### Fix

* fix: gemma scope saes yml. 16k for Gemma 2 9b was missing entries.  (#266)

* add missing saes, 16k was missing for 9b att and mlp

* remove file name not needed ([`86c04ac`](https://github.com/decoderesearch/SAELens/commit/86c04acb7198c45d0fdbe59ea96dacbd88d4011a))

## v3.18.1 (2024-08-23)

### Chore

* chore: adding more metatadata to pyproject.toml for PyPI (#263) ([`5c2d391`](https://github.com/decoderesearch/SAELens/commit/5c2d391686e67516827a89a559a1ff5d56584f41))

### Fix

* fix: modify duplicate neuronpedia ids in config.yml, add test. (#265)

* fix duplicate ids

* fix test that had mistake ([`0555178`](https://github.com/decoderesearch/SAELens/commit/055517806cccc41be1de87495df20445fd7d6b18))

## v3.18.0 (2024-08-22)

### Feature

* feat: updated pretrained yml gemmascope and neuronpedia ids (#264) ([`a3cb00d`](https://github.com/decoderesearch/SAELens/commit/a3cb00dc792a139c89f7311e5d1fa3f5bd9e855f))

## v3.17.1 (2024-08-18)

### Fix

* fix: fix memory crash when batching huge samples (#262) ([`f0bec81`](https://github.com/decoderesearch/SAELens/commit/f0bec8164a34f0ea14bb63ea7917ab54c226aa3d))

## v3.17.0 (2024-08-16)

### Feature

* feat: add end-2-end saes from Braun et al to yaml (#261) ([`1d4eac1`](https://github.com/decoderesearch/SAELens/commit/1d4eac1dfde0bb8056779c0a7266e8455cb7fe4e))

## v3.16.0 (2024-08-15)

### Feature

* feat: make canonical saes for attn (#259) ([`ed2437b`](https://github.com/decoderesearch/SAELens/commit/ed2437bd9c435cbfaef6597a089a93608755c355))

## v3.15.0 (2024-08-14)

### Chore

* chore: updating slack link in docs (#255) ([`5c7595a`](https://github.com/decoderesearch/SAELens/commit/5c7595a8ef145d1dad65552a8e9abfedd11b3063))

### Feature

* feat: support uploading and loading arbitrary huggingface SAEs (#258) ([`5994827`](https://github.com/decoderesearch/SAELens/commit/599482768daf463ab41b9e2df4ddc2e05e5d0a45))

### Unknown

* Remove duplicate link (#256) ([`c40f1c5`](https://github.com/decoderesearch/SAELens/commit/c40f1c583d44aee96b27504a1da1e29b788da6cd))

* Update index.md (#257)

removes comment asking for table creation and links to it ([`1e185b3`](https://github.com/decoderesearch/SAELens/commit/1e185b3a266e0b6e011b0b5430a56463026149a8))

* Merge pull request #244 from jbloomAus/add_pythia_70m_saes

Added pythia-70m SAEs to yaml ([`022f1de`](https://github.com/decoderesearch/SAELens/commit/022f1deeec252d63990375432efde738cc92f3b1))

* Merge branch &#39;main&#39; into add_pythia_70m_saes ([`32901f2`](https://github.com/decoderesearch/SAELens/commit/32901f25f5d3a990661978d2d8f3e3693268b227))

## v3.14.0 (2024-08-05)

### Feature

* feat: GemmaScope SAEs + fix gemma-scope in docs (#254) ([`3da4cee`](https://github.com/decoderesearch/SAELens/commit/3da4ceea61a0c62c2c2fc9a4182d1b5409e91688))

### Unknown

* More complete set of Gemma Scope SAEs (#252)

* commit for posterity

* ignore pt files in home

* add canonical saes

* improve gemma 2 loader

* better error msg on wrong id

* handle config better

* handle hook z weirdness better

* add joseph / curt script

* add gemma scope saes

* format

* make linter happy ([`68de42c`](https://github.com/decoderesearch/SAELens/commit/68de42cb770952afe425725a710df96ab4e92b66))

* Updated dashes ([`7c7a271`](https://github.com/decoderesearch/SAELens/commit/7c7a271ef04c8a1984f765c11ba3774daa0f289c))

* Changed gemma repo to google ([`fa483f0`](https://github.com/decoderesearch/SAELens/commit/fa483f068032af8a9c642e71ccb27e813e9e1052))

* Fixed pretrained_saes.yaml Gemma 2 paths ([`920b77e`](https://github.com/decoderesearch/SAELens/commit/920b77eace6da6796f770c69814fc7e93f23cc39))

* Gemma2 2b saes (#251)

* Added support for Gemma 2

* minor fixes

* format

* remove faulty error raise

---------

Co-authored-by: jbloomAus &lt;jbloomaus@gmail.com&gt; ([`df273c4`](https://github.com/decoderesearch/SAELens/commit/df273c4bbcb66e74bf1864eed11973380393e82a))

## v3.13.1 (2024-07-31)

### Fix

* fix: update automated-interpretability dep to use newly released version (#247)

* fix: update automated-interpretability dep to use newly released version

* fixing / ignore optim typing errors ([`93b2ebe`](https://github.com/decoderesearch/SAELens/commit/93b2ebee8d1a4962faff55c0a522636b35d3f0bb))

### Unknown

* Tutorial 2.0 (#250)

* tutorial 2.0 draft

* minor changes

* Various additions to tutorial

* Added ablation

* better intro text

* improve content further

* fix steering

* fix ablation to be true ablation

* current tutorial

---------

Co-authored-by: curt-tigges &lt;ct@curttigges.com&gt; ([`fe27b7c`](https://github.com/decoderesearch/SAELens/commit/fe27b7c21b4e5452b6ef348d5190ec3c57a19754))

* Fix typo in readme (#249) ([`fe987f1`](https://github.com/decoderesearch/SAELens/commit/fe987f1d1b06a5f0116e390efc87a69f59e04473))

* Merge pull request #242 from jbloomAus/add_openai_gpt2_small_saes

Added OpenAI TopK SAEs to pretrained yaml ([`2c1cbc4`](https://github.com/decoderesearch/SAELens/commit/2c1cbc4d0a6c446bf62ac9f84760e3f041bc021e))

* Added OpenAI TopK SAEs to pretrained yaml ([`7463e9f`](https://github.com/decoderesearch/SAELens/commit/7463e9f3f04453cfb01a6099cb46b8680515c5b6))

* Neuronpedia API key is now in header, not in body (#243) ([`caacef1`](https://github.com/decoderesearch/SAELens/commit/caacef1d5e6f48ec18ead19d2e72be033417ebc9))

* Added pythia-70m SAEs to yaml ([`25fb167`](https://github.com/decoderesearch/SAELens/commit/25fb167d6df4d4fd58a0bbb750d3ff90f985b3b2))

* Merge pull request #237 from jbloomAus/use_error_term_param

Use error term param ([`ac86d10`](https://github.com/decoderesearch/SAELens/commit/ac86d10f1321c5a5a5345c00dc688c2634d35f7f))

* Update pyproject.toml ([`4b032ab`](https://github.com/decoderesearch/SAELens/commit/4b032ab840e8f9e04041b74fd27b856aeda95359))

* More tests for the negative case ([`a0b0f54`](https://github.com/decoderesearch/SAELens/commit/a0b0f547df51e17568f92d15390c2356f05beed5))

* Upped version ([`845d5d7`](https://github.com/decoderesearch/SAELens/commit/845d5d75f3033ce325f32e2d3c4c9421e15f847f))

* Added tests ([`e5ff793`](https://github.com/decoderesearch/SAELens/commit/e5ff793f32c1f3d6644c97127754fbc64ec631b8))

* Fixed toml file ([`8211cac`](https://github.com/decoderesearch/SAELens/commit/8211cac570a7c8baf0dbcc61e6cf72d4635c05a3))

* Ensured that even detatched SAEs are returned to former state ([`90ac661`](https://github.com/decoderesearch/SAELens/commit/90ac66179a3bfec9324161bdd86f4f6245aa3791))

* Added use_error_term functionality to run_with_x functions ([`1531c1f`](https://github.com/decoderesearch/SAELens/commit/1531c1f72d21b8068ad78ae60ec08af9da1d3751))

* Added use_error_term to hooked sae transformer ([`d172e79`](https://github.com/decoderesearch/SAELens/commit/d172e792441bb8c233e50cf5c7af74b8c37b865f))

## v3.13.0 (2024-07-18)

### Feature

* feat: validate that pretokenized dataset tokenizer matches model tokenizer (#215)

Co-authored-by: Joseph Bloom &lt;69127271+jbloomAus@users.noreply.github.com&gt; ([`c73b811`](https://github.com/decoderesearch/SAELens/commit/c73b81147dc9b47c9578fa24e1279bca7fc724af))

### Unknown

* add more bootleg gemma saes (#240)

* add more bootleg gemma saes

* removed unused import ([`22a0841`](https://github.com/decoderesearch/SAELens/commit/22a08416e9759fdefe52eca646cdca23a64d2049))

## v3.12.5 (2024-07-18)

### Fix

* fix: fixing bug with cfg loading for fine-tuning (#241) ([`5a88d2c`](https://github.com/decoderesearch/SAELens/commit/5a88d2c2f3086393a35e2b8cc5d356e161494e9e))

### Unknown

* Update deploy_docs.yml

Removed the Debug Info step that was causing issues. ([`71fd509`](https://github.com/decoderesearch/SAELens/commit/71fd509bf719481b2e89718cca53a39f9a113c80))

## v3.12.4 (2024-07-17)

### Fix

* fix: Trainer eval config will now respect trainer config params (#238)

* Trainer eval config will now respect trainer config params

* Corrected toml version ([`5375505`](https://github.com/decoderesearch/SAELens/commit/5375505f86785c96157719f6540f5e0dba541fe6))

### Unknown

* Neuronpedia Autointerp/Explanation Improvements (#239)

* Neuronpedia autointerp API improvements: new API, new flags for save to disk and test key, fix bug with scoring disabled

* Ignore C901 ([`ba7d218`](https://github.com/decoderesearch/SAELens/commit/ba7d21815c6429e1b92b36ebc030278acdea8c5e))

* Trainer will now fold and log estimated norm scaling factor (#229)

* Trainer will now fold and log estimated norm scaling factor after doing fit

* Updated tutorials to use SAEDashboard

* fix: sae hook location (#235)

* 3.12.2

Automatically generated by python-semantic-release

* fix: sae to method (#236)

* 3.12.3

Automatically generated by python-semantic-release

* Trainer will now fold and log estimated norm scaling factor after doing fit

* Added functionality to load and fold in precomputed scaling factors from the YAML directory

* Fixed toml

---------

Co-authored-by: Joseph Bloom &lt;69127271+jbloomAus@users.noreply.github.com&gt;
Co-authored-by: github-actions &lt;github-actions@github.com&gt; ([`8d38d96`](https://github.com/decoderesearch/SAELens/commit/8d38d96056802a8025c60d0296624878777a9159))

* Update README.md ([`172ad6a`](https://github.com/decoderesearch/SAELens/commit/172ad6a099504acc90c4c3d5c29a3084367f560f))

## v3.12.3 (2024-07-15)

### Fix

* fix: sae to method (#236) ([`4df78ea`](https://github.com/decoderesearch/SAELens/commit/4df78ea6b44affe0ee0b3f033f4d1836a7f4a3e9))

## v3.12.2 (2024-07-15)

### Fix

* fix: sae hook location (#235) ([`94ba11c`](https://github.com/decoderesearch/SAELens/commit/94ba11c13bdf96740e6217d8c87af47237f89ca5))

### Unknown

* Updated tutorials to use SAEDashboard ([`db89dbc`](https://github.com/decoderesearch/SAELens/commit/db89dbc813e5a64a7609165474e3c66e2b537925))

* Merge branch &#39;JoshEngels-Evals&#39; ([`fe66285`](https://github.com/decoderesearch/SAELens/commit/fe66285d75bf7b0617a8d0aedef010e74b972677))

* Removed redundant lines ([`29e3aa2`](https://github.com/decoderesearch/SAELens/commit/29e3aa2b1a5b808dc32c5fc8187f5d7be808c7e3))

* Merge branch &#39;Evals&#39; of https://github.com/JoshEngels/SAELens into JoshEngels-Evals ([`7b84053`](https://github.com/decoderesearch/SAELens/commit/7b84053027f9113ac3cf61946c5acc0367298e05))

* Adding type hint ([`5da6a13`](https://github.com/decoderesearch/SAELens/commit/5da6a13df27678d59e0d233b51dbf8758e190e34))

* Actually doing merge ([`c362e81`](https://github.com/decoderesearch/SAELens/commit/c362e813b56c4cc9c5045a79236f8287d23ae53f))

* Merge remote-tracking branch &#39;upstream/main&#39; into Evals ([`52780c0`](https://github.com/decoderesearch/SAELens/commit/52780c08fa116667f77d22ec3a63a4ead9c47348))

* Making changes in response to comments ([`cf4ebcd`](https://github.com/decoderesearch/SAELens/commit/cf4ebcdfe93d96270da2ed108f37a5c8d9d97c75))

* Updating example commands ([`265687c`](https://github.com/decoderesearch/SAELens/commit/265687c09ba3c6ae090cf5a97e7f70251c0cf66c))

* Fixing test ([`389a159`](https://github.com/decoderesearch/SAELens/commit/389a15924345c17442937e98f45c8d2eb9c92b21))

* Adding script to evals.py ([`f9aa2dd`](https://github.com/decoderesearch/SAELens/commit/f9aa2ddd20c1f8c26b9181e685f04c7638511bc1))

* Moving file ([`4be5011`](https://github.com/decoderesearch/SAELens/commit/4be50115b8b2c43448557ee54ff8f0afe692d111))

* First round of evals ([`2476afb`](https://github.com/decoderesearch/SAELens/commit/2476afbffad41406840ebd5492c04acf90a0e62c))

## v3.12.1 (2024-07-11)

### Fix

* fix: force release of dtype_fix ([`bfe7feb`](https://github.com/decoderesearch/SAELens/commit/bfe7feb10d987f39a9e0d00f5595869a64de2b5b))

### Unknown

* Merge pull request #225 from jbloomAus/dtype_fix

fix: load_from_pretrained should not require a dtype nor default to float32 ([`71d9da8`](https://github.com/decoderesearch/SAELens/commit/71d9da80a0e48a56f8d2394aecb0383a5f2a0cc6))

* TrainingSAE should: 1) respect device override and 2) not default to float32 dtype, and instead default to the SAE&#39;s dtype ([`a4a1c46`](https://github.com/decoderesearch/SAELens/commit/a4a1c469fff7e3b0685ced4c0632808fc3690359))

* load_from_pretrained should not require a dtype nor default to float32 ([`a485dc0`](https://github.com/decoderesearch/SAELens/commit/a485dc00d45bd3a69add64ccdf0cb5697d8b77ad))

* Fix SAE failing to upload to wandb due to artifact name. (#224)

* Fix SAE artifact name.

* format

---------

Co-authored-by: Joseph Bloom &lt;jbloomaus@gmail.com&gt; ([`6ae4849`](https://github.com/decoderesearch/SAELens/commit/6ae4849bb1947b6c83fd438b9dd00a8172f1f4b8))

## v3.12.0 (2024-07-09)

### Feature

* feat: use TransformerLens 2 (#214)

* Updated pyproject.toml to use TL ^2.0, and to use fork of sae-vis that also uses TL ^2.0

* Removed reliance on sae-vis

* Removed neuronpedia tutorial

* Added error handling for view operation

* Corrected formatting ([`526e736`](https://github.com/decoderesearch/SAELens/commit/526e736b937f95333969c33c83d2500dacab43d7))

### Unknown

* Fix/allow device override (#221)

* Forced load_from_pretrained to respect device and dtype params

* Removed test file ([`697dd5f`](https://github.com/decoderesearch/SAELens/commit/697dd5f0911d145d6a7c956e29bbcf28cf9fee38))

* Fixed hooks for single head SAEs (#219)

* included zero-ablation-hook for single-head SAEs

* fixed a typo in single_head_replacement_hook ([`3bb4f73`](https://github.com/decoderesearch/SAELens/commit/3bb4f73933984278bd4fb0446ead630f6edad600))

## v3.11.2 (2024-07-08)

### Fix

* fix: rename encode_fn to encode and encode to encode_standard (#218) ([`8c09ec1`](https://github.com/decoderesearch/SAELens/commit/8c09ec1ff29bf3212a43b6d65cf5c88c5c318994))

## v3.11.1 (2024-07-08)

### Fix

* fix: avoid bfloat16 errors in training gated saes (#217) ([`1e48f86`](https://github.com/decoderesearch/SAELens/commit/1e48f8668537d6b20067cc5862b9805ece5e2a70))

### Unknown

* Update README.md ([`9adba61`](https://github.com/decoderesearch/SAELens/commit/9adba61b03bb90583bea64902bc900091992b0b4))

* Update deploy_docs.yml

Modified this file to install dependencies (using caching for efficiency). ([`e90d5c1`](https://github.com/decoderesearch/SAELens/commit/e90d5c195b02bd450bd7335b83bfb952a58fa29d))

## v3.11.0 (2024-07-04)

### Feature

* feat: make pretrained sae directory docs page (#213)

* make pretrained sae directory docs page

* type issue weirdness

* type issue weirdness ([`b8a99ab`](https://github.com/decoderesearch/SAELens/commit/b8a99ab4dfe8f7790a3b15f41e351fbc3b82f1ab))

## v3.10.0 (2024-07-04)

### Feature

* feat: make activations_store re start the dataset when it runs out (#207)

* make activations_store re start the dataset when it runs out

* remove misleading comments

* allow StopIteration to bubble up where appropriate

* add test to ensure that stopiteration is raised

* formatting

* more formatting

* format tweak so we can re-try ci

* add deps back ([`91f4850`](https://github.com/decoderesearch/SAELens/commit/91f48502c39cd573d5f28aba2f3295c7694112e6))

* feat: allow models to be passed in as overrides (#210) ([`dd95996`](https://github.com/decoderesearch/SAELens/commit/dd95996efaa46c779b85ead9e52a8342869cfc24))

### Fix

* fix: Activation store factor unscaling fold fix (#212)

* add unscaling to evals

* fix act norm unscaling missing

* improved variance explained, still off for that prompt

* format

* why suddenly a typingerror and only in CI? ([`1db84b5`](https://github.com/decoderesearch/SAELens/commit/1db84b5ca4ab82fae9edbe98c1e9a563ed1eb3c9))

## v3.9.2 (2024-07-03)

### Fix

* fix: Gated SAE Note Loading (#211)

* fix: add tests, make pass

* not in ([`b083feb`](https://github.com/decoderesearch/SAELens/commit/b083feb5ffb5b7f45669403786c3c7593aa1d3ba))

### Unknown

* SAETrainingRunner takes optional HFDataset (#206)

* SAETrainingRunner takes optional HFDataset

* more explicit errors when the buffer is too large for the dataset

* format

* add warnings when a new dataset is added

* replace default dataset with empty string

* remove valueerror ([`2c8fb6a`](https://github.com/decoderesearch/SAELens/commit/2c8fb6aeed214ff47dccfe427eb2881aca4e6808))

## v3.9.1 (2024-07-01)

### Fix

* fix: pin typing-extensions version (#205) ([`3f0e4fe`](https://github.com/decoderesearch/SAELens/commit/3f0e4fe9e1a353e8b9563567919734af662ab69d))

## v3.9.0 (2024-07-01)

### Feature

* feat: OpenAI TopK SAEs for residual stream of GPT2 Small (#201)

* streamlit app

* feat:  basic top-k support + oai gpt2small saes

* fix merge mistake ([`06c4302`](https://github.com/decoderesearch/SAELens/commit/06c4302eedaaa4ba95686ab6b9a49fed4652ead7))

### Unknown

* prevent context size mismatch error (#200) ([`76389ac`](https://github.com/decoderesearch/SAELens/commit/76389ac007b77ed639035bdaee2e7587a949a9fc))

* point gpt2 dataset path to apollo-research/monology-pile (#199) ([`d3eb427`](https://github.com/decoderesearch/SAELens/commit/d3eb427c64765fc27950249d299791bfa17b6a73))

## v3.8.0 (2024-06-29)

### Feature

* feat: harmize activation store and pretokenize runner (#181)

* eat: harmize activation store and pretokenize runner

* reverting SAE cfg back to prepend_bos

* adding a benchmark test

* adding another test

* adding list of tokenized datasets to docs

* adding a warning message about lack of pre-tokenization, and linking to SAELens docs

* fixing tests after apollo deleted sae- dataset versions

* Update training_saes.md ([`2e6a3c3`](https://github.com/decoderesearch/SAELens/commit/2e6a3c3b72e0724b24dd8ed3803f3b80a17b77d5))

## v3.7.0 (2024-06-25)

### Feature

* feat: new saes for gemma-2b-it and feature splitting on gpt2-small-layer-8 (#195) ([`5cfe382`](https://github.com/decoderesearch/SAELens/commit/5cfe382d43f028c2e4f4e7cb21a1c19abb5471d0))

## v3.6.0 (2024-06-25)

### Feature

* feat: Support Gated-SAEs (#188)

* Initial draft of encoder

* Second draft of Gated SAE implementation

* Added SFN loss implementation

* Latest modification of SFN loss training setup

* fix missing config use

* dont have special sfn loss

* add hooks and reshape

* sae error term not working, WIP

* make tests  pass

* add benchmark for gated

---------

Co-authored-by: Joseph Bloom &lt;jbloomaus@gmail.com&gt; ([`232c39c`](https://github.com/decoderesearch/SAELens/commit/232c39cea709ae9c4b68b204cf027fbaab385f64))

### Unknown

* fix hook z loader (#194) ([`cb30996`](https://github.com/decoderesearch/SAELens/commit/cb30996cf36c80bbf6f0fd529bd27262bbce13ce))

## v3.5.0 (2024-06-20)

### Feature

* feat: trigger release ([`1a4663b`](https://github.com/decoderesearch/SAELens/commit/1a4663b7eadb42682586697e72192346c66cf430))

### Unknown

*  Performance improvements + using multiple GPUs.  (#189)

* fix: no grads when filling cache

* trainer should put activations on sae device

* hack to allow sae device to be specific gpu when model is on multiple devices

* add some tests (not in CI, which check multiple GPU performance

* make formatter typer happy

* make sure SAE calls move data between devices as needed ([`400474e`](https://github.com/decoderesearch/SAELens/commit/400474eaf758d57ea4090fd08e84cbdd91d55cc4))

## v3.4.1 (2024-06-17)

### Fix

* fix: allow settings trust_remote_code for new huggingface version (#187)

* fix: allow settings trust_remote_code for new huggingface version

* default to True, not none

---------

Co-authored-by: jbloomAus &lt;jbloomaus@gmail.com&gt; ([`33a612d`](https://github.com/decoderesearch/SAELens/commit/33a612d7f694390a5a4596f7e15e0c51657634ba))

## v3.4.0 (2024-06-14)

### Feature

* feat: Adding Mistral SAEs (#178)

Note: normalize_activations is now a string and should be either &#39;none&#39;, &#39;expected_average_only_in&#39; (Anthropic April Update, not yet folded), &#39;constant_norm_rescale&#39; (Anthropic Feb update). 

* Adding code to load mistral saes

* Black formatting

* Removing library changes that allowed forward pass normalization

* feat: support feb update style norm scaling for mistral saes

* Adding code to load mistral saes

* Black formatting

* Removing library changes that allowed forward pass normalization

* Adding code to load mistral saes

* Black formatting

* Removing library changes that allowed forward pass normalization

* feat: support feb update style norm scaling for mistral saes

* remove accidental inclusion

---------
Co-authored-by: jbloomAus &lt;jbloomaus@gmail.com&gt; ([`227d208`](https://github.com/decoderesearch/SAELens/commit/227d2089f6fdadb54b5554056eb7721574608b58))

### Unknown

* Update README.md Slack Link Expired (this one shouldn&#39;t expire) ([`209696a`](https://github.com/decoderesearch/SAELens/commit/209696a4f74007559a650ad5357c4fd923205923))

* add expected perf for pretrained (#179)

Co-authored-by: jbloom-md &lt;joseph@massdynamics.com&gt; ([`10bd9c5`](https://github.com/decoderesearch/SAELens/commit/10bd9c58fd4d731bd453e49943d40f2ac01ff0fc))

* fix progress bar updates (#171) ([`4d92975`](https://github.com/decoderesearch/SAELens/commit/4d92975cc1aa8cd7485e73597fd52e13a0f8e44e))

## v3.3.0 (2024-06-10)

### Feature

* feat: updating docs and standardizing PretokenizeRunner export (#176) ([`03f071b`](https://github.com/decoderesearch/SAELens/commit/03f071b41e77ef07c8f8b892e52969337f5e94aa))

### Unknown

* add tutorial (#175) ([`8c67c23`](https://github.com/decoderesearch/SAELens/commit/8c67c2355211910bc5054ba9bc140e98424fa026))

## v3.2.3 (2024-06-05)

### Fix

* fix: allow tutorial packages for colab install to use latest version (#173)

fix: allow tutorial packages for colab install to use latest version (#173) ([`f73cb73`](https://github.com/decoderesearch/SAELens/commit/f73cb73072e006f6dda0984e05e8accda014a2d8))

### Unknown

* fix pip install in HookedSAETransformer Demo (#172) ([`5d0faed`](https://github.com/decoderesearch/SAELens/commit/5d0faedf868d6e68035527a52ba718807e8ed196))

## v3.2.2 (2024-06-02)

### Fix

* fix: removing truncation in activations store data loading (#62) ([`43c93e2`](https://github.com/decoderesearch/SAELens/commit/43c93e2c3e19e9e9d81b48d3a472d894dac83d65))

## v3.2.1 (2024-06-02)

### Fix

* fix: moving non-essential deps to dev (#121) ([`1a2cde0`](https://github.com/decoderesearch/SAELens/commit/1a2cde04d306061e7765a61e44d77ad1f3f8a1d4))

## v3.2.0 (2024-05-30)

### Feature

* feat: activation norm scaling factor folding (#170)

* feat: add convenience function for folding scaling factor

* keep playing around with benchmark ([`773e308`](https://github.com/decoderesearch/SAELens/commit/773e30898bb0957d4c9bd79343776ff3e225d13c))

## v3.1.1 (2024-05-29)

### Fix

* fix: share config defaulting between hf and local loading (#169) ([`7df479c`](https://github.com/decoderesearch/SAELens/commit/7df479c3a1e4d2ed187090ef65c5059f6fa8bf24))

## v3.1.0 (2024-05-29)

### Feature

* feat: add w_dec_norm folding (#167)

* feat: add w_dec_norm folding

* format ([`f1908a3`](https://github.com/decoderesearch/SAELens/commit/f1908a39b3d78a03288ca721aa18fc5bfbf9b83e))

### Unknown

* Fixed typo in Hooked_SAE_Transformer_Demo.ipynb preventing Open in Colab badge from working (#166)

Minor typo in file name was preventing Hooked_SAE_Transformer_Demo.ipynb &#34;Open in Colab&#34; badge from working. ([`4850b16`](https://github.com/decoderesearch/SAELens/commit/4850b16a17c08ef39a8df74a5f4df5074395474b))

* Fix hook z training reshape bug (#165)

* remove file duplicate

* fix: hook-z evals working, and reshaping mode more explicit ([`0550ae3`](https://github.com/decoderesearch/SAELens/commit/0550ae3defe778e08a050faff5e1345aee6de1a4))

## v3.0.0 (2024-05-28)

### Breaking

* feat: refactor SAE code

BREAKING CHANGE: renamed and re-implemented paths ([`3c67666`](https://github.com/decoderesearch/SAELens/commit/3c6766604f5b2079206e0c073e75a72c67a76f43))

### Unknown

* major: trigger release

BREAKING CHANGE: https://python-semantic-release.readthedocs.io/en/latest/commit-parsing.html#commit-parser-angular

BREAKING CHANGE: ([`fac8533`](https://github.com/decoderesearch/SAELens/commit/fac8533be338dcacbae0045ab0d7a7396c630aa8))

* major: trigger release

BREAKING CHANGE: trigger release (apparently we need a newline) ([`90ed2c2`](https://github.com/decoderesearch/SAELens/commit/90ed2c296fb65b6e1935435690d8cddb007ce04b))

* BREAKING CHANGE: Quality of Life Refactor of SAE Lens adding SAE Analysis with HookedSAETransformer and some other breaking changes. (#162)

* move HookedSAETransformer from TL

* add tests

* move runners one level up

* fix docs name

* trainer clean up

* create training sae, not fully seperate yet

* remove accidentally commited notebook

* commit working code in the middle of refactor, more work to do

* don&#39;t use act layers plural

* make tutorial not use the activation store

* moved this file

* move import of toy model runner

* saes need to store at least enough information to run them

* further refactor and add tests

* finish act store device rebase

* fix config type not caught by test

* partial progress, not yet handling error term for hooked sae transformer

* bring tests in line with trainer doing more work

* revert some of the simplification to preserve various features, ghost grads, noising

* hooked sae transformer is working

* homogenize configs

* re-enable sae compilation

* remove old file that doesn&#39;t belong

* include normalize activations in base sae config

* make sure tutorial works

* don&#39;t forget to update pbar

* rename sparse autoencoder to sae for brevity

* move non-training specific modules out of training

* rename to remove _point

* first steps towards better docs

* final cleanup

* have ci use same test coverage total as make check-ci

* clean up docs a bit

---------

Co-authored-by: ckkissane &lt;67170576+ckkissane@users.noreply.github.com&gt; ([`e4eaccc`](https://github.com/decoderesearch/SAELens/commit/e4eaccc87b277a42d463624656a3548ead0db359))

* Move activation store to cpu (#159)

* add act store device to config

* fix serialisation issue with device

* fix accidental hardcoding of a device

* test activations get moved correctly

* fix issue with test cacher that shared state

* add split store &amp; model test + fix failure

* clarify comment

* formatting fixes ([`eb9489a`](https://github.com/decoderesearch/SAELens/commit/eb9489a2dd11fe4841857309dcc369e98a6b9360))

* Refactor training (#158)

* turn training runner into a class

* make a trainer class

* further refactor

* update runner call

* update docs ([`72179c8`](https://github.com/decoderesearch/SAELens/commit/72179c8336fcdb5e159ddca930af99700362e377))

* Enable autocast for LM activation creation (#157)

* add LM autocasting

* add script to test autocast performance

* format fix

* update autocast demo script ([`cf94845`](https://github.com/decoderesearch/SAELens/commit/cf94845129f0e2d0bbe5135d90797a03611e983c))

* gemma 2b sae resid post 12. fix ghost grad print ([`2a676b2`](https://github.com/decoderesearch/SAELens/commit/2a676b210832e789dbb80f33b2d8f747a7209e0f))

* don&#39;t hardcode hook ([`a10283d`](https://github.com/decoderesearch/SAELens/commit/a10283de5b402cbac9c2afbd6263b9e5798f9e1c))

* add mlp out SAEs to from pretrained ([`ee9291e`](https://github.com/decoderesearch/SAELens/commit/ee9291eae91908c398377b199bb9e3b33a5a2622))

* remove resuming ability, keep resume config but complain if true (#156) ([`64e4dcd`](https://github.com/decoderesearch/SAELens/commit/64e4dcd3fe142cee751a348f9ed581edf2a6e3f0))

* Add notebook to transfer W&amp;B models to HF (#154)

hard to check this works quickly but assuming it does. ([`91239c1`](https://github.com/decoderesearch/SAELens/commit/91239c1c6e0abd06aea3aa7669fc5b56adc6e792))

* Remove sae parallel training, simplify code (#155)

* remove sae parallel training, simplify code
* remove unused import
* remove accidental inclusion of file

(not tagging this as breaking since we&#39;re do a new major release this week and I don&#39;t want to keep bumping the major version) ([`f445fdf`](https://github.com/decoderesearch/SAELens/commit/f445fdfc823cb6be8b1910a28a89c8bd20661be8))

* Update pretrained_saes.yaml ([`37fb150`](https://github.com/decoderesearch/SAELens/commit/37fb15083a5427894b65de9654272e99291ce46a))

* Ansible: update incorrect EC2 quota request link ([`432c7e1`](https://github.com/decoderesearch/SAELens/commit/432c7e1fd7e0ea64fcba5941e36d9740c2c58a07))

* Merge pull request #153 from jbloomAus/ansible_dev

Ansible: dev only mode ([`51d2175`](https://github.com/decoderesearch/SAELens/commit/51d2175d05ce99a83da7b29210e725163a578c1a))

* Ansible: dev only mode ([`027460f`](https://github.com/decoderesearch/SAELens/commit/027460f48819f7953754406f5cc0499a08ed4ebc))

* feature: add gemma-2b bootleg saes (#152) ([`b9b7e32`](https://github.com/decoderesearch/SAELens/commit/b9b7e32562a1c48003671464f0ed5084d3541e97))

## v2.1.3 (2024-05-15)

### Fix

* fix: Fix normalisation (#150)

* fix GPT2 sweep settings to use correct dataset

* add gpt2 small block sweep to check norm

* larger buffer + more evals

* fix activation rescaling so normalisation works

* formatting fixes ([`9ce0fe4`](https://github.com/decoderesearch/SAELens/commit/9ce0fe4747ad31be5570baa7cf31714374c98e10))

### Unknown

* Fix checkpointing of training state that includes a compiled SAE (#143)

* Adds state_dict to L1Scheduler

* investigating test failure

* fix: Fix issues with resumption testing (#144)

* fix always-true comparison in train context testing

* set default warmup steps to zero

* remove unused type attribute from L1Scheduler

* update training tests to use real context builder

* add docstring for build_train_ctx

* 2.1.2

Automatically generated by python-semantic-release

* Adds state_dict to L1Scheduler

* investigating test failure

---------

Co-authored-by: github-actions &lt;github-actions@github.com&gt; ([`2f8c4e1`](https://github.com/decoderesearch/SAELens/commit/2f8c4e17316658b14dd3bc9d1f7e50cea36b0db4))

* fix GPT2 sweep settings to use correct dataset (#147)

* fix GPT2 sweep settings to use correct dataset

* add gpt2 small block sweep to check norm

* larger buffer + more evals

---------

Co-authored-by: Joseph Bloom &lt;69127271+jbloomAus@users.noreply.github.com&gt; ([`448d911`](https://github.com/decoderesearch/SAELens/commit/448d911e803aaa051d70e5f532933f71dcb72be8))

* Pretokenize runner (#148)

* feat: adding a pretokenize runner

* rewriting pretokenization based on feedback ([`f864178`](https://github.com/decoderesearch/SAELens/commit/f8641783e48cc01f7184b1c91ddc39994afd4f4b))

* Fix config files for Ansible ([`ec70cea`](https://github.com/decoderesearch/SAELens/commit/ec70cea88fbad149f45472dae7bfe7be56351b60))

* Pin Ansible config example to a specific version, update docs (#142)

* Pin Ansible config example to a specific version, update docs

* Allow running cache acts or train sae separately. Update README

* Update readme ([`41785ae`](https://github.com/decoderesearch/SAELens/commit/41785ae31dc826ac99a142eca65b05d0e57b5ce1))

## v2.1.2 (2024-05-13)

### Fix

* fix: Fix issues with resumption testing (#144)

* fix always-true comparison in train context testing

* set default warmup steps to zero

* remove unused type attribute from L1Scheduler

* update training tests to use real context builder

* add docstring for build_train_ctx ([`085d04f`](https://github.com/decoderesearch/SAELens/commit/085d04f7e57e3819810b18e12b011adc8c7f2ba1))

## v2.1.1 (2024-05-13)

### Fix

* fix: hardcoded mps device in ckrk attn saes (#141) ([`eba3f4e`](https://github.com/decoderesearch/SAELens/commit/eba3f4e54ad6a02553f0ed2b575b0547df68a200))

### Unknown

* feature: run saelens on AWS with one command (#138)

* Ansible playbook for automating caching activations and training saes

* Add automation

* Fix example config

* Fix bugs with ansible mounting s3

* Reorg, more automation, Ubuntu instead of Amazon Linux

* More automation

* Train SAE automation

* Train SAEs and readme

* fix gitignore

* Fix automation config bugs, clean up paths

* Fix shutdown time, logs ([`13de52a`](https://github.com/decoderesearch/SAELens/commit/13de52a5e12fd275ca8601aa22fd5ec66a5c6e9a))

* Gpt 2 sweep (#140)

* sweep settings for gpt2-small

* get model string right

* fix some comments that don&#39;t apply now

* formatting fix ([`4cb270b`](https://github.com/decoderesearch/SAELens/commit/4cb270b7680585c5758910dfeafa727185ac88b9))

* Remove cuda cache emptying in evals.py (#139) ([`bdef2cf`](https://github.com/decoderesearch/SAELens/commit/bdef2cf0e4ad3e3070f9be1c46a1adf13094eb13))

## v2.1.0 (2024-05-11)

### Chore

* chore: remove use_deterministic_algorithms=True since it causes cuda errors (#137) ([`1a3bedb`](https://github.com/decoderesearch/SAELens/commit/1a3bedbc3192ca919fc0716ce52d06f060ad2550))

### Feature

* feat: Hooked toy model (#134)

* adds initial re-implementation of toy models

* removes instance dimension from toy models

* fixing up minor nits and adding more tests

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`03aa25c`](https://github.com/decoderesearch/SAELens/commit/03aa25c6e8589c1eb9a6b94911e6d77187d6bef7))

## v2.0.0 (2024-05-10)

### Breaking

* feat: rename batch sizes to give informative units (#133)

BREAKING CHANGE: renamed batch sizing config params

* renaming batch sizes to give units

* changes in notebooks

* missed one!

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`cc78e27`](https://github.com/decoderesearch/SAELens/commit/cc78e277ae639f57df389e61899278919c16d993))

### Chore

* chore: tools to make tests more deterministic (#132) ([`2071d09`](https://github.com/decoderesearch/SAELens/commit/2071d096c46b0b532e2d99381b300c3c64071747))

* chore: Make tutorial notebooks work in Google Colab (#120)

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`007141e`](https://github.com/decoderesearch/SAELens/commit/007141e67a447f8dfe8d6797a6fba0fc4fce61bd))

## v1.8.0 (2024-05-09)

### Chore

* chore: closing &#34; in docs (#130) ([`5154d29`](https://github.com/decoderesearch/SAELens/commit/5154d29498a480c4e7ddc9edc9effd30cecbeda7))

### Feature

* feat: Add model_from_pretrained_kwargs as config parameter (#122)

* add model_from_pretrained_kwargs config parameter to allow full control over model used to extract activations from. Update tests to cover new cases

* tweaking test style

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`094b1e8`](https://github.com/decoderesearch/SAELens/commit/094b1e8250c1ae6cd3fc8336e09075d61ce967d1))

## v1.7.0 (2024-05-08)

### Feature

* feat: Add torch compile (#129)

* Surface # of eval batches and # of eval sequences

* fix formatting

* config changes

* add compilation to lm_runner.py

* remove accidental print statement

* formatting fix ([`5c41336`](https://github.com/decoderesearch/SAELens/commit/5c41336853beac6bbe2105fefc55c746e3e2e61f))

* feat: Change eval batch size (#128)

* Surface # of eval batches and # of eval sequences

* fix formatting

* fix print statement accidentally left in ([`758a50b`](https://github.com/decoderesearch/SAELens/commit/758a50b073777028cd0dabcc50049798c2fcd68f))

## v1.6.1 (2024-05-07)

### Fix

* fix: Revert &#34;feat: Add kl eval (#124)&#34; (#127)

This reverts commit c1d9cbe8627f27f4d5384ed4c9438c3ad350d412. ([`1a0619c`](https://github.com/decoderesearch/SAELens/commit/1a0619ccb758a0a8b7130fe163cbfb06bf4bc7cc))

## v1.6.0 (2024-05-07)

### Feature

* feat: Add bf16 autocast (#126)

* add bf16 autocast and gradient scaling

* simplify autocast setup

* remove completed TODO

* add autocast dtype selection (generally keep bf16)

* formatting fix

* remove autocast dtype ([`8e28bfb`](https://github.com/decoderesearch/SAELens/commit/8e28bfb6ddded2e006f38a18ca0603627ed32ae2))

## v1.5.0 (2024-05-07)

### Feature

* feat: Add kl eval (#124)

* add kl divergence to evals.py

* fix linter ([`c1d9cbe`](https://github.com/decoderesearch/SAELens/commit/c1d9cbe8627f27f4d5384ed4c9438c3ad350d412))

### Unknown

* major: How we train saes replication (#123)

* l1 scheduler, clip grad norm

* add provisional ability to normalize activations

* notebook

* change heuristic norm init to constant, report b_e and W_dec norms (fix tests later)

* fix mse calculation

* add benchmark test

* update heuristic init to 0.1

* make tests pass device issue

* continue rebase

* use better args in benchmark

* remove stack in get activations

* broken! improve CA runner

* get cache activation runner working and add some tests

* add training steps to path

* avoid ghost grad tensor casting

* enable download of full dataset if desired

* add benchmark for cache activation runner

* add updated tutorial

* format

---------

Co-authored-by: Johnny Lin &lt;hijohnnylin@gmail.com&gt; ([`5f46329`](https://github.com/decoderesearch/SAELens/commit/5f46329d1df90e374d44729966e57542c435d6cf))

## v1.4.0 (2024-05-05)

### Feature

* feat: Store state to allow resuming a run (#106)

* first pass of saving

* added runner resume code

* added auto detect most recent checkpoint code

* make linter happy (and one small bug)

* blak code formatting

* isort

* help pyright

* black reformatting:

* activations store flake

* pyright typing

* black code formatting

* added test for saving and loading

* bigger training set

* black code

* move to pickle

* use pickle because safetensors doesn&#39;t support all the stuff needed for optimizer and scheduler state

* added resume test

* added wandb_id for resuming

* use wandb id for checkpoint

* moved loaded to device and minor fixes to resuming

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`4d12e7a`](https://github.com/decoderesearch/SAELens/commit/4d12e7a4e42079442922ccad7e22e9aca279b6aa))

### Unknown

* Fix: sparsity norm calculated at incorrect dimension. (#119)

* Fix: sparsity norm calculated at incorrect dimension.

For L1 this does not effect anything as essentially it&#39;s calculating the abs() and average everything. For L2 this is problematic as L2 involves sum and sqrt. Unexpected behaviors occur when x is of shape (batch, sen_length, hidden_dim).

* Added tests.

* Changed sparsity calculation to handle 3d inputs. ([`ce95fb2`](https://github.com/decoderesearch/SAELens/commit/ce95fb200e67fab6f9dc3cd24ac6078c9a4b1050))

## v1.3.0 (2024-05-03)

### Feature

* feat: add activation bins for neuronpedia outputs, and allow customizing quantiles (#113) ([`05d650d`](https://github.com/decoderesearch/SAELens/commit/05d650d8ece48bee64077ac075b18a1efae206d4))

* feat: Update for Neuropedia auto-interp (#112)

* cleanup Neuronpedia autointerp code

* Fix logic bug with OpenAI key

---------

Co-authored-by: Joseph Bloom &lt;69127271+jbloomAus@users.noreply.github.com&gt; ([`033283d`](https://github.com/decoderesearch/SAELens/commit/033283d99447a0949c1241adc2c99ed31342650f))

* feat: SparseAutoencoder.from_pretrained() similar to transformer lens (#111)

* add partial work so David can continue

* feat: adding a SparseAutoencoder.from_pretrained() function

---------

Co-authored-by: jbloomaus &lt;jbloomaus@gmail.com&gt; ([`617d416`](https://github.com/decoderesearch/SAELens/commit/617d416f34101047c6bceb31fdbd325fb9ff7c84))

### Fix

* fix: replace list_files_info with list_repo_tree (#117) ([`676062c`](https://github.com/decoderesearch/SAELens/commit/676062cae4cd72e198e87b14fcae124ec2c534ca))

* fix: Improved activation initialization, fix using argument to pass in API key (#116) ([`7047bcc`](https://github.com/decoderesearch/SAELens/commit/7047bcc6d5d8d15b990605a7c2f68a210db603d0))

## v1.2.0 (2024-04-29)

### Feature

* feat: breaks up SAE.forward() into encode() and decode() (#107)

* breaks up SAE.forward() into encode() and decode()

* cleans up return typing of encode by splitting into a hidden and public function ([`7b4311b`](https://github.com/decoderesearch/SAELens/commit/7b4311bab965775bbb37e5d1f7b27d1379954fa8))

## v1.1.0 (2024-04-29)

### Feature

* feat: API for generating autointerp + scoring for neuronpedia (#108)

* API for generating autointerp for neuronpedia

* Undo pytest vscode setting change

* Fix autointerp import

* Use pypi import for automated-interpretability ([`7c43c4c`](https://github.com/decoderesearch/SAELens/commit/7c43c4caa84aea421ac81ae0e326d9c62bb17bec))

## v1.0.0 (2024-04-27)

### Breaking

* chore: empty commit to bump release

BREAKING CHANGE: v1 release ([`2615a3e`](https://github.com/decoderesearch/SAELens/commit/2615a3ec472db25678971c4a11b804e316daa8a5))

### Chore

* chore: fix outdated lr_scheduler_name in docs (#109)

* chore: fix outdated lr_scheduler_name in docs

* add tutorial hparams ([`7cba332`](https://github.com/decoderesearch/SAELens/commit/7cba332800ff6aa826aaf53b1c86a56afabde6ec))

### Unknown

* BREAKING CHANGE: 1.0.0 release

BREAKING CHANGE: 1.0.0 release ([`c23098f`](https://github.com/decoderesearch/SAELens/commit/c23098f17615cd092d82ee12b2e61edc93dbb1ec))

* Neuronpedia: allow resuming upload (#102) ([`0184671`](https://github.com/decoderesearch/SAELens/commit/0184671bafa2ff53e97e6ff6e157a334df2428b9))

## v0.7.0 (2024-04-24)

### Feature

* feat: make a neuronpedia list with features via api call (#101) ([`23e680d`](https://github.com/decoderesearch/SAELens/commit/23e680d2ae03b4c375651e14feb247d3eb29e516))

### Unknown

* Merge pull request #100 from jbloomAus/np_improvements

Improvements to Neuronpedia Runner ([`5118f7f`](https://github.com/decoderesearch/SAELens/commit/5118f7f7019cb3b33a26f0acc8fca55e2074202b))

* neuronpedia: save run settings to json file to avoid errors when resuming later. automatically skip batch files that already exist ([`4b5412b`](https://github.com/decoderesearch/SAELens/commit/4b5412b4c351156f20b965a4675b5448781dc951))

* skip batch file if it already exists ([`7d0e396`](https://github.com/decoderesearch/SAELens/commit/7d0e3961903fbc559bc6f7e92b497d87b5a34244))

* neuronpedia: include log sparsity threshold in skipped_indexes.json ([`5c967e7`](https://github.com/decoderesearch/SAELens/commit/5c967e7e83e27dd10bb5fbf5ba4a1291af41a16b))

## v0.6.0 (2024-04-21)

### Chore

* chore: setting up precommit to be consistent with CI ([`18e706d`](https://github.com/decoderesearch/SAELens/commit/18e706dad75f3f9bddf388f5f5c32328669749fe))

* chore: enabling pythong 3.12 checks for CI ([`25526ea`](https://github.com/decoderesearch/SAELens/commit/25526ea2f72aeee77daad677cfd3555fe48d9e88))

### Feature

* feat: Added `tanh-relu` activation fn and input noise options  (#77)

* Still need to pip-install from GitHub hufy implementation.

* Added support for `tanh_sae`.

* Added notebook for loading the `tanh_sae`

* tweaking config options to be more declarating / composable

* testing adding noise to SAE forward pass

* updating notebook

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`551e94d`](https://github.com/decoderesearch/SAELens/commit/551e94de83797791e10d9c67e328031e207718c5))

### Unknown

* Update proposal.md ([`6d45b33`](https://github.com/decoderesearch/SAELens/commit/6d45b33423fb308343c0b5bb0a49b12322b8c620))

* Merge pull request #96 from jbloomAus/github-templates

add templates for PR&#39;s / issues ([`241a201`](https://github.com/decoderesearch/SAELens/commit/241a20195d58fbc03f33218458d43e5cbedf1745))

* add templates for PR&#39;s / issues ([`74ff597`](https://github.com/decoderesearch/SAELens/commit/74ff5979e9d64b7af9fc4e0978da37857c6c8dcf))

* Merge pull request #95 from jbloomAus/load-state-dict-not-strict

Make load_state_dict use strict=False ([`4a9e274`](https://github.com/decoderesearch/SAELens/commit/4a9e2748ce34510b92328606fd5351851472eb48))

* fix accidental bug ([`c22fbbd`](https://github.com/decoderesearch/SAELens/commit/c22fbbdebc31c42cc579a1ff6433cfc73a8aeb2b))

* fix load pretrained legacy with state dict change ([`b5e97f8`](https://github.com/decoderesearch/SAELens/commit/b5e97f8b343be5c2bed36914741df9dad96361b7))

* Make load_state_dict use strict=False ([`fdf7fe9`](https://github.com/decoderesearch/SAELens/commit/fdf7fe951bf8275b7b9bee62e7c06b83570f2798))

* Merge pull request #94 from jbloomAus/update-pre-commit

chore: setting up precommit to be consistent with CI ([`6a056b7`](https://github.com/decoderesearch/SAELens/commit/6a056b7b6914f6bf6dfca5eb006f3114d4d61d11))

* Merge pull request #87 from evanhanders/old_to_new

Adds function that converts old .pt pretrained SAEs to new folder format ([`1cb1725`](https://github.com/decoderesearch/SAELens/commit/1cb17251c4a5f9d3e19c1cd4b109b58e7c6f0e7c))

* fixes string vs path typing errors ([`94f1fc1`](https://github.com/decoderesearch/SAELens/commit/94f1fc127f74dbd95ae586ff3ce4d15605403e14))

* removes unused import ([`06406b0`](https://github.com/decoderesearch/SAELens/commit/06406b096f5295aab2235247def704cddd4d3dd4))

* updates formatting for alignment with repo standards. ([`5e1f342`](https://github.com/decoderesearch/SAELens/commit/5e1f3428058d63ffa8e627f322909685ed1fdf59))

* consolidates with SAE class load_legacy function &amp; adds test ([`0f85ded`](https://github.com/decoderesearch/SAELens/commit/0f85dede8437271724f1ec5dc79cc97829dee49b))

* adds old-&gt;new file conversion function ([`fda2b57`](https://github.com/decoderesearch/SAELens/commit/fda2b571bc303545b5714bee3c27d3f4a2e56186))

* Merge pull request #93 from jbloomAus/py-312-ci

chore: enabling python 3.12 checks for CI ([`87be422`](https://github.com/decoderesearch/SAELens/commit/87be42246e9173bacd98530368e2267e8e917912))

## v0.5.1 (2024-04-19)

### Chore

* chore: re-enabling isort in CI (#86) ([`9c44731`](https://github.com/decoderesearch/SAELens/commit/9c44731a9b7718c9f0913136ed9df42dac87c390))

### Fix

* fix: pin pyzmq==26.0.1 temporarily ([`0094021`](https://github.com/decoderesearch/SAELens/commit/00940219754ddb1be6708e54cdd0ac6ed5dc3948))

* fix: typing issue, temporary ([`25cebf1`](https://github.com/decoderesearch/SAELens/commit/25cebf1e5e0630a377a5045c1b3571a5f181853f))

### Unknown

* v0.5.1 ([`0ac218b`](https://github.com/decoderesearch/SAELens/commit/0ac218bf8068b8568310b40a1399f9eb3c8d992e))

* Merge pull request #91 from jbloomAus/decoder-fine-tuning

Decoder fine tuning ([`1fc652c`](https://github.com/decoderesearch/SAELens/commit/1fc652c19e2a34172c1fd520565e9620366f565c))

* par update ([`2bb5975`](https://github.com/decoderesearch/SAELens/commit/2bb5975226807d352f2d3cf6b6dad7aefaf1b662))

* minor changes ([`bc766e4`](https://github.com/decoderesearch/SAELens/commit/bc766e4f7a8d472f647408b8a5cd3c6140d856b7))

* reformat run.ipynb ([`822882c`](https://github.com/decoderesearch/SAELens/commit/822882cac9c05449b7237b7d42ce17297903da2f))

* get decoder fine tuning working ([`11a71e1`](https://github.com/decoderesearch/SAELens/commit/11a71e1b95576ef6dc3dbec7eb1c76ce7ca44dfd))

* Merge pull request #89 from jbloomAus/fix_np

Enhance + Fix Neuronpedia generation / upload ([`38d507c`](https://github.com/decoderesearch/SAELens/commit/38d507c052875cbd78f8fd9dae45a658e47c2b9d))

* format ([`040676d`](https://github.com/decoderesearch/SAELens/commit/040676db6814c1f64171a32344e0bed40528c8f9))

* Fix resuming from batch ([`145a407`](https://github.com/decoderesearch/SAELens/commit/145a407f8d57755301bf56c87efd4e775c59b980))

* Use original repo for sae_vis ([`1a7d636`](https://github.com/decoderesearch/SAELens/commit/1a7d636c95ef508dde8bd100ab6d9f241b0be977))

* Use correct model name for np runner ([`138d5d4`](https://github.com/decoderesearch/SAELens/commit/138d5d445878c0830c6c96a5fbe6b10a1d9644b0))

* Merge main, remove eindex ([`6578436`](https://github.com/decoderesearch/SAELens/commit/6578436891e71a0ef60fb2ed6d6a6b6279d71cbc))

* Fix upload skipped/dead features ([`932f380`](https://github.com/decoderesearch/SAELens/commit/932f380971ce3d431e6592c804d12f6df2b4ec78))

* Use python typer instead of shell script for neuronpedia jobs ([`b611e72`](https://github.com/decoderesearch/SAELens/commit/b611e721dd2620ab5a030cc0f6e37029c30711ca))

* Merge branch &#39;main&#39; into fix_np ([`cc6cb6a`](https://github.com/decoderesearch/SAELens/commit/cc6cb6a96b793e41fb91f4ebbaf3bfa5e7c11b4e))

* convert sparsity to log sparsity if needed ([`8d7d404`](https://github.com/decoderesearch/SAELens/commit/8d7d4040033fb80c5b994cdc662b0f90b8fcc7aa))

* Formatting ([`1e3d53e`](https://github.com/decoderesearch/SAELens/commit/1e3d53ec2b72897bfebb6065f3b530fe65d3a97c))

* Eindex required by sae_vis ([`f769e7a`](https://github.com/decoderesearch/SAELens/commit/f769e7a65ab84d4073852931a86ff3b5076eea3c))

* Upload dead feature stubs ([`9067380`](https://github.com/decoderesearch/SAELens/commit/9067380bf67b89d8b2d235944f696016286f683e))

* Make feature sparsity an argument ([`8230570`](https://github.com/decoderesearch/SAELens/commit/8230570297d68e35cb614a63abf442e4a01174d2))

* Fix buffer&#34; ([`dde2481`](https://github.com/decoderesearch/SAELens/commit/dde248162b70ff4311d4182333b7cce43aed78df))

* Merge branch &#39;main&#39; into fix_np ([`6658392`](https://github.com/decoderesearch/SAELens/commit/66583923cd625bfc1c1ef152bc5f5beaa764b2d6))

* Merge branch &#39;main&#39; into fix_np ([`f8fb3ef`](https://github.com/decoderesearch/SAELens/commit/f8fb3efbde7fc79e6fafe2d9b3324c9f0b2a337d))

* Final fixes ([`e87788d`](https://github.com/decoderesearch/SAELens/commit/e87788d63a9b767e34e497c85a318337ab8aabb8))

* Don&#39;t use buffer, fix anomalies ([`2c9ca64`](https://github.com/decoderesearch/SAELens/commit/2c9ca642b334b7a444544a4640c483229dc04c62))

* Runner is fixed, faster, cleaned up, and now gives whole sequences instead of buffer. ([`3837884`](https://github.com/decoderesearch/SAELens/commit/383788485917cee114fba24e8ded944aefcfb568))

* Merge branch &#39;main&#39; into fix_np ([`3ed30cf`](https://github.com/decoderesearch/SAELens/commit/3ed30cf2b84a2444c8ed030641214f0dbb65898a))

* Use legacy loader, add back histograms, logits. Fix anomaly characters. ([`ebbb622`](https://github.com/decoderesearch/SAELens/commit/ebbb622353bef21c953f844a108ea8d9fe31e9f9))

* Merge branch &#39;main&#39; into fix_np ([`586e088`](https://github.com/decoderesearch/SAELens/commit/586e0881e08a9b013e2d4101878ef054c1f3dd8b))

* Don&#39;t precompute background colors and tick values ([`271dbf0`](https://github.com/decoderesearch/SAELens/commit/271dbf05567b6e6ae4cfc1dab138132872038381))

* FIX: Add back correlated neurons, frac_nonzero ([`d532b82`](https://github.com/decoderesearch/SAELens/commit/d532b828bd77c18b73f495d6b42ca53b5148fd2f))

* Merge pull request #88 from jbloomAus/get_feature_from_neuronpedia

FEAT: Add API for getting Neuronpedia feature ([`1666a68`](https://github.com/decoderesearch/SAELens/commit/1666a68bb7d7ee4837e03d95b203ee371ca9ea9e))

* Add API for getting Neuronpedia feature ([`e78207d`](https://github.com/decoderesearch/SAELens/commit/e78207d086cb3372dc805cbb4c87b694749cd905))

## v0.5.0 (2024-04-17)

### Feature

* feat: Mamba support vs mamba-lens (#79)

* mamba support

* added init

* added optional model kwargs

* Support transformers and mamba

* forgot one model kwargs

* failed opts

* tokens input

* hack to fix tokens, will look into fixing mambalens

* fixed checkpoint

* added sae group

* removed some comments and fixed merge error

* removed unneeded params since that issue is fixed in mambalens now

* Unneded input param

* removed debug checkpoing and eval

* added refs to hookedrootmodule

* feed linter

* added example and fixed loading

* made layer for eval change

* fix linter issues

* adding mamba-lens as optional dep, and fixing typing/linting

* adding a test for loading mamba model

* adding mamba-lens to dev for CI

* updating min mamba-lens version

* updating mamba-lens version

---------

Co-authored-by: David Chanin &lt;chanindav@gmail.com&gt; ([`eea7db4`](https://github.com/decoderesearch/SAELens/commit/eea7db4b99098c33cd862e7e2280a32b630826bd))

### Unknown

* update readme ([`440df7b`](https://github.com/decoderesearch/SAELens/commit/440df7b6c0ef55ba3d116054f81e1ee4a58f9089))

* update readme ([`3694fd2`](https://github.com/decoderesearch/SAELens/commit/3694fd2c4cc7438121e4549636508c45835a5d38))

## v0.4.0 (2024-04-16)

### Feature

* feat: support orthogonal decoder init and no pre-decoder bias ([`ac606a3`](https://github.com/decoderesearch/SAELens/commit/ac606a3b85ac48dd800e434878b3a8bfe1838408))

### Fix

* fix: sae dict bug ([`484163e`](https://github.com/decoderesearch/SAELens/commit/484163ed4c7395694d78f8a0ce1be9570a0ded2a))

* fix: session loader wasn&#39;t working ([`a928d7e`](https://github.com/decoderesearch/SAELens/commit/a928d7e24224cc79eedfd5c050d02d5f22de86e8))

### Unknown

* enable setting adam pars in config ([`1e53ede`](https://github.com/decoderesearch/SAELens/commit/1e53edee5cc4756283e95f824693de3c781ec532))

* fix sae dict loader and format ([`c558849`](https://github.com/decoderesearch/SAELens/commit/c558849bbf310961cd0905eab087572708272774))

* default orthogonal init false ([`a8b0113`](https://github.com/decoderesearch/SAELens/commit/a8b0113140bd2f9b97befccc8f158dace02a4810))

* notebook update ([`feca408`](https://github.com/decoderesearch/SAELens/commit/feca408cf003737cd4eb529ca7fea2f77984f5c6))

## v0.3.0 (2024-04-15)

### Feature

* feat: add basic tutorial for training saes ([`1847280`](https://github.com/decoderesearch/SAELens/commit/18472800481dbe584e5fab8533ac47a1ee39a062))

## v0.2.2 (2024-04-15)

### Fix

* fix: dense batch dim mse norm optional ([`8018bc9`](https://github.com/decoderesearch/SAELens/commit/8018bc939811bdb7e59c999e055c26401af6d0d2))

### Unknown

* format ([`c359c27`](https://github.com/decoderesearch/SAELens/commit/c359c272ae4d5b1e25da5333c4beff99e924532c))

* make dense_batch_mse_normalization optional ([`c41774e`](https://github.com/decoderesearch/SAELens/commit/c41774e5cfaeb195e3320e9e3fc93d60d921337d))

* add warning in run script ([`9a772ca`](https://github.com/decoderesearch/SAELens/commit/9a772ca6da155b5e97bc3109da74457f5addfbfd))

* update sae loading code ([`356a8ef`](https://github.com/decoderesearch/SAELens/commit/356a8efba06e4f453d2f15afe9171b71d780819a))

* add device override to session loader ([`96b1e12`](https://github.com/decoderesearch/SAELens/commit/96b1e120d78f5f05cd94aec7a763bc14849aa1d3))

* update readme ([`5cd5652`](https://github.com/decoderesearch/SAELens/commit/5cd5652a4b19ba985d20c229b6a92d17774bc6b9))

## v0.2.1 (2024-04-13)

### Fix

* fix: neuronpedia quicklist ([`6769466`](https://github.com/decoderesearch/SAELens/commit/676946654c89ea63f6244f7326cc970b9354f4e3))

## v0.2.0 (2024-04-13)

### Chore

* chore: improving CI speed ([`9e3863c`](https://github.com/decoderesearch/SAELens/commit/9e3863c0e473797bd213ada901415834b934cb8c))

* chore: updating README.md with pip install instructions and PyPI badge ([`682db80`](https://github.com/decoderesearch/SAELens/commit/682db803ae6128d6b74cba968c23925d8f5effff))

### Feature

* feat: overhaul saving and loading ([`004e8f6`](https://github.com/decoderesearch/SAELens/commit/004e8f64498a8cca52c9bb485baee8cb934dbfc7))

### Unknown

* Merge pull request #80 from wllgrnt/will-update-tutorial

bugfix - minimum viable updates to tutorial notebook ([`e51016b`](https://github.com/decoderesearch/SAELens/commit/e51016b01f3b0f30c83365c54430908779671d87))

* minimum viable fixes to evaluation notebook ([`b907567`](https://github.com/decoderesearch/SAELens/commit/b907567118ac891e712c5f31a5f0bc02d672008e))

* Merge pull request #76 from jbloomAus/faster-ci

perf: improving CI speed ([`8b00000`](https://github.com/decoderesearch/SAELens/commit/8b000002764b3d2d8cebea2d8fe92e2092b1756e))

* try partial cache restore ([`392f982`](https://github.com/decoderesearch/SAELens/commit/392f982f413d02358d14a9a0702ee63857fd7232))

* Merge branch &#39;main&#39; into faster-ci ([`89e1568`](https://github.com/decoderesearch/SAELens/commit/89e1568d114b49cd10778e902d4342c2c48a8359))

* Merge pull request #78 from jbloomAus/fix-artifact-saving-loading

Fix artifact saving loading ([`8784c74`](https://github.com/decoderesearch/SAELens/commit/8784c74df08eece5d349cab9207ea1d544921c5b))

* remove duplicate code ([`6ed6af5`](https://github.com/decoderesearch/SAELens/commit/6ed6af55c5642629e019feeada1319df3cfd5c7a))

* set device in load from pretrained ([`b4e12cd`](https://github.com/decoderesearch/SAELens/commit/b4e12cd4b35e834402a9b915d4f02082e4eea711))

* fix typing issue which required ignore ([`a5df8b0`](https://github.com/decoderesearch/SAELens/commit/a5df8b00f33b1a6036ecf0517ad28f7fd92cb2fa))

* remove print statement ([`295e0e4`](https://github.com/decoderesearch/SAELens/commit/295e0e46421683a97e9871b7522a7c722e957e01))

* remove load with session option ([`74926e1`](https://github.com/decoderesearch/SAELens/commit/74926e162b47c04d71dbb151defbded6e27293b3))

* fix broken test ([`16935ef`](https://github.com/decoderesearch/SAELens/commit/16935efee3fb13195aa3931f2465b8f82e474cb8))

* avoid tqdm repeating during training ([`1d70af8`](https://github.com/decoderesearch/SAELens/commit/1d70af82278f5afb2406e6a8aa41ade3997f30b4))

* avoid division by 0 ([`2c7c6d8`](https://github.com/decoderesearch/SAELens/commit/2c7c6d857e6820c0a101765182393c591bf83369))

* remove old notebook ([`e1ad1aa`](https://github.com/decoderesearch/SAELens/commit/e1ad1aaeca1558cdc18174c70499f26f33bf26cf))

* use-sae-dict-not-group ([`27f8003`](https://github.com/decoderesearch/SAELens/commit/27f8003a6d655c0f08a2dd947ee662f68660b176))

* formatting ([`827abd0`](https://github.com/decoderesearch/SAELens/commit/827abd08e45aa4d436240442d9d2f843b260b346))

* improve artifact loading storage, tutorial forthcoming ([`604f102`](https://github.com/decoderesearch/SAELens/commit/604f102d54ab1f8981fb33c27addbd9f0f1128dc))

* add safetensors to project ([`0da48b0`](https://github.com/decoderesearch/SAELens/commit/0da48b044357eed17e5afffd3ce541e064185043))

* Merge pull request #71 from weissercn/main

Addressing notebook issues ([`8417505`](https://github.com/decoderesearch/SAELens/commit/84175055ba5876b335cbc0de38bf709d0b11cec1))

* linting ([`1db0b5a`](https://github.com/decoderesearch/SAELens/commit/1db0b5ae7e091822c72bba0488d30fc16bc9a1c6))

* fixed graph name ([`ace4813`](https://github.com/decoderesearch/SAELens/commit/ace481322103737de2e80d688683d0c937ac5558))

* changed key for df_enrichment_scores, so it can be run ([`f0a9d0b`](https://github.com/decoderesearch/SAELens/commit/f0a9d0b30d52a163e0d715b1841a42009e444b64))

* fixed space in notebook 2 ([`2278419`](https://github.com/decoderesearch/SAELens/commit/2278419afb33a016b9a8bcf0759144b66cfe10da))

* fixed space in notebook 2 ([`24a6696`](https://github.com/decoderesearch/SAELens/commit/24a6696c07d7e06ac7f9487209bd4aa6d78412ee))

* fixed space in notebook ([`d2f8c8e`](https://github.com/decoderesearch/SAELens/commit/d2f8c8e28264368358a211a2a502e1638d7d9a25))

* fixed pickle backwards compatibility in tutorial ([`3a97a04`](https://github.com/decoderesearch/SAELens/commit/3a97a04097b9a0f480268661e38904926853cac3))

* Merge pull request #70 from jbloomAus/update-readme-install

chore: updating README.md with pip install instructions and PyPI badge ([`4d7d1e7`](https://github.com/decoderesearch/SAELens/commit/4d7d1e7db5e952c7e9accf19c0ccce466cdcf6cf))

## v0.1.0 (2024-04-06)

### Feature

* feat: release ([`c70b148`](https://github.com/decoderesearch/SAELens/commit/c70b148fd49f880d424adb62a0817e03f2aacb44))

### Fix

* fix: removing paths-ignore from action to avoid blocking releases ([`28ff797`](https://github.com/decoderesearch/SAELens/commit/28ff7971aeeba2d90d544c0b6a6fb7b743780ef4))

* fix: updating saevis version to use pypi ([`dbd96a2`](https://github.com/decoderesearch/SAELens/commit/dbd96a2ef5d10012bfec43347b3ee920e59cdf9c))

### Unknown

* Merge pull request #69 from chanind/remove-ci-ignore

fix: removing paths-ignore from action to avoid blocking releases ([`179cea1`](https://github.com/decoderesearch/SAELens/commit/179cea190e8ae1a54659e325b8700d8d88026180))

* Update README.md ([`1720ce8`](https://github.com/decoderesearch/SAELens/commit/1720ce827f31b7ef769bd85345b9f1b996d9c3a8))

* Merge pull request #68 from chanind/updating-sae-vis

fix: hotfix updating saevis version to use pypi ([`a13cee3`](https://github.com/decoderesearch/SAELens/commit/a13cee3b716624219523294a51b5e3655ad9630c))

## v0.0.0 (2024-04-06)

### Chore

* chore: adding more tests to ActivationsStore + light refactoring ([`cc9899c`](https://github.com/decoderesearch/SAELens/commit/cc9899c7c7ecfa734bdb9260b80878092a0b3d4f))

* chore: running isort to fix imports ([`53853b9`](https://github.com/decoderesearch/SAELens/commit/53853b94c2809fe7145c92b6e6e68035ca5f2fe9))

* chore: setting up pyright type checking and fixing typing errors ([`351995c`](https://github.com/decoderesearch/SAELens/commit/351995c1e0735073dd08a7fb0344cf0991d4a5a2))

* chore: enable full flake8 default rules list ([`19886e2`](https://github.com/decoderesearch/SAELens/commit/19886e28ed8358e787e1dad9b1dcfa5cf3dba7b5))

* chore: using poetry for dependency management ([`465e003`](https://github.com/decoderesearch/SAELens/commit/465e00333b9fae79ce73c277e7e1018e863002ca))

* chore: removing .DS_Store files ([`32f09b6`](https://github.com/decoderesearch/SAELens/commit/32f09b67e68b116ee546da16059b34f8b0db23fa))

### Unknown

* Merge pull request #66 from chanind/pypi

feat: setting up sae_lens package and auto-deploy with semantic-release ([`34633e8`](https://github.com/decoderesearch/SAELens/commit/34633e892624808fe1f98048beb63939e610e3af))

* Merge branch &#39;main&#39; into pypi ([`3ce7f99`](https://github.com/decoderesearch/SAELens/commit/3ce7f99fe7a6be2d87fb3fff484d6915419c0dcb))

* Merge pull request #60 from chanind/improve-config-typing

fixing config typing ([`b8fba4f`](https://github.com/decoderesearch/SAELens/commit/b8fba4fce043a41e3b997fae2d067eafc6264268))

* fixing config typing

switch to using explicit params for ActivationsStore config instead of RunnerConfig base class ([`9be3445`](https://github.com/decoderesearch/SAELens/commit/9be344512f15c24f5106b1e43200ea49b8c33981))

* setting up sae_lens package and auto-deploy with semantic-release ([`ba41f32`](https://github.com/decoderesearch/SAELens/commit/ba41f327364901c40c6613a300e1ceaafe67e8fa))

* Merge pull request #65 from chanind/fix-forgotten-scheduler-opts

passing accidentally overlooked scheduler opts ([`773bc02`](https://github.com/decoderesearch/SAELens/commit/773bc02e6a3b5f2a2c45e156c7f236485cdd79fe))

* passing accidentally overlooked scheduler opts ([`ad089b7`](https://github.com/decoderesearch/SAELens/commit/ad089b7c0402d0cf4d1b8a37c597e9551b93b55e))

* Merge pull request #64 from chanind/lr-decay

adding lr_decay_steps and refactoring get_scheduler ([`c960d99`](https://github.com/decoderesearch/SAELens/commit/c960d99ab9465fc86793c554d3ed810e9eb226ee))

* adding lr_decay_steps and refactoring get_scheduler ([`fd5448c`](https://github.com/decoderesearch/SAELens/commit/fd5448c5a016a8134a881732f6c61cd7a37eab67))

* Merge pull request #53 from hijohnnylin/neuronpedia_runner

Generate and upload Neuronpedia artifacts ([`0b94f84`](https://github.com/decoderesearch/SAELens/commit/0b94f845739884146faead573f484cd1bc6d8737))

* format ([`792c7cb`](https://github.com/decoderesearch/SAELens/commit/792c7cb235faace99acfff2416a29a88363ca245))

* ignore type incorrectness in imported package ([`5fe83a9`](https://github.com/decoderesearch/SAELens/commit/5fe83a9b09238201219b65df6b70ce074fed68eb))

* Safe to_str_tokens, fix memory issues ([`901b888`](https://github.com/decoderesearch/SAELens/commit/901b888c98df7de77626adfbc31e96298585958e))

* Allow starting neuronpedia generation at a specific batch numbe ([`85d8f57`](https://github.com/decoderesearch/SAELens/commit/85d8f578839687159b0c0ba6b1879746a23f3288))

* FIX: Linting &#39;do not use except&#39; ([`ce3d40c`](https://github.com/decoderesearch/SAELens/commit/ce3d40c61ceb1a1e7fd5c598371a3386f62a39d8))

* Fix vocab: Ċ should be line break. Also set left and right buffers ([`205b1c1`](https://github.com/decoderesearch/SAELens/commit/205b1c18fba46ef0b4629846bc4dc224c34bc2f6))

* Merge ([`b159010`](https://github.com/decoderesearch/SAELens/commit/b1590102bceb0d859d00a65fa68925e1a1ce2341))

* Generate and upload Neuronpedia artifacts ([`4540268`](https://github.com/decoderesearch/SAELens/commit/45402681bc4051bdbc160cd018c8c73ed4c7321f))

* Update Neuronpedia Runner ([`885de27`](https://github.com/decoderesearch/SAELens/commit/885de2770279ed4188042985a500c3c393c57ced))

* Generate and upload Neuronpedia artifacts ([`b52e0e2`](https://github.com/decoderesearch/SAELens/commit/b52e0e2c427a4b74bebff5d94961725148c404f0))

* Merge pull request #63 from chanind/remove-eindex

removing unused eindex depencency ([`1ce44d7`](https://github.com/decoderesearch/SAELens/commit/1ce44d7e3a3c51e013a68b0d7d82349da0ff8edf))

* removing unused eindex depencency ([`7cf991b`](https://github.com/decoderesearch/SAELens/commit/7cf991ba534c6d9b5ea8a96cc1c4622183b211f9))

* Merge pull request #58 from canrager/main

Make prepend BOS optional: Default True ([`48a07f9`](https://github.com/decoderesearch/SAELens/commit/48a07f928ec569bba5502af379c789747e15a9e0))

* make tests pass with use_bos flag ([`618d4bb`](https://github.com/decoderesearch/SAELens/commit/618d4bbdbaf8fed344886eb292e2f5423f98fbbc))

* ignore type eror ([`e87198b`](https://github.com/decoderesearch/SAELens/commit/e87198bba4c65a77be2e7c1b072e563c9497c9d0))

* format ([`67dfb46`](https://github.com/decoderesearch/SAELens/commit/67dfb4685ba293db2266b1b4885964e2313104f9))

* Merge branch &#39;main&#39; of https://github.com/jbloomAus/mats_sae_training into main ([`8aadcd3`](https://github.com/decoderesearch/SAELens/commit/8aadcd3171748ecf0ff759c67522d04ac0f3c3a1))

* add prepend bos flag ([`c0b29cc`](https://github.com/decoderesearch/SAELens/commit/c0b29cc5037bfeea88888f2bb90ebd2ecdf2ed05))

* Merge pull request #59 from chanind/fix-docs-deploy

attempting to fix docs deploy ([`cfafbe7`](https://github.com/decoderesearch/SAELens/commit/cfafbe75026104d707c21d82efddd988bd1a3833))

* attempting to fix docs deploy ([`cda8ece`](https://github.com/decoderesearch/SAELens/commit/cda8eceb0a8d356fd4f4b461a2fb473ab0071a1d))

* force docs push ([`3aa179d`](https://github.com/decoderesearch/SAELens/commit/3aa179d350d3602d873ebd5fa585d0a9c7475c79))

* fix attn out on run evals ([`02fa90b`](https://github.com/decoderesearch/SAELens/commit/02fa90be6c70cfc93f13262462d3ec4cc86641b8))

* Merge pull request #57 from chanind/optim-tests

Adding tests to get_scheduler ([`13c8085`](https://github.com/decoderesearch/SAELens/commit/13c8085e1becb654e50fe69435a3f5814f0d2145))

* adding tests to get_scheduler ([`3b7e173`](https://github.com/decoderesearch/SAELens/commit/3b7e17368c7abfac2747f6fa8e3e03650914cfe5))

* Merge pull request #56 from chanind/sae-tests

minor refactoring to SAE and adding tests ([`2c425ca`](https://github.com/decoderesearch/SAELens/commit/2c425cabf7718c16eb62146972f389d2d5ff2a32))

* minor refactoring to SAE and adding tests ([`92a98dd`](https://github.com/decoderesearch/SAELens/commit/92a98ddf8e6eba0b4cd4ac2e2350281f9ed2e2d0))

* Merge pull request #54 from jbloomAus/hook_z_suppourt

notional support, needs more thorough testing ([`277f35b`](https://github.com/decoderesearch/SAELens/commit/277f35b35b2b8f6475b5b8ae9f15356b168e9f50))

* notional support, needs more thorough testing ([`9585022`](https://github.com/decoderesearch/SAELens/commit/9585022366677c66d6cdbedd82d10711d1001fef))

* Merge pull request #55 from chanind/contributing-docs

adding a contribution guide to docs ([`8ac8f05`](https://github.com/decoderesearch/SAELens/commit/8ac8f051c2686169f5143582ace162f7f337af50))

* adding a contribution guide to docs ([`693c5b3`](https://github.com/decoderesearch/SAELens/commit/693c5b335527630dc246ebc55519008f87465913))

* Merge pull request #52 from hijohnnylin/fix_db_runner_assert

FIX: Don&#39;t check wandb assert if not using wandb ([`5c48811`](https://github.com/decoderesearch/SAELens/commit/5c488116a0e5096e9e37d6d714dbd7a3835cb6fe))

* FIX: Don&#39;t check wandb assert if not using wandb ([`1adefda`](https://github.com/decoderesearch/SAELens/commit/1adefda8f5c2f07c468ce63b10ba608faefc0877))

* add docs badge ([`f623ed1`](https://github.com/decoderesearch/SAELens/commit/f623ed1b57f8753af3c995b68443b2459b258b42))

* try to get correct deployment ([`777dd6c`](https://github.com/decoderesearch/SAELens/commit/777dd6cfc57b3a8cd5e1d5056298d253ccb49d9f))

* Merge pull request #51 from jbloomAus/mkdocs

Add Docs to the project. ([`d2ebbd7`](https://github.com/decoderesearch/SAELens/commit/d2ebbd7b8ad1468da97f3e407934b8dd8e9e3f2f))

* mkdocs, test ([`9f14250`](https://github.com/decoderesearch/SAELens/commit/9f142509da4e1a63ffc88a32a692dc5218aad96d))

* code cov ([`2ae6224`](https://github.com/decoderesearch/SAELens/commit/2ae62243172088b309e40b3b4fca0ce43c08f19a))

* Merge pull request #48 from chanind/fix-sae-vis-version

Pin sae_vis to previous working version ([`3f8a30b`](https://github.com/decoderesearch/SAELens/commit/3f8a30bf577efdaae717f1c6b930be35c9ad7883))

* pin sae_vis to previous working version ([`ae0002a`](https://github.com/decoderesearch/SAELens/commit/ae0002a67838ce33474d2697dce20d47356f8abb))

* fix suffix issue ([`209ba13`](https://github.com/decoderesearch/SAELens/commit/209ba1324a775c30a0a1fc2941d0fdb46271ac53))

* don&#39;t ignore changes to .github ([`35fdeec`](https://github.com/decoderesearch/SAELens/commit/35fdeec3d3c1e31c2eb884060e7550a8d5fa9b22))

* add cov report ([`971d497`](https://github.com/decoderesearch/SAELens/commit/971d4979193efe3f30cc3d580df648a413fd16b2))

* Merge pull request #40 from chanind/refactor-train-sae

Refactor train SAE and adding unit tests ([`5aa0b11`](https://github.com/decoderesearch/SAELens/commit/5aa0b1121112024e44dc5a2d02e33e532b741ed9))

* Merge branch &#39;main&#39; into refactor-train-sae ([`0acdcb3`](https://github.com/decoderesearch/SAELens/commit/0acdcb395aaa42e0344191e680a4f521af6d430c))

* Merge pull request #41 from jbloomAus/move_to_sae_vis

Move to sae vis ([`bcb9a52`](https://github.com/decoderesearch/SAELens/commit/bcb9a5207339528d55d5c89640eec0b1a9c449cb))

* flake8 can ignore imports, we&#39;re using isort anyway ([`6b7ae72`](https://github.com/decoderesearch/SAELens/commit/6b7ae72cd324929c7b53d4c1043ae422d8eec81d))

* format ([`af680e2`](https://github.com/decoderesearch/SAELens/commit/af680e28e0978583758d7d584ff663f99482fdce))

* fix mps bug ([`e7b238f`](https://github.com/decoderesearch/SAELens/commit/e7b238fd4813b76c647468949603b90fc37c1d8d))

* wip ([`4c03b3d`](https://github.com/decoderesearch/SAELens/commit/4c03b3d3c4a89275d7b08d62d0c9ae18e0b865db))

* Update README.md ([`d148b6a`](https://github.com/decoderesearch/SAELens/commit/d148b6a2ad77e546b433cf2c3c5f9993f04228ba))

* more tests ([`01978e6`](https://github.com/decoderesearch/SAELens/commit/01978e6dd141c269c403a4e84f5de2fb26af6057))

* more tests ([`7c1cb6b`](https://github.com/decoderesearch/SAELens/commit/7c1cb6b827e1e455e715cf9aa1f6c82e687eaf2e))

* testing that sparsity counts get updated correctly ([`5b5d653`](https://github.com/decoderesearch/SAELens/commit/5b5d6538c90d11fcc040ff05085642066c799518))

* adding some unit tests to _train_step() ([`dbf3f01`](https://github.com/decoderesearch/SAELens/commit/dbf3f01ffb5ad3c2f403c6a81f7eab5c4646100c))

* Merge branch &#39;main&#39; into refactor-train-sae ([`2d5ec98`](https://github.com/decoderesearch/SAELens/commit/2d5ec98164dd4fde0c34c0e966e78b9a3848b842))

* Merge pull request #20 from chanind/activations_store_tests

chore: adding more tests to ActivationsStore + light refactoring ([`69dcf8e`](https://github.com/decoderesearch/SAELens/commit/69dcf8e551415f6a3884a509ab4428818ad35936))

* Merge branch &#39;main&#39; into activations_store_tests ([`4896d0a`](https://github.com/decoderesearch/SAELens/commit/4896d0a4a850551d4e7bc91358adc7b98b7fc705))

* suppourt apollo pretokenized datasets ([`e814054`](https://github.com/decoderesearch/SAELens/commit/e814054a5693361ba51c9aed422b3a8b9d6d0fe6))

* handle saes saved before groups ([`5acd89b`](https://github.com/decoderesearch/SAELens/commit/5acd89b02c02fe43fae5cea9d1dadeff41424069))

* refactoring train_sae_on_language_model.py into smaller functions ([`e75a15d`](https://github.com/decoderesearch/SAELens/commit/e75a15d3acb4b02a435d70b25a67e8103c9196b3))

* typechecker ([`fa6cc49`](https://github.com/decoderesearch/SAELens/commit/fa6cc4902f25843e1f7ae8f6b9841ecd4f074e9b))

* fix geom median bug ([`8d4a080`](https://github.com/decoderesearch/SAELens/commit/8d4a080c404f3fa7c16e95e72d0be3b3a7812d0c))

* remove references to old code ([`861151f`](https://github.com/decoderesearch/SAELens/commit/861151fd04c5fc8963396f655c08818bcff08d1c))

* remove old geom median code ([`05e0aca`](https://github.com/decoderesearch/SAELens/commit/05e0acafc690b7f6e08f8a8c62989afb21b7d1f1))

* Merge pull request #22 from themachinefan/faster_geometric_median

Faster geometric median. ([`341c49a`](https://github.com/decoderesearch/SAELens/commit/341c49ac91b8876b020c9a22c5ea3c0b7ea74b3e))

* makefile check type and types of geometric media ([`736bf83`](https://github.com/decoderesearch/SAELens/commit/736bf83842f2e4be9baeee6ac12731b9b4834fc6))

* formatting ([`0168612`](https://github.com/decoderesearch/SAELens/commit/016861243e11bc1b0f0fe1414bcde6c0a5eec334))

* use device, don&#39;t use cuda if not there ([`20334cb`](https://github.com/decoderesearch/SAELens/commit/20334cb26bee5ddcc2ae6632b18a1f1933ab50f0))

* format ([`ce49658`](https://github.com/decoderesearch/SAELens/commit/ce496583e397a71cec0ae376f9920e981417c0e8))

* faster geometric median. Run geometric_median,py to test. ([`92cad26`](https://github.com/decoderesearch/SAELens/commit/92cad26b4dc0fdd03d73a4a8dc9b1d5844308eb8))

* Merge pull request #21 from schmatz/fix-dashboard-image

Fix broken dashboard image on README ([`eb90cc9`](https://github.com/decoderesearch/SAELens/commit/eb90cc9d835da6febe4a4c5830a134237e3705eb))

* Fix dashboard image ([`6358862`](https://github.com/decoderesearch/SAELens/commit/6358862f1f52961bd444feb1b22a7dde27235021))

* Merge pull request #24 from neelnanda-io/add-post-link

Added link to AF post ([`39f8d3d`](https://github.com/decoderesearch/SAELens/commit/39f8d3d8ff5659c9815f9a1ff3be7bf81370813c))

* Added link to AF post ([`f0da9ea`](https://github.com/decoderesearch/SAELens/commit/f0da9ea8af61239c22de5b5778e9026f834fc929))

*  fix tsea typing ([`449d90f`](https://github.com/decoderesearch/SAELens/commit/449d90ffc54a548432da6aca3e47651bebfbf585))

*  fix incorrect code used to avoid typing issue ([`ed0b0ea`](https://github.com/decoderesearch/SAELens/commit/ed0b0eafdd7424bbcc83c39d400928536bba3378))

* add nltk ([`bc7e276`](https://github.com/decoderesearch/SAELens/commit/bc7e2766109fd775292d8af1226b188bdec8d807))

* ignore various typing issues ([`6972c00`](https://github.com/decoderesearch/SAELens/commit/6972c0016f1ce5a9b20960727fc7778a7655f833))

* add babe package ([`481069e`](https://github.com/decoderesearch/SAELens/commit/481069ef129c37bfec9cd1cd94d43800c45ae969))

* make formatter happy ([`612c7c7`](https://github.com/decoderesearch/SAELens/commit/612c7c71ea5dfecc8f81bea3484976d82fb505ca))

* share scatter so can link ([`9f88dc3`](https://github.com/decoderesearch/SAELens/commit/9f88dc31dc01ce5b10a3772c013d99b9f9d4cf13))

* add_analysis_files_for_post ([`e75323c`](https://github.com/decoderesearch/SAELens/commit/e75323c13ffda589b8c71ed9de5c7c1adb3d6ce7))

* don&#39;t block on isort linting ([`3949a46`](https://github.com/decoderesearch/SAELens/commit/3949a4641c810c74f8ed093e92fabd31d8e2d02c))

* formatting ([`951a320`](https://github.com/decoderesearch/SAELens/commit/951a320fdcb4e01c95bf2bac7a4929676562e323))

* Update README.md ([`b2478c1`](https://github.com/decoderesearch/SAELens/commit/b2478c14d98cbfc2b0c2b0984d251f3c92d05a41))

* Merge pull request #18 from chanind/type-checking

chore: setting up pyright type checking and fixing typing errors ([`bd5fc43`](https://github.com/decoderesearch/SAELens/commit/bd5fc439e56fc1c9e0e6f9dd2613b77f57c763b2))

* Merge branch &#39;main&#39; into type-checking ([`57c4582`](https://github.com/decoderesearch/SAELens/commit/57c4582c38906b9e6d887ceb25901de5734d76c9))

* Merge pull request #17 from Benw8888/sae_group_pr

SAE Group for sweeps PR ([`3e78bce`](https://github.com/decoderesearch/SAELens/commit/3e78bce5c4bccbb9555d7878dc48adf7cfd823cd))

* Merge pull request #1 from chanind/sae_group_pr_isort_fix

chore: running isort to fix imports ([`dd24413`](https://github.com/decoderesearch/SAELens/commit/dd24413749191fab0001f154a225eb991820a12b))

* black format ([`0ffcf21`](https://github.com/decoderesearch/SAELens/commit/0ffcf21bbe73066cad152680255a25b73f98331c))

* fixed expansion factor sweep ([`749b8cf`](https://github.com/decoderesearch/SAELens/commit/749b8cff1a4ccb130a9ff6be698b766ae7642140))

* remove tqdm from data loader, too noisy ([`de3b1a1`](https://github.com/decoderesearch/SAELens/commit/de3b1a1fad3b176b2f547513374f0ff00b784975))

* fix tests ([`b3054b1`](https://github.com/decoderesearch/SAELens/commit/b3054b1e7cc938bee874db95a7ebfd911417a84a))

* don&#39;t calculate geom median unless you need to ([`d31bc31`](https://github.com/decoderesearch/SAELens/commit/d31bc31689c84382044db1a8663df2d352674d7a))

* add to method ([`b3f6dc6`](https://github.com/decoderesearch/SAELens/commit/b3f6dc6882ea052f6fecb2234d8ff4f6212184d7))

* flake8 and black ([`ed8345a`](https://github.com/decoderesearch/SAELens/commit/ed8345ae4ade1445e7182f5c7deeb876203b6524))

* flake8 linter changes ([`8e41e59`](https://github.com/decoderesearch/SAELens/commit/8e41e599d67a7d8eda644321eda8d0481f813f15))

* Merge branch &#39;main&#39; into sae_group_pr ([`082c813`](https://github.com/decoderesearch/SAELens/commit/082c8138045557a592f57f53256d251f76902b4f))

* Delete evaluating.ipynb ([`d3cafa3`](https://github.com/decoderesearch/SAELens/commit/d3cafa3f28029f4d12285a810df29e7de90311c2))

* Delete activation_storing.py ([`fa82992`](https://github.com/decoderesearch/SAELens/commit/fa829924b0b5caab9c7653876a399732277c5d4e))

* Delete lp_sae_training.py ([`0d1e1c9`](https://github.com/decoderesearch/SAELens/commit/0d1e1c9a5f8b5c865f620bd97619cf108bf06796))

* implemented SAE groups ([`66facfe`](https://github.com/decoderesearch/SAELens/commit/66facfef1094f311f00ee6a8abf53f62548802cf))

* implemented sweeping via config list ([`80f61fa`](https://github.com/decoderesearch/SAELens/commit/80f61faac4dfdab27d03cec672641d898441a530))

* progress on implementing multi-sae support ([`2ba2131`](https://github.com/decoderesearch/SAELens/commit/2ba2131553b28af08d969304c2a2b68a8861fd98))

* Merge pull request #16 from chanind/flake-default-rules

chore: enable full flake8 default rules list ([`ad84706`](https://github.com/decoderesearch/SAELens/commit/ad84706cc9d3d202669fa8175af9f181f323cd66))

* Merge pull request #13 from chanind/poetry

chore: using poetry for dependency management ([`496f7b4`](https://github.com/decoderesearch/SAELens/commit/496f7b4fa2d8835cec6673bec1ffa3d1f5fba268))

* Merge pull request #11 from lucyfarnik/fix-caching-shuffle-edge-case

Fixed edge case in activation cache shuffling ([`3727b5d`](https://github.com/decoderesearch/SAELens/commit/3727b5d585efd3932fd49b540d11778c76bef561))

* Fixed edge case in activation cache shuffling ([`18fd4a1`](https://github.com/decoderesearch/SAELens/commit/18fd4a1d43bbc8b7a490779f06e4f3c6983e3ea7))

* Merge pull request #12 from lucyfarnik/add-run-name-to-config

Added run name to config ([`c2e05c4`](https://github.com/decoderesearch/SAELens/commit/c2e05c46b0c7d7159a29aaa243cd33a621437f38))

* Added run name to config ([`ab2aabd`](https://github.com/decoderesearch/SAELens/commit/ab2aabdcd9e293c32168549f9a99c25bf097a969))

* Merge pull request #9 from chanind/rm-ds-store

chore: removing .DS_Store files ([`37771ce`](https://github.com/decoderesearch/SAELens/commit/37771ce9a9bbd3b4bcf2d8749452f2f8e4516855))

* improve readmen ([`f3fe937`](https://github.com/decoderesearch/SAELens/commit/f3fe937303f0eb54e83771d1b307c3f09d1145fd))

* fix_evals_bad_rebase ([`22e415d`](https://github.com/decoderesearch/SAELens/commit/22e415dfc0ab961470fd2c7ed476f4181e2afa44))

* evals changes, incomplete ([`736c40e`](https://github.com/decoderesearch/SAELens/commit/736c40e16cb89cf7d8bd721518df268fb4a35ee7))

* make tutorial independent of artefact and delete old artefact ([`6754e65`](https://github.com/decoderesearch/SAELens/commit/6754e650e032efbc85b0dd11db480c96640bd0b6))

* fix MSE in ghost grad ([`44f7988`](https://github.com/decoderesearch/SAELens/commit/44f7988e5a97bd93daedc3559cc4988caa128974))

* Merge pull request #5 from jbloomAus/clean_up_repo

Add CI/CD, black formatting, pre-commit with flake8 linting. Fix some bugs. ([`01ccb92`](https://github.com/decoderesearch/SAELens/commit/01ccb92c4dbc161a26b22d60b5c9e0fa2d560519))

* clean up run examples ([`9d46bdd`](https://github.com/decoderesearch/SAELens/commit/9d46bdda9ab3aaf8246bb01cb270dadf3e5e06c9))

* move where we save the final artifact ([`f445fac`](https://github.com/decoderesearch/SAELens/commit/f445facde3eb7c2011905501a7644f8ef6cbd6e6))

* fix activations store innefficiency ([`07d38a0`](https://github.com/decoderesearch/SAELens/commit/07d38a0eb5271d86fe2d5add8ae2ea5f7ae8aadc))

* black format and linting ([`479765b`](https://github.com/decoderesearch/SAELens/commit/479765bc9ecc4f04fe76e1f4f447d0d0281e9045))

* dummy file change ([`912a748`](https://github.com/decoderesearch/SAELens/commit/912a748f7b5bff0193a997ee7369c312f073c35f))

* try adding this branch listed specifically ([`7fd0e0c`](https://github.com/decoderesearch/SAELens/commit/7fd0e0c3d3f951ae18b6b101043ba4a36c9933c4))

* yml not yaml ([`9f3f1c8`](https://github.com/decoderesearch/SAELens/commit/9f3f1c87ceed84afefef5bc6d4b519d538bcac91))

* add ci ([`91aca91`](https://github.com/decoderesearch/SAELens/commit/91aca9142459e2a72478d4546ee0fa5a2910c161))

* get units tests working ([`ade2976`](https://github.com/decoderesearch/SAELens/commit/ade29762b4b94e02c3b44a66bedf150e721aec7c))

* make unit tests pass, add make file ([`08b2c92`](https://github.com/decoderesearch/SAELens/commit/08b2c92f7fbfed38ea44312d53945cf1c9471d90))

* add pytest-cov to requirements.txt ([`ce526df`](https://github.com/decoderesearch/SAELens/commit/ce526df64115113ecb68bd7f1a51b6fe11957553))

* seperate research from main repo ([`32b668c`](https://github.com/decoderesearch/SAELens/commit/32b668ce96c8231eaaa93152d2b7d67dacc91dc5))

* remove comma and set default store batch size lower ([`9761b9a`](https://github.com/decoderesearch/SAELens/commit/9761b9ae5f0d4dd51d445ba1229f9b2ebc628e62))

* notebook for Johny ([`39a18f2`](https://github.com/decoderesearch/SAELens/commit/39a18f2f3fc138ba4743976b139071b7830c36a2))

* best practices ghost grads fix ([`f554b16`](https://github.com/decoderesearch/SAELens/commit/f554b161e7b188d25ca9c21bf80629dc1b5b4e35))

* Update README.md

improved the hyperpars ([`2d4caf6`](https://github.com/decoderesearch/SAELens/commit/2d4caf63e55d86967b906915c90a47094631276f))

* dashboard runner ([`a511223`](https://github.com/decoderesearch/SAELens/commit/a511223ca3b5ee87930dc753b3164e00833dc17b))

* readme update ([`c303c55`](https://github.com/decoderesearch/SAELens/commit/c303c554b6599c38a9b78ef2f5e1651267d38fab))

* still hadn&#39;t fixed the issue, now fixed ([`a36ee21`](https://github.com/decoderesearch/SAELens/commit/a36ee21bb351d279952c638442b3874de7756d0c))

* fix mean of loss which broke in last commit ([`b4546db`](https://github.com/decoderesearch/SAELens/commit/b4546dbdcea26d8812131572aa2c15fdfe4b4d28))

* generate dashboards ([`35fa631`](https://github.com/decoderesearch/SAELens/commit/35fa63110f2ad790036a7eef2e4b7d46fd54fa61))

* Merge pull request #3 from jbloomAus/ghost_grads_dev

Ghost grads dev ([`4d150c2`](https://github.com/decoderesearch/SAELens/commit/4d150c255c2637f485875a5709002195b2e51ce0))

* save final log sparsity ([`98e4f1b`](https://github.com/decoderesearch/SAELens/commit/98e4f1bb416b33d49bef1acc676cc3b1e9ed6441))

* start saving log sparsity ([`4d6df6f`](https://github.com/decoderesearch/SAELens/commit/4d6df6f41482e08530806495d22c5cedb1307448))

* get ghost grads working ([`e863ed7`](https://github.com/decoderesearch/SAELens/commit/e863ed70afe1fb1d423262ee976196d2a69cf8b5))

* add notebook/changes for ghost-grad (not working yet) ([`73053c1`](https://github.com/decoderesearch/SAELens/commit/73053c1fe9eed5a1e145f64a1fe11a300201544b))

* idk, probs good ([`0407ad9`](https://github.com/decoderesearch/SAELens/commit/0407ad9b3749ab6baa1bf6dd3040d2e394369836))

* bunch of shit ([`1ec8f97`](https://github.com/decoderesearch/SAELens/commit/1ec8f97330cc605d003757b9c8d6edb8040119bc))

* Merge branch &#39;main&#39; of github.com:jbloomAus/mats_sae_training ([`a22d856`](https://github.com/decoderesearch/SAELens/commit/a22d85643d54e0924e5e4de8573671edf046bca5))

* Merge pull request #2 from slavachalnev/no_reinit

Allow sampling method to be None ([`4c5fed8`](https://github.com/decoderesearch/SAELens/commit/4c5fed8bbff8f13fdc534385caeb5455ff9d8a55))

* Allow sampling method to be None ([`166799d`](https://github.com/decoderesearch/SAELens/commit/166799d0a9d10c01d39fdbf3c7e338bc99cc4d96))

* Reverse engineering the &#34;not only... but&#34; feature ([`74d4fb8`](https://github.com/decoderesearch/SAELens/commit/74d4fb8d7299ee6ace0331a2d9b8cbab2c965bcb))

* research/week_15th_jan/gpt2_small_resid_pre_3.ipynb ([`52a1da7`](https://github.com/decoderesearch/SAELens/commit/52a1da72b25827b4ade2b13c679ac54c17def800))

* add arg for dead neuron calc ([`ffb75fb`](https://github.com/decoderesearch/SAELens/commit/ffb75fb118db527e4633768534b04b5ef5779122))

* notebooks for lucy ([`0319d89`](https://github.com/decoderesearch/SAELens/commit/0319d890d9da994f830b71361d4850b800f6862b))

* add args for b_dec_init ([`82da877`](https://github.com/decoderesearch/SAELens/commit/82da877da7bf273870eb1446d6c9584650876981))

* add geom median as submodule instead ([`4c0d001`](https://github.com/decoderesearch/SAELens/commit/4c0d0014e4a5f0b5661963ce9fd9318c1cdfca78))

* add geom median to req ([`4c8ac9d`](https://github.com/decoderesearch/SAELens/commit/4c8ac9d53585e60647e140d13903ef44e55aa8b6))

* add-geometric-mean-b_dec-init ([`d5853f8`](https://github.com/decoderesearch/SAELens/commit/d5853f8e075c731309cf208a5cd07b0ae0bdfa1e))

* reset feature sparsity calculation ([`4c7f6f2`](https://github.com/decoderesearch/SAELens/commit/4c7f6f2d0960edc365369141671359c91281c600))

* anthropic sampling ([`048d267`](https://github.com/decoderesearch/SAELens/commit/048d267c0f964086e755c3ca245399c68be4d70d))

* get anthropic resampling working ([`ca74543`](https://github.com/decoderesearch/SAELens/commit/ca74543a117f7bc25e9b40b1dd5e4109a2c0121d))

* add ability to finetune existing autoencoder ([`c1208eb`](https://github.com/decoderesearch/SAELens/commit/c1208eb61ebcc1dfbfc428b8b5fa090eb090bbd8))

* run notebook ([`879ad27`](https://github.com/decoderesearch/SAELens/commit/879ad272f541bb5acc05be7b2a042ac9d45479a6))

* switch to batch size independent loss metrics ([`0623d39`](https://github.com/decoderesearch/SAELens/commit/0623d39b323da05f4ae3b67df25841cabf83d200))

* track mean sparsity ([`75f1547`](https://github.com/decoderesearch/SAELens/commit/75f15476400f26fddd2da9562be995e821745691))

* don&#39;t stop early ([`44078a6`](https://github.com/decoderesearch/SAELens/commit/44078a6a7dd10423619ff3a348fd5276f9aad9b2))

* name runs better ([`5041748`](https://github.com/decoderesearch/SAELens/commit/5041748e9166d6e84d017053fe61e60e194cead2))

* improve-eval-metrics-for-attn ([`00d9b65`](https://github.com/decoderesearch/SAELens/commit/00d9b652d09f18c38dbd4c4e2376fcee3c457ac5))

* add hook q ([`b061ee3`](https://github.com/decoderesearch/SAELens/commit/b061ee30e9cf86226e625e5e2e05ea7b4cc4550e))

* add copy suppression notebook ([`1dc893a`](https://github.com/decoderesearch/SAELens/commit/1dc893a17db8a7866a598a4632034c91c139d862))

* fix check in neuron sampling ([`809becd`](https://github.com/decoderesearch/SAELens/commit/809becdbd67b2e23c8be572188f8f098d770871a))

* Merge pull request #1 from jbloomAus/activations_on_disk

Activations on disk ([`e5f198e`](https://github.com/decoderesearch/SAELens/commit/e5f198ea52741dc54e463c55f36409b2b559bf3a))

* merge into main ([`94ed3e6`](https://github.com/decoderesearch/SAELens/commit/94ed3e62636267d5cfe4163dcb37bbd30827e064))

* notebook ([`b5344a3`](https://github.com/decoderesearch/SAELens/commit/b5344a3048706e4b828c80eaccbc5b8b75eeb2ae))

* various research notebooks ([`be63fce`](https://github.com/decoderesearch/SAELens/commit/be63fcea9db2555c1ac9803fc86008487ed97958))

* Added activations caching to run.ipynb ([`054cf6d`](https://github.com/decoderesearch/SAELens/commit/054cf6dc7082465b05bfbfd138566f41f1631471))

* Added activations dir to gitignore ([`c4a31ae`](https://github.com/decoderesearch/SAELens/commit/c4a31ae1e0876d475bf6881c1570e0fbb00fdff9))

* Saving and loading activations from disk ([`309e2de`](https://github.com/decoderesearch/SAELens/commit/309e2de8881e0b9e9f3b6a786501cb4336143890))

* Fixed typo that threw out half of activations ([`5f73918`](https://github.com/decoderesearch/SAELens/commit/5f73918a9447d63dcee9a73c6f9e2e23bec96abe))

* minor speed improvement ([`f7ea316`](https://github.com/decoderesearch/SAELens/commit/f7ea31679222ff03af0048a0730097eccb644de0))

* add notebook with different example runs ([`c0eac0a`](https://github.com/decoderesearch/SAELens/commit/c0eac0a4f3889be932f50cc7485ef0cc236a46a3))

* add ability to train on attn heads ([`18cfaad`](https://github.com/decoderesearch/SAELens/commit/18cfaad66432c827528e28d3969fcc6dbd16391a))

* add gzip for pt artefacts ([`9614a23`](https://github.com/decoderesearch/SAELens/commit/9614a237ef96a79383e1ead8d7769a427279b310))

* add_example_feature_dashboard ([`e90e54d`](https://github.com/decoderesearch/SAELens/commit/e90e54dd2e7cd6e2844710d9b8ba64a64ef25993))

* get_shit_done ([`ce73042`](https://github.com/decoderesearch/SAELens/commit/ce7304265a01ce4e30537f58b148dd069149c474))

* commit_various_things_in_progress ([`3843c39`](https://github.com/decoderesearch/SAELens/commit/3843c3976936e293b5c87b3501d6a7f397183f68))

* add sae visualizer and tutorial ([`6f4030c`](https://github.com/decoderesearch/SAELens/commit/6f4030c5d411f7c2d23518ce247b553b216499e7))

* make it possible to load  sae trained on cuda onto mps ([`3298b75`](https://github.com/decoderesearch/SAELens/commit/3298b75a5ff1c0a660840c6dfa8931a9faf226f7))

* reduce hist freq, don&#39;t cap re-init ([`debcf0f`](https://github.com/decoderesearch/SAELens/commit/debcf0fd62d4d252710d6b2f947efc33ba934ef7))

* add loader import to readme ([`b63f14e`](https://github.com/decoderesearch/SAELens/commit/b63f14e01758a243487ac87bee710298bfef2603))

* Update README.md ([`88f086b`](https://github.com/decoderesearch/SAELens/commit/88f086b664f1c3750dd4b1b3fe0b79df1bfa180f))

* improve-resampling ([`a3072c2`](https://github.com/decoderesearch/SAELens/commit/a3072c26105b1053ece5390da26cdf8605c4a4b7))

* add readme ([`e9b8e56`](https://github.com/decoderesearch/SAELens/commit/e9b8e56aac2ef694e6cab4a6fc24cf343e188ded))

* fixl0_plus_other_stuff ([`2f162f0`](https://github.com/decoderesearch/SAELens/commit/2f162f09be39a9bf56c40d1e461c064e4f2ed834))

* add checkpoints ([`4cacbfc`](https://github.com/decoderesearch/SAELens/commit/4cacbfc2d32a509b8c34ccb940d0a21470c585ca))

* improve_model_saving_loading ([`f6697c6`](https://github.com/decoderesearch/SAELens/commit/f6697c6cfe654bee8b677401e423f2b09e682f73))

* stuff ([`19d278a`](https://github.com/decoderesearch/SAELens/commit/19d278a223bbdc2673616644f4da90492fe7b169))

* Added support for non-tokenized datasets ([`afcc239`](https://github.com/decoderesearch/SAELens/commit/afcc239de1aa91961a14e5734644d2ffaf4b764a))

* notebook_for_keith ([`d06e09b`](https://github.com/decoderesearch/SAELens/commit/d06e09b70bd7fcf2419f9196970025097b7b55ef))

* fix resampling bug ([`2b43980`](https://github.com/decoderesearch/SAELens/commit/2b43980cc2bae402e2016efaaa042f2cb545a02f))

* test pars ([`f601362`](https://github.com/decoderesearch/SAELens/commit/f6013625963ebabdb86063f8db7a5e8339e37873))

* further-lm-improvments ([`63048eb`](https://github.com/decoderesearch/SAELens/commit/63048eb9e5f12a2f631b454f82a17563efcae328))

* get_lm_working_well ([`eba5f79`](https://github.com/decoderesearch/SAELens/commit/eba5f79ff267217a3f69b4dcab4903c98ed56055))

* basic-lm-training-currently-broken ([`7396b8b`](https://github.com/decoderesearch/SAELens/commit/7396b8ba65a579d8aff0987c61ea9d7ac9177380))

* set_up_lm_runner ([`d1095af`](https://github.com/decoderesearch/SAELens/commit/d1095afefb17f87a2a63841fbe6845b46650dde7))

* fix old test, may remove ([`b407aab`](https://github.com/decoderesearch/SAELens/commit/b407aabfcd9d8ff9a8752a92a26701dbc8da04a2))

* happy with hyperpars on benchmark ([`836298a`](https://github.com/decoderesearch/SAELens/commit/836298a897e759e1f99a35c7d8195bcfb580afe3))

* improve metrics ([`f52c7bb`](https://github.com/decoderesearch/SAELens/commit/f52c7bb142e019f9dd6d6f9d73ff3874bf33b529))

* make toy model runner ([`4851dd1`](https://github.com/decoderesearch/SAELens/commit/4851dd1a15ee57d658d41c8673fd6b3fe71a2b45))

* various-changes-toy-model-test ([`a61b75f`](https://github.com/decoderesearch/SAELens/commit/a61b75f058b79262e587a302319a1bb9136c353e))

* Added activation store and activation gathering ([`a85f24d`](https://github.com/decoderesearch/SAELens/commit/a85f24d9389936dc7ad18aaf74d600669294b9cc))

* First successful run on toy models ([`4927145`](https://github.com/decoderesearch/SAELens/commit/4927145a6dfe9026d47c1bea1497667eb5a715fe))

* halfway-to-toy-models ([`feeb411`](https://github.com/decoderesearch/SAELens/commit/feeb411b4526c0627a9a558cfcab91252f90046b))

* Initial commit ([`7a94b0e`](https://github.com/decoderesearch/SAELens/commit/7a94b0ebc34edd24e98df753d100e8a4c238d4f6))
