# OLMoE on WikiText-2 - results

An 860,736-parameter sparse mixture of experts with 64 fine-grained SwiGLU experts and top-8 dropless routing, trained from scratch on WikiText-2 for 2,000 steps (2.05M byte tokens, about 0.2 passes) on NVIDIA GeForce RTX 4070 Laptop GPU. Every token activates exactly 8 experts, so only 20.1% of the parameters run per token. On the official held-out test split the model reaches cross-entropy **1.5460** (perplexity **4.69**, **2.230** bits/byte), versus 5.545 / 256 for a uniform byte predictor.

Every number is in `eval/metrics.json`; every graph is in `eval/graphs/`.

## 1. What was trained

| | |
|---|---|
| Model | `OLMoE` (`olmoe.py`), 2 blocks, d=64 |
| Parameters | 860,736 total; 172,608 active/token (20.1%) |
| Routing | 64 experts, top-8, dropless, no shared experts |
| Attention | 4 heads, RoPE theta 10000, QK-Norm, causal |
| Expert | SwiGLU 64->32->64 |
| Aux losses | 0.01 LB + 0.001 z |
| Optimizer | AdamW, lr 0.003, batch 16 x 64, 2,000 steps |
| Data | WikiText-2, byte-level UTF-8, vocab 256 |
| Train / val / test | 10,285,937 / 541,365 / 1,124,390 bytes |
| Time | 8.8 min main + 6.5 min ablation (NVIDIA GeForce RTX 4070 Laptop GPU) |

The official `train.txt` is split into the first 95% for training and the last 5% for validation; the official `test.txt` is held out until the final evaluation. The tokenizer is byte-level, so no vocabulary is learned and every UTF-8 byte is a token. Wiki markup and `<unk>` markers are literal bytes.

## 2. Data

WikiText-2 official train/test split, byte-level UTF-8, vocabulary 256. The 95% training split is 10,285,937 bytes; the held-out 5% validation split is 541,365 bytes; the official test split is 1,124,390 bytes. The test split is touched once, after checkpoint selection.

## 3. Headline metrics and baselines

All models are scored on the same 32,768 held-out test bytes. That is a fixed random sample of the official test split (1,124,390 bytes total), drawn once with a fixed seed and shared by every model; it is a sample, so small CE differences carry sampling error. The count baselines are byte uniform, unigram, bigram, and trigram models with add-1 smoothing. There are two dense neural baselines with the same attention and embedding stack, seed, data order, optimizer, and learning rate. Both were trained for the same 2,000 steps as the MoE. The active-matched model has hidden size 256 (164,416 parameters, all active, about 4.7% fewer than the MoE's active count because it has no routers); the total-matched model has hidden size 2070 (860,992 parameters, within 0.03% of the MoE's 860,736 total). The MoE has 860,736 total but 172,608 active per token.

| model | counts / parameters | test CE | test PPL | bits/byte | top-1 | top-5 | notes |
|---|---|---|---|---|---|---|---|
| uniform | 0 | 5.5452 | 256.00 | 8.000 | 0.39% | 1.95% | chance |
| unigram | 256 cells | 3.2204 | 25.04 | 4.646 | 19.52% | 45.86% | add-1 |
| bigram | 65,536 cells | 2.3500 | 10.49 | 3.390 | 32.39% | 68.08% | add-1 |
| trigram | 16,908,544 cells | 1.9599 | 7.10 | 2.828 | 43.26% | 76.85% | add-1 |
| dense SwiGLU (active-matched) | 164,416 total | 1.5930 | 4.92 | 2.298 | 53.73% | 82.12% | h=256, same steps |
| dense SwiGLU (total-matched) | 860,992 total | 1.5401 | 4.67 | 2.222 | 54.97% | 82.95% | h=2070, same steps |
| **OLMoE top-8** | **860,736 total / 172,608 active** | **1.5460** | **4.69** | **2.230** | **54.69%** | **82.82%** | this run |

The MoE beats the best count baseline (trigram, CE 1.9599) by 0.4140 nats. The matched-active dense baseline reaches 1.5930, so the MoE is 0.0470 nats better at equal active FFN width. The total-parameter-matched dense baseline reaches 1.5401, 0.0058 nats lower than the MoE; at this sample size the two are essentially tied.

I do not report MMLU, GSM8K, or HellaSwag. A 860,736-parameter byte-level model trained on 10.3 MB of text cannot produce a meaningful score on them. The benchmark that is meaningful at this scale is held-out next-byte prediction against count and dense baselines on exactly the same bytes.

![benchmarks](eval/graphs/g07_benchmarks.png)

## 4. Training

Validation cross-entropy falls from 5.4664 at step 1 to **1.6294** at the best checkpoint (step 2,000); the final held-out test CE is **1.5460**. Training CE is 1.6314 and validation CE is 1.6294 on the fixed evaluation batches. The raw load-balancing loss at the last step is 1.07 (uniform = 1.0) and the raw router z-loss is 3.58.

![training curves](eval/graphs/g01_training_curves.png)

![expert utilization](eval/graphs/g02_expert_utilization.png)

## 5. Routing and specialization

Uniform expert share is 1.56%. The largest expert gets **2.86%** (1.83x uniform); 1 expert falls below a quarter of uniform share. Mean normalized routing entropy is **0.806** (1.0 = uniform over 64, 0.5 = uniform over the chosen 8); mean top-8 mass is 0.527.

![routing entropy](eval/graphs/g03_routing_entropy.png)

![routing heatmap](eval/graphs/g04_routing_heatmap.png)

| layer | max share | min share | dead | CV | norm. entropy | top-8 mass | LB loss |
|---|---|---|---|---|---|---|---|
| layer 1 | 2.86% | 0.03% | 1 | 0.348 | 0.882 | 0.421 | 1.045 |
| layer 2 | 2.73% | 0.68% | 0 | 0.293 | 0.730 | 0.633 | 1.089 |

**Expert specialization by byte category.** Each validation token's top-8 assignments are grouped by the byte it predicts. The table reports the busiest expert per category per layer, its share of that category's assignments, and the lift over that expert's global share. This is descriptive, not a causal claim about what an expert represents.

| category | tokens | share | L1 top expert | L1 share | L1 lift | L2 top expert | L2 share | L2 lift |
|---|---|---|---|---|---|---|---|---|
| newline | 53 | 0.3% | 20 | 12.26% | 4.60x | 15 | 12.26% | 4.50x |
| space | 3,169 | 19.3% | 0 | 4.39% | 3.06x | 6 | 5.76% | 3.06x |
| digit | 270 | 1.6% | 20 | 8.24% | 3.09x | 18 | 8.01% | 4.43x |
| uppercase | 543 | 3.3% | 20 | 11.90% | 4.46x | 33 | 11.88% | 4.91x |
| lowercase | 11,607 | 70.8% | 49 | 3.43% | 1.24x | 26 | 2.93% | 1.36x |
| punctuation | 732 | 4.5% | 20 | 9.34% | 3.50x | 33 | 8.98% | 3.71x |
| other / UTF-8 | 10 | 0.1% | 45 | 7.50% | 3.43x | 3 | 5.00% | 2.34x |

![specialization](eval/graphs/g09_specialization.png)

**Do the two layers route alike?** Two independent random 8-of-64 sets share one expert on average, with a Jaccard overlap of about 0.0667.

The observed overlap is close to the random baseline: the two routers are nearly independent at this scale, so the second layer is not copying the first, but it is also not learning a strongly complementary partition.

| metric | value |
|---|---|
| mean Jaccard | 0.0813 |
| median Jaccard | 0.0667 |
| mean overlap | 1.150 of 8 experts |
| random 8-of-64 expectation | 1.000 overlap, 0.0667 Jaccard |

![layer agreement](eval/graphs/g11_layer_agreement.png)

**Routing width at inference.** On the trained checkpoint, the best inference width is k=8 at test CE 1.5460 (172,608 active parameters); k=1 reaches 1.8028. The trained operating point k=8 is also the best point in this sweep. The sweep spans 0.2568 nats while active parameters grow 5.4x, so routing width does matter at this checkpoint. These points are a diagnostic, not a trained-k ablation: the router and experts were optimized for top-8, so only the k=8 point is in-distribution.

| k | active params | share of total | test CE | PPL | bits/byte | top-1 | top-5 |
|---|---|---|---|---|---|---|---|
| 1 | 86,592 | 10.1% | 1.8028 | 6.07 | 2.601 | 48.21% | 78.83% |
| 2 | 98,880 | 11.5% | 1.6517 | 5.22 | 2.383 | 51.72% | 81.18% |
| 4 | 123,456 | 14.3% | 1.5649 | 4.78 | 2.258 | 54.40% | 82.65% |
| 8 | 172,608 | 20.1% | 1.5460 | 4.69 | 2.230 | 54.69% | 82.82% |
| 16 | 270,912 | 31.5% | 1.5577 | 4.75 | 2.247 | 54.36% | 82.65% |
| 32 | 467,520 | 54.3% | 1.5780 | 4.85 | 2.277 | 53.75% | 82.57% |

![k sweep](eval/graphs/g12_k_sweep.png)

**Is the router doing anything?** Shuffling the learned routing decisions across tokens raises test CE by 1.7038 nats, so the assignment is token-specific. Replacing the learned top-8 with a random top-8 raises test CE from 1.5460 to 2.6608 with router weights (+1.1148 nats) and to 3.3036 with uniform weights (+1.7577 nats). The router-weight variant also changes the total gate mass, so the uniform-weight variant is the cleaner test of expert choice. This is an inference-time control, not a model trained with random routing.

| routing at inference | test CE | PPL | top-1 | top-5 |
|---|---|---|---|---|
| learned top-8 | 1.5460 | 4.69 | 54.69% | 82.82% |
| shuffled top-8 across tokens | 3.2498 | 25.78 | 20.24% | 50.90% |
| random top-8, router weights | 2.6608 | 14.31 | 28.59% | 62.70% |
| random top-8, uniform weights | 3.3036 | 27.21 | 19.05% | 50.11% |

## 6. Does the load-balancing loss matter?

At step 500, with LB the model reaches validation CE 2.0010 and a maximum share of 4.37% (2.80x uniform). Without LB it reaches CE 1.9962 and a maximum share of 12.35% (7.91x), with 80 dead experts versus 4.

![aux ablation](eval/graphs/g05_aux_ablation.png)

## 7. Parameter budget

Only 20.1% of parameters run per token. The expert bank is 91.4% of total parameters; at k=8 one eighth of it runs.

![parameter budget](eval/graphs/g06_parameter_budget.png)

| component | parameters | share | active/token |
|---|---:|---:|---:|
| expert bank | 786,432 | 91.4% | 98,304 |
| attention | 33,024 | 3.84% | 33,024 |
| router | 8,192 | 0.95% | 8,192 |
| embed + head | 32,768 | 3.81% | 32,768 |
| norms | 320 | 0.04% | 320 |
| **total** | **860,736** | **100%** | **172,608** |

## 8. Calibration, error analysis, failure modes

The MoE's expected calibration error is **0.0056** (MCE 0.0224, Brier 0.1507); the active-matched dense baseline's ECE is **0.0101** and the total-matched baseline's is **0.0063**. Softmax confidence is not a calibrated probability of correctness at this scale.

| model | test CE | top-1 | top-5 | ECE | MCE | Brier (top-1) |
|---|---|---|---|---|---|---|
| OLMoE top-8 | 1.5460 | 54.69% | 82.82% | 0.0056 | 0.0224 | 0.1507 |
| dense active | 1.5930 | 53.73% | 82.12% | 0.0101 | 0.0382 | 0.1543 |
| dense total | 1.5401 | 54.97% | 82.95% | 0.0063 | 0.0511 | 0.1510 |

All 15 equal-width confidence bins are populated, so the reliability curve has 15 points.

![calibration](eval/graphs/g10_calibration.png)

Test error by target byte category (both dense baselines are shown for comparison):

| target category | test bytes | share | MoE CE | MoE PPL | MoE bits/byte | MoE top-1 | dense active CE | dense total CE |
|---|---|---|---|---|---|---|---|---|
| newline | 125 | 0.4% | 1.257 | 3.51 | 1.813 | 71.20% | 1.567 | 1.498 |
| space | 6,396 | 19.5% | 0.337 | 1.40 | 0.486 | 92.18% | 0.371 | 0.374 |
| digit | 573 | 1.7% | 2.883 | 17.87 | 4.159 | 27.40% | 2.891 | 2.744 |
| uppercase | 887 | 2.7% | 4.446 | 85.30 | 6.415 | 1.80% | 4.402 | 4.363 |
| lowercase | 22,772 | 69.5% | 1.685 | 5.39 | 2.431 | 47.73% | 1.746 | 1.675 |
| punctuation | 1,943 | 5.9% | 2.165 | 8.71 | 3.123 | 44.26% | 2.125 | 2.129 |
| other / UTF-8 | 72 | 0.2% | 2.368 | 10.68 | 3.416 | 48.61% | 2.482 | 2.367 |

![category CE](eval/graphs/g08_category_ce.png)

| failure mode | evidence from this run | what it means |
|---|---|---|
| Rare byte classes | uppercase: CE 4.446 on 887 bytes (2.7% of test); best category is space at 0.337; dense 4.402 | The model is weakest where the training signal is thin. Byte-level tokenization spreads 256 symbols over the corpus, so rare UTF-8 and control bytes receive few updates. |
| Miscalibration | ECE 0.006, MCE 0.022, Brier 0.151 | Softmax confidence is not a calibrated probability of correctness. Use cross-entropy or top-k accuracy for model comparison, not raw confidence. |
| Router load imbalance | busiest expert 2.86% of assignments (1.83x uniform); 1 expert falls below a quarter of uniform | The LB loss keeps the router usable but does not make it uniform. A few experts do more work; at larger scale this is a capacity and throughput issue. |
| Layer redundancy | mean top-8 Jaccard 0.081 (random 0.067); mean overlap 1.15 of 8 | The two routers are close to independent at this checkpoint: the second layer is not copying the first, but it is also not learning a strongly complementary partition. |
| Naive MoE is slow | forward 36.2 ms vs 2.3 ms dense (15.73x); 28286 vs 444995 tokens/s | The implementation loops over 64 experts in Python. It is correctness-first, not an optimized grouped-GEMM kernel; the wall-clock is not a claim about MoE efficiency. |
| Sample quality | qualitative only; see section 10 | At this scale and context length, samples are not a language-quality claim. They verify that the tokenizer, router, experts, and LM head are wired correctly. |
| Single dataset, single seed | WikiText-2 only; one main seed; one short LB ablation | No variance bars, no downstream tasks, no scaling claim. The benchmarks are small-scale sanity checks. |

## 9. Throughput

The MoE implementation loops over the 64 experts in Python, so it is correctness-first, not an optimized grouped-GEMM kernel. Forward latency is the median of 20 iterations after 5 warmups on a fixed 1,024-byte batch; training ms/step is the median of the last 100 steps. The MoE forward pass is 15.73x the active-matched dense latency. The total-matched dense model measures 2.40 ms. At this tiny batch the GPU is not saturated, so this is not a compute-bound FLOP measurement.

| metric | OLMoE top-8 | dense active-matched | dense total-matched | MoE / dense-active |
|---|---|---|---|---|
| forward median | 36.20 ms | 2.30 ms | 2.40 ms | 15.73x |
| forward tokens/s | 28286 | 444995 | 426800 | 0.06x |
| training ms/step | 282.8 | 7.2 | 7.3 | 39.30x |
| total params | 860,736 | 164,416 | 860,992 | 5.24x |
| active params | 172,608 | 164,416 | 860,992 | 1.05x |

## 10. Samples

Best-validation checkpoint, four decoding settings:

**greedy (T = 0)**

```text
The the season of the season of the season of the season of the season of the season of the season of the season of the season of the season of the season of the season of the season of the season of the
```

**T = 0.5**

```text
The played to the with the 1989 . 
 
 = = = South = = 
 
 After the contation of the <unk> . 
 
 = = = = = = = 
 
 At the top compani for the been a deciling and the concember the is clean star . The con
```

**T = 0.8**

```text
The one put Corries promoten for the where the polt , brigate season seasica and the Tulla , its aid . 
 
 = = = = Notalled = = = 
 
 
 = 18 = Centaintion = = = = = 
 
 Fience 's System 's bealing stan m
```

**T = 1.0**

```text
Thel <unk> . 
 FAAFen the Midgatenber many ( 46 km ) is fallard Josan of Mucaadentiation commented from baul season . 
 The final incable descript closied in The "" Conductive "" a quare jecally "" scsed
```

Byte-level samples from a sub-million-parameter model are not fluent. They show that the tokenizer, router, experts, and LM head are wired correctly; they are not a language-model quality claim.

## 11. Checks

9/9 implementation checks passed:

- **PASS** truncated-normal init: std 0.0197, max 0.0600
- **PASS** RMSNorm: max |RMS-1| = 2.38e-07
- **PASS** RoPE: max norm diff = 4.77e-07
- **PASS** causal attention: max diff = 2.86e-06
- **PASS** load-balancing loss: manual 1.072154 vs module 1.072155
- **PASS** router z-loss: manual 3.486468 vs module 3.486467
- **PASS** top-k weights: max top-8 mass 0.9417
- **PASS** dropless routing: 8,192 assignments for 1,024 tokens
- **PASS** parameter count: 860,736 == 860,736

## 12. Where everything is

```text
eval/metrics.json          all numbers (source of truth)
eval/graphs/g01..g12.png   twelve figures
checkpoints/olmoe_final.pt best-validation state_dict (main run)
checkpoints/olmoe_noaux.pt final state_dict (no-LB ablation)
checkpoints/dense_baseline.pt matched-active dense baseline
checkpoints/dense_total.pt matched-total dense baseline
make_results.py            train + evaluate + plot
make_report.py             metrics.json -> RESULTS.html / RESULTS.md
results_template.html      HTML template
```

## 13. What I do not claim

- Not a reproduction of OLMoE-1B-7B: this is about 1/8,000th the parameter count, byte-level, and trained on 10.8 MB of text instead of 5T tokens.
- No downstream benchmarks, instruction tuning, or broad generalization. The test split is WikiText-2 only, and the model is tiny.
- The specialization analysis is descriptive: it groups assignments by byte category and reports concentration; it does not prove that an expert learned a linguistic concept.
- The throughput number is a naive PyTorch implementation on one device, not an optimized MoE kernel and not a FLOPs claim.
- The count and dense baselines are small-scale sanity checks; they do not establish that MoE is better or worse in general.
- The no-LB ablation is one seed at 500 steps. It shows the mechanism, not a scaling law.
- The main comparison and both dense baselines are a single seed. There are no error bars or significance tests, so small differences should not be over-read.
- There is no router z-loss ablation and no trained-k ablation. The k sweep evaluates one trained checkpoint at different inference widths; it is not a set of models trained with different k.
- No FLOP measurement. The comparison uses stored and active parameter counts plus wall-clock latency, not hardware-counter FLOPs.
- Byte-level tokenization means these perplexities are not comparable to word-level or BPE-level numbers in the OLMoE paper.
- QK-Norm is applied to the full q/k projection before the head split, not per head as in the paper. At this width the difference is small, but it is a deviation from the reference implementation.
- No shared experts, no token dropping, no capacity factor, no FP8/BF16, no distributed training. The implementation keeps the routing structure, not the systems stack.

### Gap analysis

The list above is about claims; this table is about coverage. It separates what this run actually measures from what a full study would need, so the missing pieces are explicit rather than implied.

| gap | why it matters | what a full study would add |
| --- | --- | --- |
| Downstream tasks | Next-byte cross-entropy says nothing about instruction following, reasoning, or generation quality. | Fine-tune and evaluate on GLUE/SQuAD or a small generation benchmark; report task metrics with confidence intervals. |
| Seeds and error bars | One seed per model; a small CE difference could be run-to-run noise. | Train 3-5 seeds, report mean +/- std, and run a paired bootstrap over test batches. |
| Test-set coverage | Metrics use a 32,768-byte sample of the 1.12 MB official test split, not the full split, and there is no confidence interval. | Evaluate the full test split and report bootstrap confidence intervals for CE, top-1, and top-5. |
| Hyperparameters | One constant learning rate, batch size, and schedule; no LR or batch-size sweep. | Sweep learning rate and batch size at a fixed token budget, add warmup/decay, and report the best and median runs. |
| Architecture ablations | One E=64, k=8, no-shared-expert configuration; QK-Norm is applied to the full projection. The inference k-sweep is off-distribution, not a trained-k ablation. | Train k in {2,4,8,16}, E in {8,32,64}, shared vs. non-shared experts, and per-head vs. whole-projection QK-Norm at a fixed token budget. |
| Count-model depth | Only 0-3 gram baselines. A 4/5-gram or Kneser-Ney model can be stronger and is cheap on a 10 MB corpus. | Add 4/5-gram and Kneser-Ney baselines scored on the same test bytes. |
| Router z-loss | The 0.001 weight is inherited from the paper, not tested here. | Sweep the z-loss weight and measure router logit scale, stability, and CE. |
| Compute accounting | No FLOP count. Throughput is a naive Python expert loop, not an optimized kernel. | Add a FLOP counter or profiler and compare with grouped-GEMM / optimized MoE kernels. |
| Tokenizer and corpus | Byte-level, 10.8 MB WikiText-2. These perplexities are not comparable to word-level or BPE numbers. | Repeat with BPE on WikiText-103 or C4; report bits/byte and word-level PPL. |
| Context and scale | 64-byte context and 0.86M total parameters; there is no scaling curve. | Train at longer context and 2-3 model sizes; fit and report a scaling trend. |
| Routing causality | Specialization is descriptive. The random-routing control is a sanity check, not a causal intervention. | Ablate individual experts and intervene on routes, then measure the CE delta. |
| Calibration | ECE/MCE/Brier only; no temperature scaling and no per-category reliability diagram. | Fit temperature on validation and report post-hoc ECE plus per-category reliability. |
| Data quality | No deduplication or benchmark-contamination check. | Run near-duplicate detection and overlap analysis against the evaluation sets. |

## 14. Interview version

I implemented OLMoE's sparse MoE block in about 100 lines: 64 fine-grained SwiGLU experts per layer, top-8 dropless token-choice routing, QK-Norm, RoPE, and the paper's 0.01 load-balancing plus 0.001 router z-loss. The model has 860,736 parameters but only 172,608 active per token (20.1%), and I trained it from scratch on WikiText-2 for 2,000 steps on NVIDIA GeForce RTX 4070 Laptop GPU.

The router does not collapse: the busiest expert gets 2.86% of assignments (1.83x uniform), and per-token routing entropy is 0.806 of the maximum. Removing it for 500 steps pushes the busiest expert to 12.35% (7.91x uniform) versus 4.37% (2.80x) with it, so the term is doing real work at this scale.

On the official test split the MoE reaches CE 1.5460 (PPL 4.69, 2.230 bits/byte, top-1 54.69%, top-5 82.82%), versus 5.5452 / 256 for a uniform byte predictor. The best count baseline is trigram at 1.9599, the matched-active dense baseline is at 1.5930, and the total-matched dense baseline is at 1.5401 (0.0058 nats lower, essentially tied).

I verified the implementation with 9/9 unit checks, including hand-recomputed load-balancing and z-loss values, a causal-mask test, and a top-k no-renormalization check. The honest caveat is throughput: the naive expert loop is 15.73x the active-matched dense forward latency, so this demonstrates the routing mechanics, not an efficient MoE kernel.
