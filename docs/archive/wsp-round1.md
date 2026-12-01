# Weight-space programming on tiny-voca, round 1 (E19)

Step 0 triage and the pre-registration for the first forward-pass experiment on the released student.
Frozen 2026-11-20, before any weight was edited. Source article: "Weight-Space Programming for Audio
Models" (Yadav & Xu, Ishiki Labs, 2026-11-18), read from the static Space
`ishiki-labs/weight-space-programming-for-audio-models` (the article lives in `blog/` and `index.html`;
its `github.com/ishikilabsinc/audiowsp` harness returns 404 and its HF calibration dataset was not
needed — the math below was re-derived from the article text, not run from their code).

## Step 0 — applicability triage

| Block | What it is | Transfers to a TTS generator? | Round-1 verdict |
|---|---|---|---|
| 1. Augmentation-sensitivity benchmark | ΔH_t = H_t(x̃_aug) − H_t(x_studio) per layer, over MP3/8 kHz/reverb/noise copies | Measurement only; our deployment is clean 24 kHz in a browser, no telephone channel in the loop | Use as the **diagnostic lens** (which directions carry transition energy), not as an edit |
| 2. 90° surgery W(I − γ û⊥û⊥ᵀ) | Removes a nuisance direction with zero measured task loss | Needs a measured nuisance axis; our "nuisance" would be speaker identity, which we must **preserve**, not remove | Round 2, only if round 1 produces a sensitivity map that names a safe û |
| 3. GEVD channel filter | Ranks 1,280 channels by clean-vs-noise power, keeps 96 | No clean/noise axis exists in our generator; the noise branch is a trained component, not interference | Does not transfer; skipped |
| 4. Multi-tapping | New taps from layers 8+16 and frame-difference features | Architecture surgery, not a weight edit; breaks "forward pass only" this round | Skipped |
| 5. One-forward-pass optimizer | Closed-form W_OFP against calibration targets with a locked sensitivity constraint | Backward-free but still a *fit*; round 1 must stay destructive (no fitting) to keep the claim clean | Round 2 candidate |
| 6. Transition-preserving SVD | Σ_joint = Cov(Z_t) + 2·Cov(Z_t − Z_{t−1}) ranks singular directions; truncation to a fraction keeps transitions | Pure weight edit, forward-pass criterion, product metrics exist (size, RTF, WER, speaker cosine); "transition" maps 1:1 to frame-to-frame acoustics | **ROUND 1** |

Round 1 = block 6 on the model's transformer stacks, with block 1 used as its diagnostic.
Article evidence for block 6: keeps 99.1% of stop-consonant burst peaks where standard SVD loses
−42%, at 3.66× and 2.23× compression on their audio models.

## Pre-registration (frozen)

**Model.** `abdullah/tiny-voca-ar` tag `v0.1.0`, commit `dcdf56c`, checkpoint sha256
`87711559d78ada358dcaf3686c83b9385db288edb7c78675a1fd0989c13db6ca` (local `build/hf-model/tiny-voca-ar.pt`
is byte-identical). Voice M2, `speed 1.0`, the settings every eval in this repo uses.

**Sets.**
- Held-out scoring: the fixed eval set, 43 cases, 10 kinds (`tiny_voca.evalset`); never in training.
- Calibration: 48 sentences sampled from corpus v1 `split=train` (sample seed 1917, `data/text/corpus_v1.jsonl`);
  disjoint from the eval set by the corpus rule. Covariances come from **base-model** forward passes only.

**Edit targets.** The 44 linear weights of the 11 transformer blocks (4 encoder, 2 prosody, 5 acoustic):
`attention.qkv`, `attention.out`, `expand`, `project`. Untouched: embeddings, duration predictor,
prosody head/projection, vocoder heads, depthwise convolutions, norms. Each edited matrix is re-expressed
as two matrices (rank-k factor), bias copied.

**The edit (exact).** For W = U diag(σ) Vᵀ, direction score
`e_i = σ_i² · v_iᵀ (C + 2 C_Δ) v_i`,
where C is the covariance (about the mean, float64 accumulation) of that layer's input activations over
calibration frames and C_Δ the same covariance over within-utterance frame-to-frame differences
x_t − x_{t−1}. Keep the smallest prefix of directions sorted by e_i (descending) whose cumulative sum
reaches τ · Σe. Plain SVD control: keep the top-k singular values at the same k. So TPSVD and plain SVD
are compared at **identical parameter counts**; the only difference is which directions survive.

**Sweep.** τ ∈ {0.8, 0.6, 0.45, 0.35} × {tps, plain} = 8 edited variants, plus base at seed 11 and 12.
Synthesis seed 11 everywhere; seed 12 only for the rerun proof.

**Metrics per variant (43 cases).** Whisper large-v3-turbo WER (decode = `run_evals` exactly:
resample 16 kHz, language ar, beam 5, no condition on previous); digit accuracy on phone/order-id;
doubtful vowels (`vowel_margins`, threshold −1.0); speaker cosine with a resemblyzer VoiceEncoder —
edited-vs-base (same seed) and edited-vs-narrator (`work/voices/asc_reference.wav`); spectral-flux
agreement with base (log-mel 80 bins, hop 256; Pearson r of the flux trajectory, and r restricted to the
top-decile flux frames = "transition frames"); torch RTF on the A10G; parameter count and .pt size;
ONNX bytes and onnxruntime-CPU RTF for base and the chosen variant.

**Red lines, checked in order; stop the sweep at the first failure.**
- R0 sanity: base seed 11 mean WER ≤ 0.10 and digits 100% (else abort the whole experiment).
- R1 variant mean WER ≤ base mean + 0.02.
- R2 no kind's mean WER above its base mean + 0.05.
- R3 digits 100% (release gate, unchanged).
- R4 doubtful-vowel share ≤ base share + 0.01.
- R5 edited-vs-base cosine ≥ seed-floor mean − 0.02, seed floor = cosine(base seed 11, base seed 12) per case.
- R6 edited-vs-narrator cosine ≥ base-vs-narrator mean − 0.02.
- R7 transition-frame flux r of TPSVD ≥ plain SVD at the same k (this is the article's claim in our domain;
  failing it kills the TPSVD advantage, not the round).
- R8 chosen variant: ONNX ≤ 0.7× base ONNX bytes and torch RTF ≤ base × 1.10.

Chosen variant = the highest compression (lowest τ) whose TPSVD passes R1–R8. If no variant passes,
round 1 publishes **negative results only** (the learnings are still the deliverable).

**Cost.** A10G at 1.10 USD/h × 1.10 overhead ≈ 1.21 USD/h. Projected ≈ 25 min ≈ 0.51 USD; the sweep is
~473 syntheses + Whisper passes. Cap **2.00 USD**, reserved as `E19-wsp` in the ledger **before** launch.
This is a separate cap: `scripts/budget.py` BUDGET goes 35 → 37 so the corpus-v2 + training headroom
(~0.9 USD at the 35 line) is not touched by this experiment.

**Publish gate.** R1–R8 pass for the chosen variant → new **private** repo `abdullah/tiny-voca-ar-wsp-r1`:
edited checkpoint (factorized, with its spec), ONNX, a loader (`wsp_loader.py`), per-variant result tables,
base-vs-edited audio pairs, seed-rerun proof, cost line, learnings. Tag `wsp-r1`. Nothing goes public;
visibility is Abdullah's call, as with every release.

**Open choices and defaults taken.** Model = released v0.1.0 (not the pending v2 run). Budget = separate
2.00 cap, not folded into 35. Repo = `abdullah/tiny-voca-ar-wsp-r1`. Success = intelligibility and voice
unchanged + size/RTF gain; quality gain is not claimed this round.

## Outcome (recorded after the run, 2026-11-20)

No variant passed R1, so per the frozen stop rule the sweep ended at the first failure and the round published
**negative results only** to `abdullah/tiny-voca-ar-wsp-r1` (private, tag `wsp-r1`, commit 736c239). Numbers and
learnings live in the experiments.md E19 row and the repo card; short form: at 2.82× compression (τ = 0.8, mean
kept rank 23%) TPSVD scored WER 0.1918 and plain SVD 0.1864 against base 0.0687 — R1 (WER +0.02) failed by 6×, and
the transition metric favoured plain SVD (flux r on transition frames 0.242 vs 0.127), inverting the article's
claim on this generator. τ ≤ 0.6 collapsed the model (WER ≈ 0.98). The one claim that held: RTF 200× → 414× and
ONNX 21.4 → 9.7 MB. Cost 1.14 USD of the 2.00 cap. The pre-registered harness (matched ranks, seed floor, stop
rule) is what turned "the model got worse" into five measured, transferable findings.
