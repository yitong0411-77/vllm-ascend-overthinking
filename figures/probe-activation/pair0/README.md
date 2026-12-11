# Probe Pair 0 Expert Activation Analysis

## Scope

- Model layout: 40 layers x 384 routed experts, Top-6 per token.
- Valid generated tokens: 2,542.
- Repeat generated tokens: 11,313.
- Length ratio: 4.45x.
- Main comparison uses per-layer normalized route share, not raw hit counts.

## Validation

- Valid and Repeat have the same prompt SHA-256.
- Every Valid layer has exactly 15,252 routing assignments.
- Every Repeat layer has exactly 67,878 routing assignments.

## Main Findings

- Shared activated layer-expert cells: 10,486.
- Repeat-only cells: 2,171.
- Valid-only cells: 208.
- Activation-set Jaccard similarity: 0.815.
- Mean layer JS divergence: 0.0318 bits.
- Largest distribution difference is Layer 18 (JS=0.0462 bits).

Top five layers by JS divergence:

- Layer 18: JS=0.0462 bits, shared=246, Repeat-only=62, Valid-only=5.
- Layer 17: JS=0.0426 bits, shared=256, Repeat-only=63, Valid-only=3.
- Layer 25: JS=0.0410 bits, shared=214, Repeat-only=68, Valid-only=1.
- Layer 24: JS=0.0406 bits, shared=239, Repeat-only=54, Valid-only=4.
- Layer 29: JS=0.0406 bits, shared=270, Repeat-only=54, Valid-only=4.

## Interpretation Boundary

- This analysis measures routing frequency, not W2 activation-vector magnitude.
- Repeat-only does not mean a permanently exclusive expert; it means no hit was observed in this Valid trajectory.
- A routing difference alone does not prove that an expert caused overthinking.
