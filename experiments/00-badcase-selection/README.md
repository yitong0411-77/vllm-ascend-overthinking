# Historical badcase selection

This stage screened historical Smart Benchmark trajectories for candidate
overthinking probes.

Confirmed screening results:

- 766 historical badcases were examined.
- Ten length-qualified pairs were found, covering two prompts.
- The only pair with hard evidence of a quantization-side periodic loop had a
  repeat/valid length ratio of 6.96, but the repeat trajectory was 393,216
  tokens and exceeded the 131,072-token replay budget.
- That pair came from W4A4 weights, not the W4A8 checkpoint used by the later
  activation experiments.
- Historical archives did not preserve seeds, so exact regeneration was not
  possible.

The original workspace directory was removed by an external task during this
repository assembly. Its JSON artifacts were not reconstructed from summaries,
because reconstructed files would not be original experiment evidence.

The full reasoning and later AIME probe construction are documented in
`../../docs/experiment-summary-original.md`.

