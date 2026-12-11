# Provenance

## Source repositories

### Local p50c route

- Extracted from: `/data01/yt/vllm-ascend-yt`
- Base commit: `c5e28f78420df5a93cf5aea0146c75e213018053`
- Extracted path: `tools/overthinking/`
- Destination: `src/local_p50c/`

The source worktree contained uncommitted overthinking changes and new files.
This archive copies the working-tree versions, not only the base commit.

### Remote A2 adaptation route

- Extracted from: `/data01/yt/vllm-ascend-wangrong97-overthinking`
- Upstream-adaptation commit: `a1c78ce9d34841db83d3d36b9897011d9ae8c51a`
- Extracted path: `tools/overthinking/`
- Destination: `src/remote_a2/`

The source worktree also contained uncommitted local adaptations for 384 experts,
Ascend runtime capture, elbow selection, and final-residual re-scoring.

## Test relocation

The copied tests originally resolved modules through
`tools/overthinking/` inside the full vLLM repository. Their import paths were
changed to `src/local_p50c/` or `src/remote_a2/`. Test logic and algorithm code
were not changed during repository assembly.

## Result sources

Experiment directories are copied from `/data01/yt/overthinking-runs/`.
The top-level numeric prefixes represent method evolution, not a claim that
every experiment completed successfully.

The repository intentionally omits model weights and large regenerable tensors.
The final archive is about 68 MiB; every JSON and JSONL artifact was parsed
successfully during assembly.
