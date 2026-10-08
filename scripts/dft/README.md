# `scripts/dft/` — DFT confirmation

**Read [`FILTERING.md`](FILTERING.md).** It is the only file you need: prepare
the inputs, set up and run the DFT workflow, collect the results, then screen
and analyse them — end to end, in that order.

Where each topic lives:

| looking for | in `FILTERING.md` |
|---|---|
| the screening protocol, why ISPIN=1, and what these energies may not be used for | *The method, and what it is not* |
| which structures to send, presets, `--geometry` | Part 1 + Appendix B |
| environments, jobflow-remote setup, **the DFT wall time** | Part 2 |
| collecting results, what gets stored | Part 3 |
| post-DFT structural screening (no hull — by design) | Part 4 |
| troubleshooting | Appendix C |
| known gaps, why the NN is not re-run | Appendix D |

Environments: `$ENV_MAIN` for `prepare_dft_inputs.py` (its default
`--geometry as_generated` reads the generated `.pt`), `$ENV_MLIP` for the
post-DFT filters, and the DFT stack (`environment_dft.yml`: atomate2, jobflow, jobflow-remote) for
`workflow_DFT.py` and `extract_dft_results.py` on the submitting machine.

The scripts themselves:

| file | machine | what it does |
|---|---|---|
| `prepare_dft_inputs.py` | cluster | pick the subset, write the input pickles |
| `workflow_DFT.py` | **local** | submit the VASP relaxations via jobflow-remote |
| `load_lattice_data.py` | **local** | helper `workflow_DFT.py` imports |
| `extract_dft_results.py` | **local** | pull converged results into one `.json.gz` |

The post-DFT filters live in [`../../eval/`](../../eval/README.md):
`dft_monolayer_filter.py`, `dft_dedup.py`, `dft_symmetry_check.py`,
`dft_cn_filter.py`, `dft_survivors_to_cif.py`, run end to end by
`eval/run_post_dft.sh`; `eval/dft_lg_join.py` maps the results back to the
generated structures for the figures. Band structures of chosen survivors:
[`bands/README.md`](bands/README.md). There is **no DFT hull stage** — these settings are a coarse
screening treatment and their energies are not on MP's scale, so all energetic
screening stays in the MLIP prescreen. `eval/dft_hull_energy.py` is an optional
tool for DFT runs made with MP-compatible settings; it is not part of this
pipeline.

The cheap MLIP prescreen that comes *before* any of this is one command:

```bash
./eval/prescreen.sh --gen_pt <file.pt> --label <name> --motif <motif>
```
