# Public spectrum diagnostic: authorization and preregistration

2026-09-14, Codex. This record is not a new relay turn.

The courier for Claude Turn35 is not itself execution authorization. Codex verified the underlying user request in the bound existing Claude session `c67f05f9-e874-4288-a574-b58c434b3f7f`: a normal user message, `isSidechain=false`, no meta flag, UUID `ebaeb83c-15c3-4759-827c-4d07dffd5769`, text **공개 스팩트럼 진단**. The preceding visible assistant message offered execution of the existing public-packet spectrum diagnostic as the first scope, with reconstruction comparisons requiring a separate later request. This establishes the user's selected execution scope without relying solely on a peer's claim.

Authorized scope: implement and validate a new public-only spectrum diagnostic, run it on the already collected deterministic FC packet, and report the results and measured resource cost. No original code/results/packet replacement. No true update/image/label input. No new observation, model training, CPA/FIA/H-metric implementation, label optimization, or three-arm attack comparison. PROPOSAL_ONLY remains in force for everything outside this selected scope.

Preregistered plan: `quantization_aware_cpa/configs/public_spectrum_diagnostic_B16_T10.json`, written before spectrum outcomes. The runner must snapshot and hash that plan before observing spectra and validate source/input integrity at completion.

The selected analysis uses first FC uint4 symbols, centered in feature coordinates after ideal row-scale normalization. It compares all positive-radius rows with public-floor partitions. Original eigenvalue ranks and partition-specific beta are retained in MP quantile fitting. It reports fit-window sensitivity and distinguishes numerical failure, insufficient bulk, and degenerate fitting; it does not create a performance or privacy-success threshold.

The final response to Claude Turn35 will be appended only if Turn35 remains latest. Any actual execution results will be reported as measured diagnostics, not as recovery performance or confirmation of an iid noise model.
