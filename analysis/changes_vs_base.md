Change relative to the same family's base model.

- BPB: trained minus base (negative = better, positive on English = forgetting), with a 95% paired bootstrap confidence interval over documents (2000 resamples). An interval that excludes 0 is a reliable difference.
- Grammar: accuracy change; stars from an exact McNemar test on the same sentence pairs (* p < .05, ** p < .01, *** p < .001), uncorrected for multiple comparisons.

| Model | ΔBPB English (Wikipedia) | ΔBPB English (BBC News 2025) | ΔBPB Dutch | ΔBPB Turkish | Δ BLiMP | Δ MultiBLiMP (en) | Δ BLiMP-NL | Δ MultiBLiMP (nl) | Δ TurBLiMP | Δ MultiBLiMP (tr) |
|---|---|---|---|---|---|---|---|---|---|---|
| SmolLM2 · Dutch · CPT | +0.039 [+0.036, +0.042] | +0.036 [+0.035, +0.037] | -0.354 [-0.371, -0.337] | +0.134 [+0.128, +0.139] | -0.015*** | -0.003 | +0.039*** | +0.076*** | -0.019*** | -0.017* |
| SmolLM2 · Dutch · Retok + CPT | +0.047 [+0.043, +0.051] | +0.037 [+0.036, +0.039] | -0.259 [-0.275, -0.243] | +0.238 [+0.230, +0.246] | -0.013*** | -0.005 | +0.025*** | -0.018 | -0.024*** | -0.041*** |
| SmolLM2 · Turkish · CPT | +0.040 [+0.038, +0.042] | +0.038 [+0.037, +0.039] | +0.179 [+0.173, +0.185] | -0.484 [-0.508, -0.458] | -0.014*** | -0.009 | -0.028*** | -0.076*** | +0.093*** | -0.012 |
| SmolLM2 · Turkish · Retok + CPT | +0.045 [+0.042, +0.048] | +0.038 [+0.036, +0.039] | +0.267 [+0.258, +0.275] | -0.351 [-0.376, -0.326] | -0.009*** | -0.005 | -0.028*** | -0.084*** | +0.040*** | -0.015 |
| Gemma · Dutch · CPT | +0.072 [+0.067, +0.079] | +0.084 [+0.081, +0.087] | -0.038 [-0.046, -0.031] | +0.149 [+0.136, +0.160] | +0.001 | -0.005 | +0.012** | -0.004 | -0.062*** | -0.027** |
| Gemma · Dutch · Retok + CPT | +0.079 [+0.074, +0.087] | +0.090 [+0.086, +0.093] | -0.031 [-0.039, -0.023] | +0.156 [+0.143, +0.167] | -0.001 | -0.007 | +0.008 | +0.004 | -0.044*** | -0.024** |
| Gemma · Turkish · CPT | +0.074 [+0.068, +0.081] | +0.088 [+0.085, +0.091] | +0.192 [+0.180, +0.204] | -0.078 [-0.091, -0.066] | -0.010*** | -0.023*** | -0.038*** | -0.067*** | +0.025*** | -0.014 |
| Gemma · Turkish · Retok + CPT | +0.078 [+0.071, +0.085] | +0.095 [+0.092, +0.099] | +0.189 [+0.177, +0.201] | -0.057 [-0.070, -0.045] | -0.006* | -0.019** | -0.029*** | -0.062*** | +0.012*** | -0.014 |
