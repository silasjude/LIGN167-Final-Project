Bits per byte on held-out text (lower is better). Compare within a column only.

| Model | Trained on | Condition | English (Wikipedia) | English (BBC News 2025) | Dutch | Turkish |
|---|---|---|---|---|---|---|
| SmolLM2-135M | - | Base | 0.955 | 0.933 | 1.849 | 1.960 |
| Gemma 3 270M | - | Base | 0.932 | 0.869 | 1.187 | 1.203 |
| SmolLM2-135M | Dutch | CPT | 0.994 | 0.969 | 1.495 | 2.094 |
| SmolLM2-135M | Dutch | Retok + CPT | 1.002 | 0.971 | 1.589 | 2.199 |
| SmolLM2-135M | Turkish | CPT | 0.995 | 0.972 | 2.028 | 1.477 |
| SmolLM2-135M | Turkish | Retok + CPT | 1.000 | 0.971 | 2.116 | 1.609 |
| Gemma 3 270M | Dutch | CPT | 1.004 | 0.953 | 1.149 | 1.352 |
| Gemma 3 270M | Dutch | Retok + CPT | 1.011 | 0.958 | 1.156 | 1.359 |
| Gemma 3 270M | Turkish | CPT | 1.006 | 0.956 | 1.379 | 1.126 |
| Gemma 3 270M | Turkish | Retok + CPT | 1.010 | 0.964 | 1.376 | 1.147 |
