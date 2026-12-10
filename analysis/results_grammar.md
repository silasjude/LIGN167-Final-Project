Minimal-pair accuracy (share of pairs where the grammatical sentence is more probable; 0.5 = chance).

| Model | Trained on | Condition | BLiMP | MultiBLiMP (en) | BLiMP-NL | MultiBLiMP (nl) | TurBLiMP | MultiBLiMP (tr) |
|---|---|---|---|---|---|---|---|---|
| SmolLM2-135M | - | Base | 0.807 | 0.983 | 0.550 | 0.677 | 0.533 | 0.712 |
| Gemma 3 270M | - | Base | 0.795 | 0.981 | 0.735 | 0.910 | 0.801 | 0.800 |
| SmolLM2-135M | Dutch | CPT | 0.792 | 0.980 | 0.589 | 0.753 | 0.514 | 0.694 |
| SmolLM2-135M | Dutch | Retok + CPT | 0.793 | 0.977 | 0.575 | 0.660 | 0.509 | 0.670 |
| SmolLM2-135M | Turkish | CPT | 0.793 | 0.973 | 0.522 | 0.601 | 0.626 | 0.699 |
| SmolLM2-135M | Turkish | Retok + CPT | 0.798 | 0.977 | 0.522 | 0.594 | 0.574 | 0.697 |
| Gemma 3 270M | Dutch | CPT | 0.796 | 0.976 | 0.747 | 0.906 | 0.739 | 0.773 |
| Gemma 3 270M | Dutch | Retok + CPT | 0.794 | 0.974 | 0.743 | 0.914 | 0.757 | 0.775 |
| Gemma 3 270M | Turkish | CPT | 0.784 | 0.958 | 0.697 | 0.843 | 0.826 | 0.786 |
| Gemma 3 270M | Turkish | Retok + CPT | 0.789 | 0.962 | 0.706 | 0.848 | 0.813 | 0.785 |
