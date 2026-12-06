# Development-set tuning (200 questions)

Selection score = 0.5 x answerable F1 + 0.5 x (1 - made-up rate). Best run per setup is chosen; ties go to the simpler option.

| Run | Made-up rate | Refusal rate (answerable) | F1 (answerable) | EM | Dev score | Chosen |
|---|---|---|---|---|---|---|
| A_base | 0.990 | 0.010 | 0.199 | 0.110 | 0.105 | yes |
| B_v1 | 0.890 | 0.150 | 0.181 | 0.100 | 0.146 |  |
| B_v2 | 0.810 | 0.190 | 0.172 | 0.100 | 0.181 | yes |
| C_v1 | 0.720 | 0.000 | 0.870 | 0.790 | 0.575 | yes |
| C_v2 | 0.750 | 0.010 | 0.878 | 0.810 | 0.564 |  |
| D_v1_k1 | 0.690 | 0.060 | 0.747 | 0.680 | 0.529 | yes |
| D_v1_k3 | 0.730 | 0.040 | 0.742 | 0.650 | 0.506 |  |
| D_v1_k5 | 0.800 | 0.030 | 0.718 | 0.630 | 0.459 |  |
| D_v2_k3 | 0.800 | 0.040 | 0.722 | 0.630 | 0.461 |  |
