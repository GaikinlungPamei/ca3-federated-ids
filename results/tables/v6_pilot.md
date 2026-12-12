# CA3-v6 pilot (validation, tuning seeds 100 and 101; rounds 11-20)

Chooses the memory rho; proves nothing (two seeds). Test scores are not read.

| Scenario | Variant | Mean macro-F1 | Seed 100 / 101 | Swing | Seed 100 / 101 | Round 20 | Benign FPR | Largest site's weight | Attackers' weight |
|---|---|---|---|---|---|---|---|---|---|
| ton_iot|natural|clean | ca3_v5 | 0.553 | 0.571 / 0.536 | 0.348 | 0.340 / 0.356 | 0.574 | 0.040 | 0.184 | 0.000 |
| ton_iot|natural|clean | v6_r0.5 | 0.579 | 0.599 / 0.559 | 0.091 | 0.050 / 0.132 | 0.563 | 0.010 | 0.181 | 0.000 |
| ton_iot|natural|clean | v6_r0.25 | 0.573 | 0.580 / 0.567 | 0.100 | 0.071 / 0.129 | 0.583 | 0.009 | 0.189 | 0.000 |
| ton_iot|natural|clean | gamma0 | 0.644 | 0.661 / 0.626 | 0.068 | 0.076 / 0.060 | 0.642 | 0.018 | 0.247 | 0.000 |
| ton_iot|natural|clean | normclip | 0.681 | 0.674 / 0.688 | 0.064 | 0.070 / 0.057 | 0.730 | 0.034 | 0.318 | 0.000 |
| ton_iot|natural|clean | fedavg_n | 0.617 | 0.610 / 0.625 | 0.065 | 0.082 / 0.049 | 0.630 | 0.062 | 0.318 | 0.000 |
| ton_iot|a=0.5|sign_flip | ca3_v5 | 0.924 | 0.937 / 0.910 | 0.008 | 0.011 / 0.006 | 0.941 | 0.018 | 0.229 | 0.024 |
| ton_iot|a=0.5|sign_flip | v6_r0.5 | 0.924 | 0.938 / 0.910 | 0.009 | 0.009 / 0.009 | 0.940 | 0.018 | 0.233 | 0.024 |
| ton_iot|a=0.5|sign_flip | v6_r0.25 | 0.925 | 0.939 / 0.911 | 0.008 | 0.009 / 0.007 | 0.940 | 0.018 | 0.230 | 0.024 |
| ton_iot|a=0.5|adaptive | ca3_v5 | 0.883 | 0.904 / 0.863 | 0.018 | 0.022 / 0.014 | 0.909 | 0.071 | 0.168 | 0.157 |
| ton_iot|a=0.5|adaptive | v6_r0.5 | 0.887 | 0.905 / 0.869 | 0.017 | 0.020 / 0.014 | 0.907 | 0.074 | 0.167 | 0.162 |
| ton_iot|a=0.5|adaptive | v6_r0.25 | 0.887 | 0.903 / 0.872 | 0.017 | 0.021 / 0.014 | 0.909 | 0.073 | 0.167 | 0.162 |
| ton_iot|a=0.1|clean | ca3_v5 | 0.833 | 0.837 / 0.829 | 0.026 | 0.021 / 0.031 | 0.856 | 0.019 | 0.192 | 0.000 |
| ton_iot|a=0.1|clean | v6_r0.5 | 0.835 | 0.848 / 0.822 | 0.016 | 0.006 / 0.026 | 0.870 | 0.019 | 0.196 | 0.000 |
| ton_iot|a=0.1|clean | v6_r0.25 | 0.835 | 0.850 / 0.819 | 0.017 | 0.011 / 0.022 | 0.867 | 0.019 | 0.195 | 0.000 |

## Stop rule

- **v6_r0.5: PASS** (natural swing at most half: yes; natural level higher: yes; sign_flip within 0.02: yes; adaptive within 0.02: yes)
- **v6_r0.25: PASS** (natural swing at most half: yes; natural level higher: yes; sign_flip within 0.02: yes; adaptive within 0.02: yes)

Selected: **v6_r0.5** {"alpha": 0.0, "beta": 1.0, "gamma": 0.5, "tau": 2.0, "w_max": 0.3, "mem_rho": 0.5}
