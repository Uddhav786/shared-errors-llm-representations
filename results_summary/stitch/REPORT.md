# Probing and probe stitching: Gemma 3 4B base and Qwen2.5 1.5B base on MMLU

Bands (Gemma layer, Qwen layer): early [6, 5], middle [17, 14], late [28, 23]
Prompts: 56168 (14,042 questions x 4 rotations), 5-fold CV by question.

## Question groups

| Rule | Subset | both correct | same wrong | different wrong | one correct | unstable |
|---|---|---|---|---|---|---|
| plurality | all | 6415 | 2240 | 744 | 1934 | 2709 |
| plurality | without_moral_scenarios | 6217 | 1639 | 686 | 1919 | 2686 |
| plurality | moral_scenarios | 198 | 601 | 58 | 15 | 23 |
| majority | all | 5882 | 1326 | 313 | 1200 | 5321 |
| majority | without_moral_scenarios | 5812 | 1229 | 313 | 1200 | 4593 |
| majority | moral_scenarios | 70 | 97 | 0 | 0 | 728 |
| leave_one_rotation_out_both_wrong_prompts | same_wrong | 0 | 0 | 0 | 0 | 0 |
| leave_one_rotation_out_both_wrong_prompts | different_wrong | 0 | 0 | 0 | 0 | 0 |

## 1. Probe accuracy at the bands

| Model | Band | Layer | Probe | Logit lens | Shuffled-label probe | On wrong prompts | Says correct letter when wrong |
|---|---|---|---|---|---|---|---|
| Gemma 3 4B | early | 6 | 35.5 | 25.3 | 25.2 | 40.1 | 19.5 |
| Gemma 3 4B | middle | 17 | 69.3 | 25.3 | 24.9 | 59.6 | 16.6 |
| Gemma 3 4B | late | 28 | 97.8 | 77.8 | 25.2 | 96.4 | 1.7 |
| Gemma 3 4B | baselines | | majority letter 26.0, per-subject majority 31.1 | | | | |
| Qwen2.5 1.5B | early | 5 | 34.3 | 25.4 | 26.2 | 38.6 | 20.9 |
| Qwen2.5 1.5B | middle | 14 | 42.1 | 24.5 | 25.7 | 43.0 | 20.6 |
| Qwen2.5 1.5B | late | 23 | 98.2 | 75.4 | 25.5 | 97.0 | 1.6 |
| Qwen2.5 1.5B | baselines | | majority letter 26.8, per-subject majority 29.7 | | | | |

## 2. Stitching at the bands (all prompts)

| Direction | Band | alpha | R² generic (CV by article) | R² generic, mid-text | R² MMLU: main | mid-text | mmlu-std | no re-centre | in-domain | Stitched: main | mid-text | mmlu-std | no re-centre | in-domain | Floor | Letters differ: follows source | follows target | floor follows source | floor follows target |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma->qwen | early | 300 | 0.709 | 0.426 | -0.583 | -0.407 | -0.633 | -26.570 | 0.849 | 25.5 | 25.1 | 25.1 | 25.5 | 27.0 | 25.1 | 24.7 | 25.0 | 25.9 | 21.7 |
| qwen->gemma | early | 300 | 0.685 | 0.361 | -0.829 | -0.288 | -0.414 | -18.679 | 0.865 | 23.8 | 23.8 | 24.3 | 24.5 | 26.8 | 23.0 | 21.2 | 26.7 | 20.6 | 29.7 |
| gemma->qwen | middle | 1000 | 0.515 | 0.443 | -0.999 | -0.463 | -0.483 | -11.591 | 0.775 | 25.6 | 28.2 | 25.3 | 24.7 | 40.6 | 24.9 | 28.3 | 20.4 | 25.0 | 30.3 |
| qwen->gemma | middle | 1000 | 0.500 | 0.373 | -0.417 | -0.180 | -0.408 | -7.392 | 0.581 | 26.7 | 25.5 | 26.8 | 24.2 | 33.3 | 24.0 | 32.0 | 20.7 | 21.3 | 29.3 |
| gemma->qwen | late | 3000 | 0.511 | 0.545 | -0.062 | -0.100 | -0.139 | -4.199 | 0.603 | 72.9 | 81.5 | 75.9 | 57.0 | 86.9 | 22.3 | 60.1 | 19.2 | 24.8 | 24.3 |
| qwen->gemma | late | 1000 | 0.499 | 0.446 | -0.901 | -0.335 | -0.262 | -6.481 | 0.578 | 79.9 | 81.4 | 75.5 | 64.1 | 85.2 | 17.0 | 68.7 | 13.6 | 15.9 | 24.6 |

## 3. By question group (plurality over all 4 rotations, moral scenarios excluded; descriptive)

| Band | Direction | Group | Questions | Stitched vs source [95% CI] | Follows target | Floor | Target probe on target | Content-only | Letter agreement | Normalised | cos | cos, letter-residual | Differ: follows source | follows target | target own probe follows source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| early | gemma->qwen | both_correct | 6217 | 25.4 [25.0, 25.7] | 24.6 | 24.9 | 29.8 | 29.4 | 90.3 | 9.9 | 0.175 | 0.175 | 29.0 | 21.1 | 25.5 |
| early | gemma->qwen | same_wrong | 1639 | 26.6 [25.9, 27.5] | 24.7 | 24.5 | 31.6 | 29.0 | 74.0 | 47.3 | 0.184 | 0.183 | 28.6 | 21.1 | 22.6 |
| early | gemma->qwen | different_wrong | 686 | 27.5 [26.0, 29.0] | 24.2 | 25.6 | 31.5 | 26.4 | 21.1 | 240.9 | 0.193 | 0.192 | 27.7 | 23.5 | 23.9 |
| early | gemma->qwen | one_correct | 1919 | 26.4 [25.6, 27.3] | 24.8 | 24.8 | 30.7 | 26.9 | 21.7 | 78.7 | 0.182 | 0.183 | 25.9 | 23.9 | 25.1 |
| early | qwen->gemma | both_correct | 6217 | 25.1 [24.8, 25.4] | 25.5 | 24.7 | 30.2 | 28.6 | 90.3 | 9.8 | 0.152 | 0.152 | 22.7 | 27.4 | 19.8 |
| early | qwen->gemma | same_wrong | 1639 | 24.3 [23.6, 25.1] | 25.8 | 23.7 | 33.3 | 28.5 | 74.0 | 13.6 | 0.161 | 0.160 | 22.1 | 27.9 | 19.7 |
| early | qwen->gemma | different_wrong | 686 | 24.5 [23.2, 26.0] | 26.1 | 24.4 | 34.1 | 28.0 | 21.1 | 4.0 | 0.159 | 0.158 | 24.3 | 26.3 | 24.7 |
| early | qwen->gemma | one_correct | 1919 | 24.8 [24.0, 25.6] | 26.1 | 23.8 | 33.0 | 28.0 | 21.7 | 22.6 | 0.159 | 0.157 | 23.9 | 25.5 | 24.6 |
| middle | gemma->qwen | both_correct | 6217 | 24.3 [24.0, 24.7] | 24.4 | 25.3 | 42.0 | 40.7 | 90.3 | -6.4 | 0.083 | 0.083 | 24.0 | 24.3 | 24.4 |
| middle | gemma->qwen | same_wrong | 1639 | 25.2 [24.3, 26.1] | 24.1 | 26.5 | 38.7 | 36.5 | 74.0 | -12.3 | 0.088 | 0.087 | 26.4 | 22.2 | 26.2 |
| middle | gemma->qwen | different_wrong | 686 | 25.6 [24.1, 27.1] | 23.1 | 25.5 | 33.2 | 27.0 | 21.1 | 7.3 | 0.089 | 0.088 | 25.3 | 22.2 | 24.0 |
| middle | gemma->qwen | one_correct | 1919 | 25.3 [24.5, 26.3] | 24.2 | 26.2 | 35.1 | 28.9 | 21.7 | -29.9 | 0.086 | 0.085 | 25.2 | 23.8 | 26.6 |
| middle | qwen->gemma | both_correct | 6217 | 24.8 [24.5, 25.1] | 24.4 | 24.9 | 79.2 | 76.4 | 90.3 | -0.2 | 0.056 | 0.055 | 27.0 | 23.1 | 24.8 |
| middle | qwen->gemma | same_wrong | 1639 | 25.2 [24.4, 25.9] | 23.3 | 24.9 | 61.6 | 53.3 | 74.0 | 1.0 | 0.062 | 0.061 | 29.4 | 22.0 | 20.5 |
| middle | qwen->gemma | different_wrong | 686 | 24.1 [22.7, 25.5] | 23.4 | 24.6 | 52.7 | 26.7 | 21.1 | -20.3 | 0.062 | 0.061 | 24.7 | 23.7 | 18.8 |
| middle | qwen->gemma | one_correct | 1919 | 24.7 [24.0, 25.4] | 24.4 | 25.5 | 58.3 | 29.5 | 21.7 | -19.3 | 0.059 | 0.058 | 25.2 | 24.8 | 20.4 |
| late | gemma->qwen | both_correct | 6217 | 85.7 [85.2, 86.2] | 81.8 | 20.5 | 99.4 | 90.2 | 90.3 | 93.5 | 0.128 | 0.104 | 61.9 | 21.2 | 2.6 |
| late | gemma->qwen | same_wrong | 1639 | 70.8 [69.5, 72.1] | 61.0 | 24.3 | 97.8 | 73.4 | 74.0 | 94.6 | 0.120 | 0.109 | 57.7 | 19.9 | 2.4 |
| late | gemma->qwen | different_wrong | 686 | 60.6 [58.5, 62.6] | 26.3 | 24.9 | 96.7 | 21.6 | 21.1 | – | 0.102 | 0.112 | 60.8 | 17.4 | 1.4 |
| late | gemma->qwen | one_correct | 1919 | 67.2 [66.1, 68.3] | 26.0 | 23.5 | 97.5 | 21.8 | 21.7 | – | 0.098 | 0.104 | 68.3 | 15.7 | 1.2 |
| late | qwen->gemma | both_correct | 6217 | 91.7 [91.3, 92.1] | 85.8 | 18.6 | 99.0 | 90.2 | 90.3 | 102.1 | 0.096 | 0.042 | 74.9 | 15.1 | 3.7 |
| late | qwen->gemma | same_wrong | 1639 | 76.6 [75.4, 77.7] | 65.4 | 15.1 | 97.6 | 73.5 | 74.0 | 105.3 | 0.076 | 0.049 | 62.3 | 19.5 | 2.4 |
| late | qwen->gemma | different_wrong | 686 | 66.0 [64.2, 67.9] | 23.5 | 18.0 | 96.4 | 21.7 | 21.1 | 1305.0 | 0.049 | 0.051 | 66.7 | 12.8 | 1.7 |
| late | qwen->gemma | one_correct | 1919 | 73.2 [72.1, 74.3] | 26.1 | 17.4 | 96.6 | 21.9 | 21.7 | 1240.9 | 0.053 | 0.047 | 73.9 | 13.9 | 1.5 |

## 4. Main tests: same wrong vs different wrong

Prompts where both models are wrong; each prompt's group from the other three rotations of its question; moral scenarios excluded. A: prompts where both pick the same letter; outcome = stitched correct minus target probe correct on the target's own state; strata = target probe correct x confidence quintile of each model. B: prompts where the letters differ; outcome = stitched follows source minus follows target; strata = confidence quintiles. CI: bootstrap over subjects, then questions. p: group labels permuted among questions of the same subject; Holm over the 12 tests.

### Main

| Test | Band | Direction | Same wrong | Different wrong | Unmatched | Matched [95% CI] | p (perm.) | p (Holm) | Questions SW/DW | Prompts SW/DW |
|---|---|---|---|---|---|---|---|---|---|---|
| A_same_letter | early | gemma->qwen | -0.053 | -0.056 | +0.003 | -0.028 [-0.070, +0.020] | 0.0020 | 0.0220 | 1350/632 | 4193/874 |
| A_same_letter | early | qwen->gemma | -0.055 | -0.119 | +0.064 | +0.008 [-0.038, +0.046] | 0.4248 | 1.0000 | 1350/632 | 4193/874 |
| A_same_letter | middle | gemma->qwen | -0.158 | -0.125 | -0.033 | -0.016 [-0.061, +0.035] | 0.0680 | 0.6117 | 1350/632 | 4193/874 |
| A_same_letter | middle | qwen->gemma | -0.428 | -0.330 | -0.098 | +0.006 [-0.035, +0.052] | 0.5512 | 1.0000 | 1350/632 | 4193/874 |
| A_same_letter | late | gemma->qwen | -0.218 | -0.330 | +0.112 | +0.016 [-0.025, +0.068] | 0.1714 | 1.0000 | 1350/632 | 4193/874 |
| A_same_letter | late | qwen->gemma | -0.150 | -0.253 | +0.103 | +0.011 [-0.033, +0.055] | 0.2869 | 1.0000 | 1350/632 | 4193/874 |
| B_different_letters | early | gemma->qwen | 0.037 | 0.066 | -0.029 | -0.024 [-0.118, +0.053] | 0.3128 | 1.0000 | 944/556 | 1250/1318 |
| B_different_letters | early | qwen->gemma | -0.033 | -0.001 | -0.032 | -0.034 [-0.106, +0.056] | 0.2149 | 1.0000 | 944/556 | 1250/1318 |
| B_different_letters | middle | gemma->qwen | 0.045 | 0.013 | +0.032 | +0.042 [-0.039, +0.112] | 0.0990 | 0.7916 | 944/556 | 1250/1318 |
| B_different_letters | middle | qwen->gemma | 0.044 | 0.009 | +0.035 | +0.048 [-0.070, +0.141] | 0.0545 | 0.5447 | 944/556 | 1250/1318 |
| B_different_letters | late | gemma->qwen | 0.419 | 0.480 | -0.061 | -0.005 [-0.110, +0.077] | 0.8591 | 1.0000 | 944/556 | 1250/1318 |
| B_different_letters | late | qwen->gemma | 0.427 | 0.562 | -0.134 | -0.125 [-0.196, -0.035] | 0.0005 | 0.0060 | 944/556 | 1250/1318 |

### Robustness (unadjusted p): labels_from_all_four_rotations

| Test | Band | Direction | Same wrong | Different wrong | Unmatched | Matched [95% CI] | p (perm.) | p (Holm) | Questions SW/DW | Prompts SW/DW |
|---|---|---|---|---|---|---|---|---|---|---|
| A_same_letter | early | gemma->qwen | -0.054 | -0.087 | +0.033 | -0.009 [-0.065, +0.059] | 0.3646 | 1.0000 | 1634/434 | 4756/540 |
| A_same_letter | early | qwen->gemma | -0.062 | -0.143 | +0.080 | -0.007 [-0.061, +0.048] | 0.5854 | 1.0000 | 1634/434 | 4756/540 |
| A_same_letter | middle | gemma->qwen | -0.154 | -0.111 | -0.043 | -0.028 [-0.087, +0.042] | 0.0070 | 0.0769 | 1634/434 | 4756/540 |
| A_same_letter | middle | qwen->gemma | -0.414 | -0.341 | -0.073 | +0.012 [-0.039, +0.072] | 0.3067 | 1.0000 | 1634/434 | 4756/540 |
| A_same_letter | late | gemma->qwen | -0.229 | -0.378 | +0.149 | +0.033 [-0.027, +0.092] | 0.0080 | 0.0799 | 1634/434 | 4756/540 |
| A_same_letter | late | qwen->gemma | -0.167 | -0.304 | +0.137 | +0.010 [-0.053, +0.073] | 0.3826 | 1.0000 | 1634/434 | 4756/540 |
| B_different_letters | early | gemma->qwen | 0.073 | 0.058 | +0.015 | +0.018 [-0.072, +0.093] | 0.4545 | 1.0000 | 724/680 | 905/1720 |
| B_different_letters | early | qwen->gemma | -0.022 | -0.017 | -0.005 | -0.010 [-0.093, +0.080] | 0.6963 | 1.0000 | 724/680 | 905/1720 |
| B_different_letters | middle | gemma->qwen | 0.027 | 0.020 | +0.006 | +0.002 [-0.081, +0.072] | 0.9461 | 1.0000 | 724/680 | 905/1720 |
| B_different_letters | middle | qwen->gemma | 0.063 | 0.012 | +0.051 | +0.055 [-0.060, +0.153] | 0.0240 | 0.2158 | 724/680 | 905/1720 |
| B_different_letters | late | gemma->qwen | 0.392 | 0.449 | -0.057 | +0.009 [-0.082, +0.094] | 0.7073 | 1.0000 | 724/680 | 905/1720 |
| B_different_letters | late | qwen->gemma | 0.399 | 0.561 | -0.162 | -0.155 [-0.233, -0.056] | 0.0010 | 0.0120 | 724/680 | 905/1720 |

### Robustness (unadjusted p): with_moral_scenarios

| Test | Band | Direction | Same wrong | Different wrong | Unmatched | Matched [95% CI] | p (perm.) | p (Holm) | Questions SW/DW | Prompts SW/DW |
|---|---|---|---|---|---|---|---|---|---|---|
| A_same_letter | early | gemma->qwen | -0.059 | -0.057 | -0.002 | -0.025 [-0.073, +0.021] | 0.0090 | 0.0899 | 1448/637 | 4430/879 |
| A_same_letter | early | qwen->gemma | -0.082 | -0.122 | +0.039 | +0.017 [-0.028, +0.056] | 0.1269 | 0.8881 | 1448/637 | 4430/879 |
| A_same_letter | middle | gemma->qwen | -0.173 | -0.126 | -0.047 | -0.030 [-0.074, +0.030] | 0.0140 | 0.1259 | 1448/637 | 4430/879 |
| A_same_letter | middle | qwen->gemma | -0.446 | -0.333 | -0.113 | -0.005 [-0.048, +0.047] | 0.5884 | 1.0000 | 1448/637 | 4430/879 |
| A_same_letter | late | gemma->qwen | -0.230 | -0.329 | +0.099 | +0.016 [-0.028, +0.067] | 0.1918 | 1.0000 | 1448/637 | 4430/879 |
| A_same_letter | late | qwen->gemma | -0.165 | -0.254 | +0.089 | -0.004 [-0.053, +0.047] | 0.7932 | 1.0000 | 1448/637 | 4430/879 |
| B_different_letters | early | gemma->qwen | -0.037 | 0.051 | -0.089 | -0.070 [-0.147, +0.030] | 0.0839 | 0.6713 | 1279/614 | 1696/1377 |
| B_different_letters | early | qwen->gemma | -0.089 | -0.026 | -0.063 | -0.061 [-0.121, +0.035] | 0.2777 | 1.0000 | 1279/614 | 1696/1377 |
| B_different_letters | middle | gemma->qwen | 0.120 | 0.022 | +0.099 | +0.092 [-0.023, +0.158] | 0.0080 | 0.0879 | 1279/614 | 1696/1377 |
| B_different_letters | middle | qwen->gemma | 0.228 | 0.052 | +0.176 | +0.170 [-0.031, +0.266] | 0.0010 | 0.0120 | 1279/614 | 1696/1377 |
| B_different_letters | late | gemma->qwen | 0.376 | 0.486 | -0.109 | -0.032 [-0.119, +0.061] | 0.2458 | 1.0000 | 1279/614 | 1696/1377 |
| B_different_letters | late | qwen->gemma | 0.486 | 0.541 | -0.055 | -0.032 [-0.176, +0.119] | 0.3227 | 1.0000 | 1279/614 | 1696/1377 |

### Robustness (unadjusted p): translator_mid_text

| Test | Band | Direction | Same wrong | Different wrong | Unmatched | Matched [95% CI] | p (perm.) | p (Holm) | Questions SW/DW | Prompts SW/DW |
|---|---|---|---|---|---|---|---|---|---|---|
| A_same_letter | early | gemma->qwen | -0.060 | -0.071 | +0.011 | -0.019 [-0.076, +0.024] | 0.0230 | 0.2527 | 1350/632 | 4193/874 |
| A_same_letter | early | qwen->gemma | -0.057 | -0.132 | +0.074 | +0.012 [-0.037, +0.050] | 0.2178 | 1.0000 | 1350/632 | 4193/874 |
| A_same_letter | middle | gemma->qwen | -0.155 | -0.121 | -0.034 | -0.012 [-0.054, +0.028] | 0.2238 | 1.0000 | 1350/632 | 4193/874 |
| A_same_letter | middle | qwen->gemma | -0.416 | -0.290 | -0.126 | -0.014 [-0.068, +0.025] | 0.1369 | 1.0000 | 1350/632 | 4193/874 |
| A_same_letter | late | gemma->qwen | -0.147 | -0.267 | +0.120 | +0.032 [-0.012, +0.079] | 0.0010 | 0.0120 | 1350/632 | 4193/874 |
| A_same_letter | late | qwen->gemma | -0.134 | -0.220 | +0.087 | +0.003 [-0.043, +0.040] | 0.7692 | 1.0000 | 1350/632 | 4193/874 |
| B_different_letters | early | gemma->qwen | 0.008 | 0.005 | +0.003 | -0.004 [-0.066, +0.072] | 0.8701 | 1.0000 | 944/556 | 1250/1318 |
| B_different_letters | early | qwen->gemma | -0.002 | 0.021 | -0.024 | -0.012 [-0.114, +0.072] | 0.6573 | 1.0000 | 944/556 | 1250/1318 |
| B_different_letters | middle | gemma->qwen | 0.017 | 0.029 | -0.013 | +0.005 [-0.068, +0.073] | 0.8312 | 1.0000 | 944/556 | 1250/1318 |
| B_different_letters | middle | qwen->gemma | 0.000 | 0.037 | -0.037 | -0.034 [-0.150, +0.059] | 0.1938 | 1.0000 | 944/556 | 1250/1318 |
| B_different_letters | late | gemma->qwen | 0.480 | 0.577 | -0.097 | -0.025 [-0.093, +0.049] | 0.3506 | 1.0000 | 944/556 | 1250/1318 |
| B_different_letters | late | qwen->gemma | 0.521 | 0.551 | -0.030 | -0.025 [-0.113, +0.098] | 0.3487 | 1.0000 | 944/556 | 1250/1318 |

### Robustness (unadjusted p): translator_mmlu_std

| Test | Band | Direction | Same wrong | Different wrong | Unmatched | Matched [95% CI] | p (perm.) | p (Holm) | Questions SW/DW | Prompts SW/DW |
|---|---|---|---|---|---|---|---|---|---|---|
| A_same_letter | early | gemma->qwen | -0.058 | -0.064 | +0.006 | -0.023 [-0.072, +0.017] | 0.0110 | 0.1209 | 1350/632 | 4193/874 |
| A_same_letter | early | qwen->gemma | -0.052 | -0.126 | +0.074 | +0.019 [-0.021, +0.062] | 0.0649 | 0.5844 | 1350/632 | 4193/874 |
| A_same_letter | middle | gemma->qwen | -0.162 | -0.140 | -0.022 | -0.004 [-0.051, +0.048] | 0.6424 | 1.0000 | 1350/632 | 4193/874 |
| A_same_letter | middle | qwen->gemma | -0.423 | -0.333 | -0.090 | +0.012 [-0.030, +0.054] | 0.2288 | 1.0000 | 1350/632 | 4193/874 |
| A_same_letter | late | gemma->qwen | -0.192 | -0.277 | +0.085 | -0.003 [-0.050, +0.052] | 0.7942 | 1.0000 | 1350/632 | 4193/874 |
| A_same_letter | late | qwen->gemma | -0.189 | -0.276 | +0.087 | -0.010 [-0.052, +0.036] | 0.4436 | 1.0000 | 1350/632 | 4193/874 |
| B_different_letters | early | gemma->qwen | 0.034 | 0.054 | -0.021 | -0.023 [-0.118, +0.047] | 0.4226 | 1.0000 | 944/556 | 1250/1318 |
| B_different_letters | early | qwen->gemma | -0.014 | -0.001 | -0.014 | -0.023 [-0.111, +0.091] | 0.4196 | 1.0000 | 944/556 | 1250/1318 |
| B_different_letters | middle | gemma->qwen | 0.048 | -0.004 | +0.052 | +0.071 [+0.009, +0.139] | 0.0120 | 0.1209 | 944/556 | 1250/1318 |
| B_different_letters | middle | qwen->gemma | 0.016 | 0.029 | -0.013 | -0.018 [-0.138, +0.082] | 0.5105 | 1.0000 | 944/556 | 1250/1318 |
| B_different_letters | late | gemma->qwen | 0.481 | 0.523 | -0.042 | +0.020 [-0.080, +0.098] | 0.4875 | 1.0000 | 944/556 | 1250/1318 |
| B_different_letters | late | qwen->gemma | 0.381 | 0.482 | -0.101 | -0.100 [-0.172, -0.001] | 0.0020 | 0.0240 | 944/556 | 1250/1318 |

### Robustness (unadjusted p): translator_no_recentre

| Test | Band | Direction | Same wrong | Different wrong | Unmatched | Matched [95% CI] | p (perm.) | p (Holm) | Questions SW/DW | Prompts SW/DW |
|---|---|---|---|---|---|---|---|---|---|---|
| A_same_letter | early | gemma->qwen | -0.090 | -0.148 | +0.058 | +0.029 [-0.005, +0.065] | 0.0040 | 0.0440 | 1350/632 | 4193/874 |
| A_same_letter | early | qwen->gemma | -0.051 | -0.089 | +0.037 | -0.018 [-0.056, +0.026] | 0.0360 | 0.2517 | 1350/632 | 4193/874 |
| A_same_letter | middle | gemma->qwen | -0.144 | -0.133 | -0.012 | +0.021 [-0.020, +0.074] | 0.0050 | 0.0500 | 1350/632 | 4193/874 |
| A_same_letter | middle | qwen->gemma | -0.442 | -0.325 | -0.117 | -0.003 [-0.041, +0.034] | 0.7722 | 1.0000 | 1350/632 | 4193/874 |
| A_same_letter | late | gemma->qwen | -0.432 | -0.470 | +0.038 | -0.037 [-0.093, +0.012] | 0.0020 | 0.0240 | 1350/632 | 4193/874 |
| A_same_letter | late | qwen->gemma | -0.340 | -0.397 | +0.057 | -0.036 [-0.096, +0.012] | 0.0130 | 0.1169 | 1350/632 | 4193/874 |
| B_different_letters | early | gemma->qwen | -0.047 | -0.028 | -0.019 | -0.037 [-0.111, +0.064] | 0.1528 | 0.9171 | 944/556 | 1250/1318 |
| B_different_letters | early | qwen->gemma | -0.051 | -0.040 | -0.011 | -0.015 [-0.082, +0.070] | 0.5694 | 1.0000 | 944/556 | 1250/1318 |
| B_different_letters | middle | gemma->qwen | 0.025 | 0.020 | +0.005 | -0.000 [-0.078, +0.062] | 0.9990 | 1.0000 | 944/556 | 1250/1318 |
| B_different_letters | middle | qwen->gemma | 0.084 | 0.038 | +0.045 | +0.061 [-0.061, +0.154] | 0.0190 | 0.1518 | 944/556 | 1250/1318 |
| B_different_letters | late | gemma->qwen | 0.249 | 0.288 | -0.039 | +0.009 [-0.063, +0.095] | 0.7522 | 1.0000 | 944/556 | 1250/1318 |
| B_different_letters | late | qwen->gemma | 0.247 | 0.272 | -0.025 | -0.037 [-0.126, +0.085] | 0.2158 | 1.0000 | 944/556 | 1250/1318 |

### Robustness (unadjusted p): translator_in_domain

| Test | Band | Direction | Same wrong | Different wrong | Unmatched | Matched [95% CI] | p (perm.) | p (Holm) | Questions SW/DW | Prompts SW/DW |
|---|---|---|---|---|---|---|---|---|---|---|
| A_same_letter | early | gemma->qwen | -0.018 | -0.013 | -0.005 | -0.023 [-0.066, +0.023] | 0.0390 | 0.2338 | 1350/632 | 4193/874 |
| A_same_letter | early | qwen->gemma | 0.004 | -0.019 | +0.022 | -0.020 [-0.068, +0.023] | 0.0859 | 0.2877 | 1350/632 | 4193/874 |
| A_same_letter | middle | gemma->qwen | 0.029 | 0.023 | +0.006 | -0.017 [-0.060, +0.029] | 0.1658 | 0.3317 | 1350/632 | 4193/874 |
| A_same_letter | middle | qwen->gemma | -0.279 | -0.185 | -0.094 | -0.017 [-0.061, +0.037] | 0.2278 | 0.3317 | 1350/632 | 4193/874 |
| A_same_letter | late | gemma->qwen | -0.031 | -0.114 | +0.083 | +0.050 [+0.011, +0.084] | 0.0010 | 0.0120 | 1350/632 | 4193/874 |
| A_same_letter | late | qwen->gemma | -0.053 | -0.128 | +0.075 | +0.033 [-0.000, +0.069] | 0.0010 | 0.0120 | 1350/632 | 4193/874 |
| B_different_letters | early | gemma->qwen | -0.104 | -0.043 | -0.061 | -0.058 [-0.135, +0.032] | 0.0480 | 0.2398 | 944/556 | 1250/1318 |
| B_different_letters | early | qwen->gemma | -0.119 | -0.061 | -0.058 | -0.070 [-0.149, +0.031] | 0.0130 | 0.1039 | 944/556 | 1250/1318 |
| B_different_letters | middle | gemma->qwen | -0.036 | 0.035 | -0.072 | -0.053 [-0.134, +0.038] | 0.0719 | 0.2877 | 944/556 | 1250/1318 |
| B_different_letters | middle | qwen->gemma | -0.075 | -0.037 | -0.038 | -0.064 [-0.142, +0.026] | 0.0250 | 0.1748 | 944/556 | 1250/1318 |
| B_different_letters | late | gemma->qwen | 0.595 | 0.780 | -0.186 | -0.125 [-0.200, -0.037] | 0.0010 | 0.0120 | 944/556 | 1250/1318 |
| B_different_letters | late | qwen->gemma | 0.567 | 0.690 | -0.123 | -0.121 [-0.199, -0.028] | 0.0010 | 0.0120 | 944/556 | 1250/1318 |

### Robustness (unadjusted p): alignment_cos

| Test | Band | Direction | Same wrong | Different wrong | Unmatched | Matched [95% CI] | p (perm.) | p (Holm) | Questions SW/DW | Prompts SW/DW |
|---|---|---|---|---|---|---|---|---|---|---|
| cos | early | gemma->qwen | 0.183 | 0.191 | – | -0.004 [-0.011, +0.003] | 0.5125 | – | 1775/828 | 5435/2200 |
| cos | early | qwen->gemma | 0.159 | 0.159 | – | +0.004 [-0.003, +0.011] | 0.0829 | – | 1775/828 | 5435/2200 |
| cos | middle | gemma->qwen | 0.089 | 0.089 | – | +0.001 [-0.005, +0.008] | 0.6903 | – | 1775/828 | 5435/2200 |
| cos | middle | qwen->gemma | 0.062 | 0.063 | – | +0.000 [-0.004, +0.005] | 0.8981 | – | 1775/828 | 5435/2200 |
| cos | late | gemma->qwen | 0.122 | 0.108 | – | +0.005 [-0.002, +0.010] | 0.1169 | – | 1775/828 | 5435/2200 |
| cos | late | qwen->gemma | 0.079 | 0.057 | – | +0.004 [-0.000, +0.008] | 0.0410 | – | 1775/828 | 5435/2200 |

### Robustness (unadjusted p): alignment_cos_letter_residual

| Test | Band | Direction | Same wrong | Different wrong | Unmatched | Matched [95% CI] | p (perm.) | p (Holm) | Questions SW/DW | Prompts SW/DW |
|---|---|---|---|---|---|---|---|---|---|---|
| cos_resid | early | gemma->qwen | 0.183 | 0.190 | – | -0.003 [-0.010, +0.003] | 0.4755 | – | 1775/828 | 5435/2200 |
| cos_resid | early | qwen->gemma | 0.158 | 0.157 | – | +0.004 [-0.004, +0.011] | 0.0939 | – | 1775/828 | 5435/2200 |
| cos_resid | middle | gemma->qwen | 0.088 | 0.088 | – | +0.000 [-0.005, +0.008] | 0.8691 | – | 1775/828 | 5435/2200 |
| cos_resid | middle | qwen->gemma | 0.061 | 0.062 | – | -0.000 [-0.004, +0.005] | 0.8761 | – | 1775/828 | 5435/2200 |
| cos_resid | late | gemma->qwen | 0.109 | 0.113 | – | +0.004 [-0.004, +0.011] | 0.4136 | – | 1775/828 | 5435/2200 |
| cos_resid | late | qwen->gemma | 0.050 | 0.053 | – | -0.002 [-0.006, +0.002] | 0.4416 | – | 1775/828 | 5435/2200 |

## 5. MMLU-Redux

Questions matched: 5660, flagged (not 'ok'): 366.

| Group (moral scenarios excluded) | Covered | Flagged | Share |
|---|---|---|---|
| both_correct | 2655 | 83 | 3.1 |
| same_wrong | 662 | 103 | 15.6 |
| different_wrong | 292 | 35 | 12.0 |
| one_correct | 793 | 48 | 6.1 |

### Main tests on Redux-verified ('ok') questions only

| Test | Band | Direction | Same wrong | Different wrong | Unmatched | Matched [95% CI] | p (perm.) | p (Holm) | Questions SW/DW | Prompts SW/DW |
|---|---|---|---|---|---|---|---|---|---|---|
| A_same_letter | early | gemma->qwen | -0.052 | -0.068 | +0.017 | -0.025 [-0.091, +0.043] | 0.1618 | 1.0000 | 447/228 | 1331/315 |
| A_same_letter | early | qwen->gemma | -0.070 | -0.130 | +0.060 | -0.000 [-0.073, +0.063] | 0.9950 | 1.0000 | 447/228 | 1331/315 |
| A_same_letter | middle | gemma->qwen | -0.139 | -0.169 | +0.030 | +0.032 [-0.033, +0.094] | 0.0549 | 0.6044 | 447/228 | 1331/315 |
| A_same_letter | middle | qwen->gemma | -0.404 | -0.325 | -0.079 | +0.023 [-0.046, +0.087] | 0.2268 | 1.0000 | 447/228 | 1331/315 |
| A_same_letter | late | gemma->qwen | -0.230 | -0.334 | +0.104 | +0.011 [-0.073, +0.091] | 0.6973 | 1.0000 | 447/228 | 1331/315 |
| A_same_letter | late | qwen->gemma | -0.179 | -0.367 | +0.188 | +0.070 [+0.002, +0.138] | 0.0020 | 0.0240 | 447/228 | 1331/315 |
| B_different_letters | early | gemma->qwen | 0.032 | 0.039 | -0.007 | +0.004 [-0.106, +0.104] | 0.9271 | 1.0000 | 345/202 | 468/463 |
| B_different_letters | early | qwen->gemma | 0.013 | 0.019 | -0.006 | +0.006 [-0.118, +0.133] | 0.8771 | 1.0000 | 345/202 | 468/463 |
| B_different_letters | middle | gemma->qwen | 0.054 | 0.004 | +0.049 | +0.068 [-0.046, +0.174] | 0.0939 | 0.9391 | 345/202 | 468/463 |
| B_different_letters | middle | qwen->gemma | -0.028 | -0.026 | -0.002 | +0.018 [-0.101, +0.133] | 0.7113 | 1.0000 | 345/202 | 468/463 |
| B_different_letters | late | gemma->qwen | 0.369 | 0.486 | -0.117 | -0.040 [-0.185, +0.082] | 0.4326 | 1.0000 | 345/202 | 468/463 |
| B_different_letters | late | qwen->gemma | 0.408 | 0.523 | -0.115 | -0.080 [-0.199, +0.044] | 0.1049 | 0.9441 | 345/202 | 468/463 |

## 6. Debiased linear CKA, same wrong vs different wrong (both-wrong prompts)

548 questions per sample, 10 samples per group, 200 within-subject permutations. Residualised = z-scored per dimension, then letters and letter probabilities of both models regressed out.

| Band | Raw: same wrong | Raw: different wrong | Residualised: same wrong | different wrong | difference | p (perm.) |
|---|---|---|---|---|---|---|
| early | 0.710 | 0.692 | 0.870 | 0.869 | +0.001 | 0.886 |
| middle | 0.245 | 0.244 | 0.624 | 0.604 | +0.020 | 0.343 |
| late | 0.481 | 0.245 | 0.540 | 0.651 | -0.110 | 0.005 |

## 7. High-school computer science alone (the plan's original scope)

100 questions; groups (plurality): {'both_correct': 49, 'same_wrong': 12, 'different_wrong': 6, 'one_correct': 16, 'unstable': 17}. Probes and translators from the full run; intervals only for groups with at least 10 questions.

| Band | Direction | Source probe | Target probe | Stitched [95% CI] | same wrong (n, acc) | different wrong (n, acc) |
|---|---|---|---|---|---|---|
| early | gemma->qwen | 28.2 | 30.8 | 27.8 [24.2, 31.5] | 12, 37.5 | 6, 37.5 |
| early | qwen->gemma | 30.8 | 28.2 | 25.5 [22.5, 28.5] | 12, 22.9 | 6, 29.2 |
| middle | gemma->qwen | 55.8 | 34.8 | 28.0 [23.8, 32.2] | 12, 31.2 | 6, 25.0 |
| middle | qwen->gemma | 34.8 | 55.8 | 22.5 [20.0, 25.2] | 12, 14.6 | 6, 20.8 |
| late | gemma->qwen | 96.8 | 98.2 | 78.2 [73.5, 83.0] | 12, 62.5 | 6, 75.0 |
| late | qwen->gemma | 98.2 | 96.8 | 83.2 [78.8, 87.2] | 12, 77.1 | 6, 66.7 |
