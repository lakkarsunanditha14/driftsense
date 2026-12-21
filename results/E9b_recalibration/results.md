# E9b label-free recalibration after drift (HDFS test period)

Recent traffic = first 20% of the drifted test period, unlabelled. A0 = clean-validation threshold; A1 = conformal, alpha = 0.01; A1-shift = validation threshold + change in median score.

## Rate = 20% of log lines (F1, mean over seeds; scored on the later 80% of the test period)

| Model | Threshold | clean | insert | delete | synonym | split | merge | unseen | order |
|---|---|---|---|---|---|---|---|---|---|
| driftsense | A0 | 0.980 | 0.978 | 0.980 | 0.980 | 0.979 | 0.565 | 0.129 | 0.969 |
| driftsense | A1 | 0.822 | 0.818 | 0.812 | 0.822 | 0.817 | 0.811 | 0.776 | 0.819 |
| driftsense | A1-shift | 0.982 | 0.981 | 0.981 | 0.980 | 0.982 | 0.656 | 0.133 | 0.971 |
| driftsense_aug | A0 | 0.981 | 0.840 | 0.930 | 0.814 | 0.908 | 0.876 | 0.852 | 0.973 |
| driftsense_aug | A1 | 0.809 | 0.791 | 0.789 | 0.802 | 0.792 | 0.804 | 0.780 | 0.800 |
| driftsense_aug | A1-shift | 0.982 | 0.857 | 0.954 | 0.820 | 0.906 | 0.857 | 0.860 | 0.973 |

## Rate = 30% of log lines (F1, mean over seeds; scored on the later 80% of the test period)

| Model | Threshold | clean | insert | delete | synonym | split | merge | unseen | order |
|---|---|---|---|---|---|---|---|---|---|
| driftsense | A0 | 0.980 | 0.978 | 0.980 | 0.980 | 0.979 | 0.513 | 0.090 | 0.967 |
| driftsense | A1 | 0.822 | 0.818 | 0.809 | 0.822 | 0.818 | 0.807 | 0.754 | 0.819 |
| driftsense | A1-shift | 0.982 | 0.980 | 0.981 | 0.981 | 0.982 | 0.621 | 0.093 | 0.969 |
| driftsense_aug | A0 | 0.981 | 0.797 | 0.913 | 0.785 | 0.874 | 0.841 | 0.812 | 0.973 |
| driftsense_aug | A1 | 0.809 | 0.789 | 0.789 | 0.798 | 0.796 | 0.804 | 0.771 | 0.807 |
| driftsense_aug | A1-shift | 0.982 | 0.833 | 0.943 | 0.798 | 0.889 | 0.826 | 0.823 | 0.974 |
