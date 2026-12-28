| Dataset | Model | CV accuracy (mean ± std) | 95% CI |
|---|---|---|---|
| breast_cancer | random_forest | 0.9543 ± 0.0168 | [0.9335, 0.9752] |
| breast_cancer | logistic_regression | 0.9737 ± 0.0186 | [0.9506, 0.9968] |
| breast_cancer | pytorch_mlp | 0.9719 ± 0.0144 | [0.954, 0.9898] |
| wine | random_forest | 0.9775 ± 0.0238 | [0.9479, 1.0] |
| wine | logistic_regression | 0.9833 ± 0.0152 | [0.9644, 1.0000] |
| wine | pytorch_mlp | 0.9833 ± 0.0152 | [0.9644, 1.0000] |

The best model on the breast_cancer dataset is logistic_regression with a mean accuracy of 0.9737 and a 95% CI of [0.9506, 0.9968]. The best model on the wine dataset is logistic_regression with a mean accuracy of 0.9833 and a 95% CI of [0.9644, 1.0000]. The best model on the wine dataset is also pytorch_mlp with the same mean accuracy and 95% CI as logistic_regression. The best model on the wine dataset is also random_forest with a mean accuracy of 0.9775 and a 95% CI of [0.9479, 1.0].
