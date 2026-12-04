# Model Comparison Report

| model | accuracy | precision | recall | f1 | train_time_min | val_acc_final | train_acc_final | generalisation_gap |
|---|---|---|---|---|---|---|---|---|
| efficientnetb0 | 0.986 | 0.9892 | 0.9787 | 0.984 | 5.0 | 0.9864 | 0.9884 | 0.002 |
| mobilenetv2 | 0.9814 | 0.9787 | 0.9787 | 0.9787 | 3.8 | 0.9774 | 0.9906 | 0.0132 |
| resnet50 | 0.9814 | 0.9787 | 0.9787 | 0.9787 | 7.2 | 0.9887 | 0.9974 | 0.0087 |
| custom_cnn | 0.8 | 0.8923 | 0.617 | 0.7296 | 3.1 | 0.7919 | 0.7908 | -0.0011 |

- **Best model (highest test F1, then accuracy):** efficientnetb0 - accuracy 0.9860, F1 0.9840
- **Fastest to train:** custom_cnn (3.1 min)
- **Smallest train/validation accuracy gap (generalisation):** custom_cnn (-0.0011)
- Train accuracy is measured with augmentation active, so a small negative gap is normal.
- Selected for Streamlit deployment: `models/best_classifier.keras` (efficientnetb0)