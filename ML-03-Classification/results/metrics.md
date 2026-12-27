พารามิเตอร์ที่ดีที่สุด: `{'criterion': 'entropy', 'max_depth': None, 'min_samples_leaf': 1}`

| ตัวชี้วัด | Baseline | Decision Tree |
|---|---|---|
| Accuracy | 0.8276 | 0.9598 |
| Precision (macro) | 0.1655 | 0.8311 |
| Recall (macro) | 0.2000 | 0.8362 |
| F1-score (macro) | 0.1811 | 0.8334 |

```
              precision    recall  f1-score   support

           N     0.9776    0.9787    0.9781     18118
           S     0.6950    0.6763    0.6855       556
           V     0.8964    0.8785    0.8873      1448
           F     0.6477    0.7037    0.6746       162
           Q     0.9388    0.9440    0.9414      1608

    accuracy                         0.9598     21892
   macro avg     0.8311    0.8362    0.8334     21892
weighted avg     0.9597    0.9598    0.9597     21892
```

![Confusion matrix](figures/confusion_matrix.png)

![Decision tree](figures/decision_tree.png)