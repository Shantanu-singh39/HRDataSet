# Employee Performance Analysis (Linear & Logistic Regression)

**Dataset:** HRDataset_v14.csv (311 employees, 36 columns)

## What this project does
1. Cleans and explores the data
2. Makes 13 charts with Matplotlib and Seaborn (saved in `charts/`)
3. **Linear Regression** predicts employee salary (R² about 0.40)
4. **Logistic Regression** predicts whether an employee left (accuracy about 56%)

## How to run
```
pip install pandas numpy matplotlib seaborn scikit-learn
python employee_analysis.py
```
Keep `HRDataset_v14.csv` in the same folder as the script. The script also works in
VS Code / Jupyter, since each `# %%` marks a cell.

## Results
| Model | Target | Result |
|---|---|---|
| Linear Regression | Salary | R² 0.40, MAE about $13,200 |
| Logistic Regression | Termd (left company) | Accuracy 56%, Recall 57% |

Department is the strongest driver of salary. Attrition is hard to predict with the
available columns, which is an honest finding to discuss in your viva.
