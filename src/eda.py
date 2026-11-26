# src/eda.py
import pandas as pd
import numpy as np

# ---- 1. Load the data ----
# The raw file has no header row, so we supply the column names.
cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']

df = pd.read_csv('data/pima-indians-diabetes.csv', header=None, names=cols)

print("=" * 60)
print("SHAPE:", df.shape)
print("=" * 60)

# ---- 2. Basic info ----
print("\nDTYPES:\n", df.dtypes)
print("\nSUMMARY STATS:\n", df.describe().T)

# ---- 3. Class balance ----
print("\nCLASS BALANCE (Outcome):")
print(df['Outcome'].value_counts(normalize=True).round(3))

# ---- 4. Find invalid zeros ----
# For these columns, a value of 0 is physiologically impossible.
# (A living person cannot have 0 glucose or 0 BMI.)
invalid_zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

print("\nCOUNT OF INVALID ZEROS (should be missing):")
for col in invalid_zero_cols:
    zero_count = (df[col] == 0).sum()
    pct = zero_count / len(df) * 100
    print(f"  {col:20s}: {zero_count:3d} zeros  ({pct:5.1f}%)")

# ---- 5. Replace zeros with NaN and recount ----
df[invalid_zero_cols] = df[invalid_zero_cols].replace(0, np.nan)

print("\nMISSING VALUES AFTER REPLACING 0 -> NaN:")
print(df[invalid_zero_cols].isnull().sum())

# ---- 6. Quick correlation with the target ----
print("\nCORRELATION WITH OUTCOME:")
print(df.corr()['Outcome'].sort_values(ascending=False).round(3))