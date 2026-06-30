# project2_eda.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Load cleaned data
df = pd.read_excel('Project1_Cleaned_Data_and_Reports.xlsx', sheet_name='Cleaned Data')

# Convert Date to datetime
df['Date'] = pd.to_datetime(df['Date'])

# ---- 1. Descriptive Statistics ----
numeric_cols = ['Quantity', 'UnitPrice', 'TotalPrice', 'ItemsInCart']
print(df[numeric_cols].describe().round(2))
print("\nMedian:\n", df[numeric_cols].median().round(2))

# ---- 2. Distribution & Outliers ----
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for i, col in enumerate(numeric_cols):
    row, col_idx = divmod(i, 2)
    sns.histplot(df[col], kde=True, ax=axes[row, col_idx])
    axes[row, col_idx].set_title(f'Distribution of {col}')
plt.tight_layout()
plt.savefig('distributions.png')
plt.show()

# IQR outliers
def detect_outliers_iqr(df, col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    return outliers, lower, upper

for col in numeric_cols:
    out, lo, hi = detect_outliers_iqr(df, col)
    print(f"{col}: {len(out)} outliers (bounds: {lo:.2f} - {hi:.2f})")

# ---- 3. Temporal Trends ----
df['YearMonth'] = df['Date'].dt.to_period('M')
monthly = df.groupby('YearMonth')['TotalPrice'].sum().reset_index()
monthly['YearMonth'] = monthly['YearMonth'].astype(str)
plt.figure(figsize=(14,6))
sns.lineplot(data=monthly, x='YearMonth', y='TotalPrice', marker='o')
plt.xticks(rotation=45)
plt.title('Monthly Total Sales')
plt.tight_layout()
plt.savefig('monthly_sales.png')
plt.show()

# ---- 4. Product Analysis ----
product_sales = df.groupby('Product').agg({'Quantity': 'sum', 'TotalPrice': 'sum'}).sort_values('Quantity', ascending=False)
print("\nTop Products by Quantity:\n", product_sales.head(10))
product_avg = df.groupby('Product')['TotalPrice'].mean().sort_values(ascending=False)
print("\nAverage Order Value by Product:\n", product_avg)

# ---- 5. Correlation ----
corr = df[numeric_cols].corr()
print("\nCorrelation Matrix:\n", corr.round(2))
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Heatmap')
plt.savefig('correlation.png')
plt.show()

# ---- 6. Status, Payment, Referral ----
print("\nOrder Status:\n", df['OrderStatus'].value_counts())
print("\nPayment Method:\n", df['PaymentMethod'].value_counts())
print("\nReferral Source:\n", df['ReferralSource'].value_counts())

# ---- 7. Coupon Analysis ----
coupon_avg = df.groupby(df['CouponCode'] != 'NONE')['TotalPrice'].mean()
print("\nAvg TotalPrice with/without coupon:\n", coupon_avg)

# ---- 8. Boxplot by Product for TotalPrice ----
plt.figure(figsize=(12,6))
sns.boxplot(data=df, x='Product', y='TotalPrice')
plt.xticks(rotation=45)
plt.title('TotalPrice Distribution by Product')
plt.tight_layout()
plt.savefig('boxplot_product.png')
plt.show()

print("\nEDA complete. All plots saved.")
