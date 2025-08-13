

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris


iris = load_iris(as_frame=True)
df = iris.frame


print("Shape:", df.shape)
print("\nInfo:")
print(df.info())
print("\nDescribe:")
print(df.describe())


print("\nMissing values per column:")
print(df.isnull().sum())


df.to_csv("../data/iris_sample.csv", index=False)


sns.pairplot(df, hue="target")
plt.savefig("../data/pairplot.png")
plt.close()

corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.savefig("../data/corr_heatmap.png")
plt.close()

print("\nEDA completed. Charts saved in data/ folder.")
