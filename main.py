import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


titanic_data = pd.read_csv("dataset/train.csv")
# print(titanic_data.head())
# print(titanic_data.describe())

numeric_data = titanic_data.select_dtypes(include="number")
correlation = numeric_data.corr()
sns.heatmap(correlation,
            cmap="YlGnBu",
            annot=True)
plt.title("Titanic Dataset Correlation")
plt.show()