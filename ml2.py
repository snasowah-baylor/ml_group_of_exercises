from sklearn.datasets import fetch_california_housing

cali = fetch_california_housing()

print(cali.DESCR)
print(cali.target.shape)
print(cali.feature_names)


# Import pandas and use to
import pandas as pd

pd.set_option("display.precision", 2)
pd.set_option("display.max_columns", 9)
pd.set_option("display.width", NONE)

cali_df = pd.DataFrame(cali.data, columns=cali.feature_names)
cali_df["MedHouseValue"] = pd.Series(cali.target)

print(cali_df.head())
print(cali_df.describe())


# Set sample size to use
sample_df = cali_df.samle(frac=0.1, random_state=17)

# Import modules to use
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(font_scale=2)
