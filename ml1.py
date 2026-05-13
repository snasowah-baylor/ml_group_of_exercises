import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt2
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# Load the digits dataset
digits = load_digits()
print(digits.DESCR)
print(digits.data[4])
print(digits.target[4])

print(digits.data.shape)
print(digits.target.shape)

print("*" * 20)

import matplotlib.pyplot as plt

figure, axes = plt.subplots(nrows=4, ncols=6, figsize=(6, 4))

for item in zip(axes.ravel(), digits.images, digits.target):
    axes, image, target = item
    axes.imshow(image, cmap=plt.cm.gray_r)
    axes.set_xticks([])
    axes.set_yticks([])
    axes.set_title(target)

plt.tight_layout()
# plt.show()


data_train, data_test, target_train, target_test = train_test_split(
    digits.data, digits.target, random_state=11
)

from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier()
knn.fit(X=data_train, y=target_train)

predicted = knn.predict(X=data_test)
expected = target_test

print(predicted[:20])
print(expected[:20])

from sklearn.metrics import confusion_matrix

confusion = confusion_matrix(y_true=expected, y_pred=predicted)

print(confusion)

confusion_df = pd.DataFrame(confusion, index=range(10), columns=range(10))

figure = plt.figure(figsize=(7, 6))
axes = sns.heatmap(confusion_df, annot=True, cmap=plt.cm.nipy_spectral_r)
plt2.xlabel("Expected")
plt2.ylabel("Predicted")
plt2.show()
