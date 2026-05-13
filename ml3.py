from datasets import load_dataset
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

dataset = load_dataset("scikit-learn/auto-mpg")
train_data = dataset["train"]

data_dict = train_data.to_dict()
print(data_dict.keys())

y = data_dict["mpg"]
x = data_dict["weight"]

plt.figure(figsize=(7, 4))
plt.scatter(x, y, alpha=0.4)
plt.title("MPG vs Weight")
plt.xlabel("Weight")
plt.ylabel("MPG")
plt.tight_layout()
# plt.show()

x = []
num_rows = len(y)
for i in range(num_rows):
    row = [
        data_dict["cylinders"][i],
        data_dict["displacement"][i],
        int(data_dict["horsepower"][i] if data_dict["horsepower"][i] != "?" else 0),
        data_dict["acceleration"][i],
        data_dict["model year"][i],
    ]

    x.append(row)
    print(f"Row {i}: {row} ")

x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=42)

model = LinearRegression()
model.fit(X=x_train, y=y_train)
predicted = model.predict(X=x_test)

plt.figure(figsize=(6, 6))
plt.scatter(y_test, predicted, alpha=0.4)
plt.title("Actual vs Predicted MPG")
plt.xlabel("Actual MPG")
plt.ylabel("Predicted MPG")
plt.tight_layout
plt.show()

print("\n Sample Predictions:")

for i in range(10):
    print(f" Actual: {y_test[i]:.2f},    Predicted: {predicted[i]:.2f}")
