
from sklearn.datasets import load_iris
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier

# Step 1: Load dataset
iris = load_iris()

# Step 2: Create DataFrame
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Step 3: Add species
df["Species"] = iris.target

# Step 4: Create graph
plt.scatter(
    df["sepal length (cm)"],
    df["petal length (cm)"]
)

# Step 5: Add labels
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.title("Iris Flower Measurements")

# Step 6: Show graph
plt.show()
# Step 7: Separate input and output

X = iris.data
y = iris.target

print("Input Data:")
print(X[:5])

print("\nOutput Data:")
print(y[:5])
# Step 8: Split the dataset

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Print the dataset sizes

print("Total Flowers:", len(X))

print("Training Flowers:", len(X_train))

print("Testing Flowers:", len(X_test))
# Step 8: Split dataset

from sklearn.model_selection import train_test_split

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Total Flowers:", len(X))
print("Training Flowers:", len(X_train))
print("Testing Flowers:", len(X_test))

# Step 9: Import Machine Learning model

from sklearn.linear_model import LogisticRegression

# Create the model
model = LogisticRegression(max_iter=200)

# Train the model
model.fit(X_train, y_train)

print("Model Training Completed!")
# Step 10: Predict flower species

prediction = model.predict(X_test)

print("Predicted Species:")
print(prediction)

print("Actual Species:")
print(y_test)
# Step 11: Calculate Accuracy

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, prediction)

print("Model Accuracy:", accuracy * 100, "%")

# Step 12: Confusion Matrix

from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Calculate confusion matrix
cm = confusion_matrix(y_test, prediction)

# Display confusion matrix
sns.heatmap(
    cm,
    annot=True,
    cmap="Blues",
    fmt="d",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.title("Iris Confusion Matrix")

plt.show()
# Step 13: Decision Tree Model

dt_model = DecisionTreeClassifier(random_state=42)

# Train Decision Tree
dt_model.fit(X_train, y_train)

print("Decision Tree Training Completed!")
# Predict using Decision Tree

dt_prediction = dt_model.predict(X_test)

# Calculate accuracy

dt_accuracy = accuracy_score(y_test, dt_prediction)

print("Decision Tree Accuracy:", dt_accuracy * 100, "%")

# Step 14: Manual Flower Prediction

print("\nEnter Flower Measurements")

sepal_length = float(input("Enter Sepal Length: "))
sepal_width = float(input("Enter Sepal Width: "))
petal_length = float(input("Enter Petal Length: "))
petal_width = float(input("Enter Petal Width: "))

# Create input data
new_flower = [[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]]

# Predict flower species
result = model.predict(new_flower)

# Show result
flower_name = iris.target_names[result[0]]

print("Predicted Flower Species:", flower_name)

