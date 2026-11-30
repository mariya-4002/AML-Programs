# Stochastic Gradient Descent (SGD)
# Simple Linear Regression

# Dataset
x = [1, 2, 3, 4]
y = [2, 4, 6, 8]

# Initial parameters
w = 0
b = 0
learning_rate = 0.01

n = len(x)

# Initial cost
initial_cost = 0

for i in range(n):
    y_pred = w * x[i] + b
    initial_cost += (y[i] - y_pred) ** 2

initial_cost = initial_cost / n

print("Initial Cost:", initial_cost)

# Stochastic Gradient Descent
for i in range(n):

    # Prediction
    y_pred = w * x[i] + b

    # Error
    error = y[i] - y_pred

    # Update weight and bias
    w = w + 2 * learning_rate * x[i] * error
    b = b + 2 * learning_rate * error

    print(f"After data point {i+1}:")
    print("Weight:", w)
    print("Bias:", b)

# Final predictions
print("\nFinal Model:")
print("y =", w, "* x +", b)

print("\nFinal Predictions:")

final_cost = 0

for i in range(n):
    y_pred = w * x[i] + b
    print("Actual:", y[i], "Predicted:", round(y_pred, 6))

    final_cost += (y[i] - y_pred) ** 2

final_cost = final_cost / n

print("\nInitial Cost:", initial_cost)
print("Final Cost:", final_cost)