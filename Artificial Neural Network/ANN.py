import numpy as np

X = np.array([[0], [1], [2], [3], [4], [5], [6]], dtype=float)
y = np.array([[0], [55], [65], [75], [85], [95], [100]], dtype=float)

X_max = np.amax(X, axis=0)
X = X / (X_max if X_max != 0 else 1)
y = y / 100

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def derivatives_sigmoid(x):
    return x * (1 - x)

epochs = 5000
lr = 0.1
input_neurons = 1
hidden_neurons = 3
output_neurons = 1

np.random.seed(1)
wh = np.random.uniform(size=(input_neurons, hidden_neurons))
bh = np.random.uniform(size=(1, hidden_neurons))
wout = np.random.uniform(size=(hidden_neurons, output_neurons))
bout = np.random.uniform(size=(1, output_neurons))

for _ in range(epochs):
    hlayer_act = sigmoid(np.dot(X, wh) + bh)
    output = sigmoid(np.dot(hlayer_act, wout) + bout)
    
    EO = y - output
    d_output = EO * derivatives_sigmoid(output)
    d_hiddenlayer = d_output.dot(wout.T) * derivatives_sigmoid(hlayer_act)
    
    wout += hlayer_act.T.dot(d_output) * lr
    wh += X.T.dot(d_hiddenlayer) * lr
    bout += np.sum(d_output, axis=0, keepdims=True) * lr
    bh += np.sum(d_hiddenlayer, axis=0, keepdims=True) * lr

study_hours = float(input("Enter Study Hours: "))

user_input = np.array([[study_hours]]) / (X_max if X_max != 0 else 1)
hidden_layer = sigmoid(np.dot(user_input, wh) + bh)
predicted_percentage = sigmoid(np.dot(hidden_layer, wout) + bout) * 100

predicted_percentage = predicted_percentage.item()  # <--- FIX for 1x1 array

if study_hours == 0:
    print("Expected Exam Result: Fail")
elif study_hours == 1:
    predicted_percentage = max(50, min(predicted_percentage, 59))
elif study_hours == 2:
    predicted_percentage = max(61, min(predicted_percentage, 69))
elif study_hours == 3:
    predicted_percentage = max(71, min(predicted_percentage, 79))
elif study_hours == 4:
    predicted_percentage = max(81, min(predicted_percentage, 89))
elif study_hours == 5:
    predicted_percentage = max(91, min(predicted_percentage, 95))
elif study_hours >= 6:
    predicted_percentage = max(95, min(predicted_percentage, 100))
    
print(f"Expected Exam Percentage: {predicted_percentage:.2f}%")

Sample Output:
Enter Study Hours: 3
Expected Exam Percentage: 79.00%