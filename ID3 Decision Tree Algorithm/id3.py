import math
import numpy as np
import pandas as pd

file_path = "PlayTennis.csv"  
df = pd.read_csv(id3.csv)

def entropy(target_col):
    elements, counts = np.unique(target_col, return_counts=True)
    entropy_val = 0
    for i in range(len(elements)):
        prob = counts[i] / sum(counts)
        entropy_val += -prob * math.log2(prob)
    return entropy_val

def info_gain(data, split_attribute, target_attribute):
    total_entropy = entropy(data[target_attribute])
    vals, counts = np.unique(data[split_attribute], return_counts=True)
    weighted_entropy = 0

    for i in range(len(vals)):
        subset = data[data[split_attribute] == vals[i]]
        weighted_entropy += (counts[i] / sum(counts)) * entropy(subset[target_attribute])

    return total_entropy - weighted_entropy

def ID3(data, original_data, features, target_attribute, parent_node_class=None):

    if len(np.unique(data[target_attribute])) <= 1:
        return np.unique(data[target_attribute])[0]

    elif len(data) == 0:
        return np.unique(original_data[target_attribute])[np.argmax(
            np.unique(original_data[target_attribute], return_counts=True)[1])]

    elif len(features) == 0:
        return parent_node_class

    else:
        parent_node_class = np.unique(data[target_attribute])[np.argmax(
            np.unique(data[target_attribute], return_counts=True)[1])]

        gains = [info_gain(data, feature, target_attribute) for feature in features]
        best_feature = features[np.argmax(gains)]

        tree = {best_feature: {}}

        features = [f for f in features if f != best_feature]

        for value in np.unique(data[best_feature]):
            sub_data = data[data[best_feature] == value]
            subtree = ID3(sub_data, original_data, features, target_attribute, parent_node_class)
            tree[best_feature][value] = subtree

        return tree

def predict(query, tree):
    for key in list(query.keys()):
        if key in tree:
            result = tree[key][query[key]]
            if isinstance(result, dict):
                return predict(query, result)
            else:
                return result

features = df.columns[:-1]
tree = ID3(df, df, features.tolist(), df.columns[-1])

print("\nGenerated Decision Tree:")
print(tree)

print("\nEnter conditions to check if we should Play Tennis:")
query = {}

for col in features:
    value = input(f"{col}: ").strip().capitalize()
    query[col] = value

result = predict(query, tree)
print("\nFinal Decision:", result)

Sample Input:
Outlook: Sunny
Temperature: Cool
Humidity: Normal
Wind: Strong

Sample Output:
Generated Decision Tree:
{'Outlook': {'Sunny': {'Humidity': {'High': 'No', 'Normal': 'Yes'}}, 'Overcast': 'Yes', 'Rain': {'Wind': {'Weak': 'Yes', 'Strong': 'No'}}}}
Final Decision: Yes