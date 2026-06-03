import math
import csv
import sys
from collections import Counter

data = []

file_path = "KNN.csv"
try:
    with open(file_path, "r") as file:
        reader = csv.reader(file)
        next(reader)  # skip header
        
        for row in reader:
            if len(row) < 3:
                continue
            try:
                x = float(row[0].strip())
                y = float(row[1].strip())
                label = row[2].strip()
                data.append([x, y, label])
            except:
                continue

except:
    print("Error reading file")
    sys.exit()

def distance(a, b):
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)

def knn(train, test, k):
    dists = []
    for row in train:
        d = distance(test, row)
        dists.append((d, row[2]))
    dists.sort()
    neighbors = dists[:k]
    labels = [n[1] for n in neighbors]
    return Counter(labels).most_common(1)[0][0]

train = []
test = None

for row in data:
    if row[2] == "?" or row[2] == "":
        test = row
    else:
        train.append(row)

x = float(input("Enter Sepal Length: "))
y = float(input("Enter Sepal Width: "))
test = [x, y, "?"]

k = int(math.sqrt(len(train)))
if k % 2 == 0:
    k += 1  # make k odd to avoid tie

result = knn(train, test, k)
print("\nPredicted Species:", result)

correct = 0
wrong = 0

for i in range(len(train)):
    temp_test = train[i]
    temp_train = train[:i] + train[i+1:]
    pred = knn(temp_train, temp_test, k)
    if pred == temp_test[2]:
        correct += 1
    else:
        wrong += 1

accuracy = (correct / (correct + wrong)) * 100
print("Correct:", correct)
print("Wrong:", wrong)
print("Accuracy:", accuracy, "%")

Sample Input:
Enter Sepal Length: 5.2
Enter Sepal Width: 3.0
Sample Output:
Predicted Species: Setosa
Correct: 13
Wrong: 4
Accuracy: 76.47058823529412 %