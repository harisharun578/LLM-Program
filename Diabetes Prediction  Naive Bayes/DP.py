import csv 
import math 
import random 
def load_dataset(filename): 
    dataset = [] 
    with open(filename, 'r') as file: 
        reader = csv.reader(file) 
        next(reader)  # skip header 
        for row in reader: 
            row = [float(x) for x in row] 
            if row[0] < 5:   # Pregnancies < 5 
                dataset.append(row) 
    return dataset 
def split_dataset(dataset, ratio=0.8): 
    train_size = int(len(dataset) * ratio) 
    train = random.sample(dataset, train_size) 
    test = [x for x in dataset if x not in train] 
    return train, test 
 
def separate_by_class(dataset): 
    separated = {} 
    for row in dataset: 
        class_value = row[-1] 
        if class_value not in separated: 
            separated[class_value] = [] 
        separated[class_value].append(row) 
    return separated 

def mean(numbers): 
    return sum(numbers) / len(numbers) 

def stdev(numbers): 
    avg = mean(numbers) 
    variance = sum((x - avg) ** 2 for x in numbers) / (len(numbers) - 1) 
    return math.sqrt(variance) 

def summarize_dataset(dataset): 
    summaries = [(mean(col), stdev(col)) for col in zip(*dataset)] 
    del summaries[-1]  # remove Outcome column 
    return summaries 

def summarize_by_class(dataset): 
    separated = separate_by_class(dataset) 
    summaries = {} 
    for class_value, rows in separated.items(): 
        summaries[class_value] = summarize_dataset(rows) 
    return summaries 


def calculate_probability(x, mean, stdev): 
    if stdev == 0: 
        return 1 if x == mean else 0 
    exponent = math.exp(-((x - mean) ** 2 / (2 * stdev ** 2))) 
    return (1 / (math.sqrt(2 * math.pi) * stdev)) * exponent 

def calculate_class_probabilities(summaries, input_row): 
    probabilities = {} 
    for class_value, class_summaries in summaries.items(): 
        probabilities[class_value] = 1 
        for i in range(len(class_summaries)): 
            mean_, stdev_ = class_summaries[i] 
            x = input_row[i] 
            probabilities[class_value] *= calculate_probability(x, mean_, stdev_) 
    return probabilities 

def predict(summaries, input_row): 
    probabilities = calculate_class_probabilities(summaries, input_row) 
    best_label, best_prob = None, -1 
    for class_value, prob in probabilities.items(): 
        if best_label is None or prob > best_prob: 
            best_prob = prob 
            best_label = class_value 
    return best_label  
def get_accuracy(test_set, summaries): 
    correct = 0 
    for row in test_set: 
        output = predict(summaries, row) 
        if output == row[-1]: 
            correct += 1 
    return correct / len(test_set) * 100 

filename = r"C:\Users\shiva\OneDrive\Documents\diabetes_filtered.csv" 

dataset = load_dataset(filename) 

train_set, test_set = split_dataset(dataset) 

summaries = summarize_by_class(train_set) 

accuracy = get_accuracy(test_set, summaries) 

print("\nAccuracy: {:.2f}%".format(accuracy)) 

print("\nEnter patient details:") 

try: 
    pregnancies = float(input("Pregnancies (<5): ")) 
    glucose = float(input("Glucose level: ")) 
    bp = float(input("Blood Pressure: ")) 
    bmi = float(input("BMI: ")) 
    age = float(input("Age: ")) 
    family = input("Family History (yes/no): ").lower() 

    family = 1 if family == "yes" else 0 

    user_row = [pregnancies, glucose, bp, bmi, age, family] 

    result = predict(summaries, user_row) 

    if result == 1: 
        print("\nPrediction: Diabetic") 
    else: 
        print("\nPrediction: Not Diabetic") 

except: 
    print("Invalid input!")

Sample Output:
Accuracy: 85.00%

Enter patient details:
Pregnancies (<5): 2
Glucose level: 120
Blood Pressure: 70
BMI: 28.5
Age: 32
Family History (yes/no): yes

Prediction: Diabetic