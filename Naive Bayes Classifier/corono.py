import pandas as pd  
data = pd.read_csv("COVID.csv") 

data.columns = data.columns.str.strip().str.lower() 


for col in data.columns: 
    data[col] = data[col].astype(str).str.strip().str.lower() 

total = len(data) 

p_positive = len(data[data["covid_diagnosis"] == "positive"]) / total 
p_negative = len(data[data["covid_diagnosis"] == "negative"]) / total 

def likelihood(feature, value, diagnosis): 
    subset = data[data["covid_diagnosis"] == diagnosis] 
    count = len(subset[subset[feature] == value]) 
    return (count + 1) / (len(subset) + 2) 

print("\nEnter Symptoms (yes/no)") 
fever = input("Fever: ").lower() 
cough = input("Cough: ").lower() 
loss = input("Loss_of_Sense: ").lower() 
body = input("Body_Pain: ").lower() 
breath = input("Breathing_Issue: ").lower() 

# Naive Bayes calculation 
p_pos = p_positive * \
    likelihood("fever", fever, "positive") * \
    likelihood("cough", cough, "positive") * \
    likelihood("loss_of_sense", loss, "positive") * \
    likelihood("body_pain", body, "positive") * \
    likelihood("breathing_issue", breath, "positive") 

p_neg = p_negative * \
    likelihood("fever", fever, "negative") * \
    likelihood("cough", cough, "negative") * \
    likelihood("loss_of_sense", loss, "negative") * \
    likelihood("body_pain", body, "negative") * \
    likelihood("breathing_issue", breath, "negative") 

total_prob = p_pos + p_neg 
p_pos = p_pos / total_prob 
p_neg = p_neg / total_prob 

print("\nPrediction Results") 
print("Probability COVID Positive:", round(p_pos, 3)) 
print("Probability COVID Negative:", round(p_neg, 3)) 

if p_pos > p_neg: 
    print("Final Diagnosis: COVID Positive") 
else: 
    print("Final Diagnosis: COVID Negative")

Sample Input:
Enter Symptoms (yes/no) 
Fever: yes 
Cough: yes 
Loss_of_Sense: yes 
Body_Pain: yes 
Breathing_Issue: yes

Sample Output:
Prediction Results: 
Probability COVID Positive: 0.857 
Probability COVID Negative: 0.143 
Final Diagnosis: COVID Positive