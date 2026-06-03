import pandas as pd

print("INSTRUCTION:")
print("Give the input as given in the training dataset, That is first letter caps and followed by small case.")

def is_consistent(hypothesis, example):
    for i in range(len(hypothesis)):
        if hypothesis[i] != "?" and hypothesis[i] != example[i]:
            return False
    return True

def minimal_generalization(h, example):
    new_h = h.copy()
    for i in range(len(h)):
        if h[i] == "0":
            new_h[i] = example[i]
        elif h[i] != example[i]:
            new_h[i] = "?"
    return new_h

def minimal_specializations(h, example, domains):
    specializations = []

    for i in range(len(h)):
        if h[i] == "?":
            for value in domains[i]:
                if value != example[i]:
                    new_h = h.copy()
                    new_h[i] = value
                    specializations.append(new_h)

        elif h[i] != "0":
            new_h = h.copy()
            new_h[i] = "0"
            specializations.append(new_h)

    return specializations


def candidate_elimination(concepts, target, domains):

    S = [["0"] * len(concepts[0])]
    G = [["?"] * len(concepts[0])]

    for i, example in enumerate(concepts):

        if target[i] == "Yes":

            G = [g for g in G if is_consistent(g, example)]

            new_S = []
            for s in S:
                if not is_consistent(s, example):
                    generalized = minimal_generalization(s, example)
                    new_S.append(generalized)
                else:
                    new_S.append(s)
            S = new_S

        else:

            S = [s for s in S if not is_consistent(s, example)]

            new_G = []
            for g in G:
                if is_consistent(g, example):
                    specializations = minimal_specializations(g, example, domains)
                    new_G.extend(specializations)
                else:
                    new_G.append(g)
            G = new_G
    return S, G

file_path = "Enjoy_sports.csv"
df = pd.read_csv(dataset.csv)

concepts = df.iloc[:, :-1].values.tolist()
target = df.iloc[:, -1].values.tolist()

attributes = df.columns[:-1]

domains = []
for col in df.columns[:-1]:
    domains.append(list(df[col].unique()))
# TRAIN MODEL
S_final, G_final = candidate_elimination(concepts, target, domains)

user_input = []

for name in attributes:
    value = input(f"{name}: ").strip().capitalize()
    user_input.append(value)

result = "No"
for s in S_final:
    if is_consistent(s, user_input):
        result = "Yes"
        break
print("Result:", result)

Sample Input:
Outlook: Sunny
Temperature: Hot
Humidity: High
Wind: Weak
Sample Output:
Result: No