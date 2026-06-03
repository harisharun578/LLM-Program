import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

data = {
    'message': [
        'I love this sandwich',
        'This is an amazing place',
        'I feel very good about these beers',
        'This is my best work',
        'What an awesome view',
        'I do not like this restaurant',
        'I am tired of this stuff',
        "I can't deal with this",
        'He is my sworn enemy',
        'My boss is horrible',
        'This is an awesome place',
        'I do not like the taste of this juice',
        'I love to dance',
        'I am sick and tired of this place',
        'What a great holiday',
        'That is a bad locality to stay',
        'We will have good fun tomorrow',
        "I went to my enemy's house today"
    ],
    'label': [
        'pos','pos','pos','pos','pos',
        'neg','neg','neg','neg','neg',
        'pos','neg','pos','neg','pos',
        'neg','pos','neg'
    ]
}

df = pd.DataFrame(data)

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

df['labelnum'] = df['label'].map({'pos': 1, 'neg': 0})

X = df['message']
y = df['labelnum']

cv = CountVectorizer()
X_vector = cv.fit_transform(X)

model = MultinomialNB()
model.fit(X_vector, y)

print("\nEnter a message to classify:")
user_input = input()

user_vector = cv.transform([user_input])

prediction = model.predict(user_vector)

if prediction[0] == 1:
    print("\nResult: Positive")
else:
    print("\nResult: Negative")
Sample Input:
Enter a message to classify:
I love this place

Sample Output:
Result: Positive