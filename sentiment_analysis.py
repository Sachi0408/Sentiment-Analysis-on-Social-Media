import numpy as np
import pandas as pd
import re

from sklearn.model_selection import train_test_split

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# --------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------
data = pd.read_csv("dataset/Twitter_Data.csv")

# Keep required columns
data = data[['clean_text', 'category']]

# Rename columns
data.rename(columns={
    'clean_text': 'text',
    'category': 'sentiment'
}, inplace=True)

# Drop missing values
data.dropna(inplace=True)

# Map sentiment labels: -1,0,1 → 0,1,2
data['sentiment'] = data['sentiment'].map({
    -1: 0,   # Negative
     0: 1,   # Neutral
     1: 2    # Positive
})

# --------------------------------------------------
# 2. Train-Test Split
# --------------------------------------------------
X = data['text']
y = data['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------
# 3. Tokenization & Padding
# --------------------------------------------------
VOCAB_SIZE = 10000
MAX_LENGTH = 100

tokenizer = Tokenizer(num_words=VOCAB_SIZE)
tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_LENGTH)
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_LENGTH)

# --------------------------------------------------
# 4. Build LSTM Model
# --------------------------------------------------
model = Sequential([
    Embedding(VOCAB_SIZE, 128, input_length=MAX_LENGTH),
    LSTM(128),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dense(3, activation='softmax')
])

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer=Adam(learning_rate=0.001),
    metrics=['accuracy']
)

model.summary()

# --------------------------------------------------
# 5. Train Model
# --------------------------------------------------
history = model.fit(
    X_train_pad,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2
)

# --------------------------------------------------
# 6. Evaluate Model
# --------------------------------------------------
loss, accuracy = model.evaluate(X_test_pad, y_test)
print("Test Accuracy:", accuracy)

# --------------------------------------------------
# 7. Save Model
# --------------------------------------------------
model.save("model.h5")

# --------------------------------------------------
# 8. Predict Function
# --------------------------------------------------
def predict_sentiment(text):
    seq = tokenizer.texts_to_sequences([text])
    pad = pad_sequences(seq, maxlen=MAX_LENGTH)
    pred = np.argmax(model.predict(pad))

    if pred == 0:
        return "Negative"
    elif pred == 1:
        return "Neutral"
    else:
        return "Positive"

# --------------------------------------------------
# 9. Test Predictions
# --------------------------------------------------
print(predict_sentiment("I love this product, amazing experience"))
print(predict_sentiment("This is the worst service ever"))
print(predict_sentiment("The product is okay, nothing special"))
