import numpy as np
import pandas as pd

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk

# Download required NLTK files
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

from gensim.models import Word2Vec

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


# ==========================================
# MOVIE DATASET
# ==========================================

data = {

    'query': [

        # Recommendation
        "recommend action movies",
        "best comedy films",
        "suggest horror movies",
        "good thriller movies",
        "top romantic movies",
        "movies like avengers",
        "show sci fi movies",
        "best animation movies",
        "family movies to watch",
        "popular adventure movies",

        # Movie Info
        "latest marvel movie",
        "movie release date",
        "who is the hero",
        "movie cast details",
        "who directed inception",
        "tell me about avatar",
        "movie rating",
        "story of titanic",
        "budget of the movie",
        "movie duration",

        # Ticket Booking
        "book movie tickets",
        "reserve seats",
        "ticket booking",
        "buy cinema tickets",
        "book two tickets",
        "movie ticket reservation",
        "confirm my booking",
        "book tickets for avengers",
        "seat availability",
        "ticket price",

        # Ticket Cancellation
        "cancel my ticket",
        "refund movie ticket",
        "cancel booking",
        "ticket cancellation",
        "return my ticket",
        "cancel cinema booking",
        "booking refund",
        "stop my reservation",
        "movie booking cancellation",
        "cancel reserved seats",

        # Greetings
        "hello",
        "hi",
        "good evening",
        "hey there",
        "how are you",
        "good morning",
        "nice to meet you",
        "welcome",
        "greetings",
        "what's up"
    ],


    'intent': [

        # Recommendation
        "Recommendation","Recommendation","Recommendation","Recommendation","Recommendation",
        "Recommendation","Recommendation","Recommendation","Recommendation","Recommendation",

        # Movie Info
        "Movie_Info","Movie_Info","Movie_Info","Movie_Info","Movie_Info",
        "Movie_Info","Movie_Info","Movie_Info","Movie_Info","Movie_Info",

        # Ticket Booking
        "Ticket_Booking","Ticket_Booking","Ticket_Booking","Ticket_Booking","Ticket_Booking",
        "Ticket_Booking","Ticket_Booking","Ticket_Booking","Ticket_Booking","Ticket_Booking",

        # Ticket Cancellation
        "Ticket_Cancellation","Ticket_Cancellation","Ticket_Cancellation","Ticket_Cancellation","Ticket_Cancellation",
        "Ticket_Cancellation","Ticket_Cancellation","Ticket_Cancellation","Ticket_Cancellation","Ticket_Cancellation",

        # Greetings
        "Greeting","Greeting","Greeting","Greeting","Greeting",
        "Greeting","Greeting","Greeting","Greeting","Greeting"
    ]
}


# ==========================================
# CREATE DATAFRAME
# ==========================================

df = pd.DataFrame(data)

print("\nDATASET:\n")
print(df)


# ==========================================
# STOPWORDS
# ==========================================

stop_words = set(stopwords.words('english'))


# ==========================================
# TOKENIZATION + STOPWORD REMOVAL
# ==========================================

df['tokens'] = df['query'].apply(

    lambda x: [

        word

        for word in word_tokenize(x.lower())

        if word not in stop_words
    ]
)

print("\nTOKENIZED DATA:\n")
print(df['tokens'])


# ==========================================
# SAMPLE CORPUS FOR WORD2VEC
# ==========================================

sample_corpus = [

    "Movies are a great source of entertainment.",

    "Action movies have exciting fight scenes.",

    "Comedy films make people laugh.",

    "Horror movies can be scary and thrilling.",

    "Cinema tickets can be booked online.",

    "People enjoy watching movies with family.",

    "Movie reviews help viewers decide what to watch.",

    "Booking tickets online is very convenient."
]


# ==========================================
# TOKENIZE CORPUS
# ==========================================

tokenized_sentences = [

    word_tokenize(sentence.lower())

    for sentence in sample_corpus
]


# ==========================================
# TRAIN WORD2VEC MODEL
# ==========================================

VECTOR_SIZE = 100

model = Word2Vec(

    tokenized_sentences,

    vector_size=VECTOR_SIZE,

    window=3,

    min_count=1,

    sg=0
)

print("\nWord2Vec Model Trained Successfully")


# ==========================================
# SENTENCE VECTORIZER FUNCTION
# ==========================================

def sentence_vectorizer(word_tokens, model, vec_size):

    vecs = [

        model.wv[word]

        for word in word_tokens

        if word in model.wv.key_to_index
    ]

    if len(vecs) == 0:

        return np.zeros(vec_size)

    return np.mean(vecs, axis=0)


# ==========================================
# CREATE INPUT FEATURES
# ==========================================

X = np.array([

    sentence_vectorizer(tokens, model, VECTOR_SIZE)

    for tokens in df['tokens']
])

y = df['intent']


# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.3,

    random_state=42
)


# ==========================================
# TRAIN SVM MODEL
# ==========================================

svc_model = SVC(kernel='linear')

svc_model.fit(X_train, y_train)

print("\nSVM Model Trained Successfully")


# ==========================================
# TEST MODEL
# ==========================================

y_pred = svc_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)


# ==========================================
# TEST NEW QUERY
# ==========================================

new_query = "book tickets for batman movie"

new_tokens = [

    word

    for word in word_tokenize(new_query.lower())

    if word not in stop_words
]

newX = sentence_vectorizer(

    new_tokens,

    model,

    VECTOR_SIZE

).reshape(1, -1)


pred = svc_model.predict(newX)

print("\nNew Query:", new_query)

print("Predicted Intent:", pred[0])