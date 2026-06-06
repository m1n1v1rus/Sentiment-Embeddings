import gradio as gr
import pandas as pd
import os
from sentence_transformers import SentenceTransformer
from sklearn.svm import SVC
import joblib

# Paths
DATA_PATH = "data/Tweets.csv"
MODEL_PATH = "svm_model.pkl"

print("Loading Sentence Transformer...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        print("Loading saved model...")
        return joblib.load(MODEL_PATH)
    
    print("No saved model found. Training a quick model on a subset of data for demonstration...")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Please ensure the data directory exists.")
        
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=['text', 'sentiment'])
    
    # Take a sample to keep training fast for the demo
    df_sample = df.sample(n=min(2000, len(df)), random_state=42)
    
    print("Encoding texts...")
    X = embedder.encode(df_sample['text'].tolist(), show_progress_bar=True)
    y = df_sample['sentiment'].tolist()
    
    print("Training SVM...")
    model = SVC(kernel='rbf', probability=True)
    model.fit(X, y)
    
    print("Saving model...")
    joblib.dump(model, MODEL_PATH)
    return model

classifier = load_or_train_model()

def predict_sentiment(text):
    if not text.strip():
        return {"neutral": 1.0}
    
    emb = embedder.encode([text])
    probs = classifier.predict_proba(emb)[0]
    
    classes = classifier.classes_
    prob_dict = {str(classes[i]).capitalize(): float(probs[i]) for i in range(len(classes))}
    
    return prob_dict

demo = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(lines=3, placeholder="Enter a tweet or sentence here...", label="Input Text"),
    outputs=gr.Label(num_top_classes=3, label="Predicted Sentiment"),
    title="🐦 Twitter Sentiment Analysis",
    description="Analyze the sentiment of your tweets using `all-MiniLM-L6-v2` embeddings and an SVM classifier! Try typing a positive, negative, or neutral sentence.",
    examples=[
        ["I absolutely love the new design, it's fantastic!"],
        ["My boss is bullying me... this is terrible."],
        ["I am going to the store to buy some groceries."]
    ]
)

if __name__ == "__main__":
    demo.launch(share=False)
