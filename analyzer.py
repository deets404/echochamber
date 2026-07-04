"""
EchoChamber - Block 2: The Brain
------------------------------------
Reads the two article text files produced by Block 1 (collector.py),
then:
  1. Runs Sentiment Analysis (positive/negative/neutral) on each article
  2. Runs Emotion Extraction (fear, anger, joy, etc.) on each article
  3. Converts both articles into sentence embeddings and computes
     Cosine Similarity -> Divergence Score

Run this AFTER collector.py has produced source1.txt and source2.txt.
"""

from transformers import pipeline
from sentence_transformers import SentenceTransformer, util


def load_article(filepath):
    """Reads a text file saved by collector.py and returns its content."""
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def analyze_sentiment(text, sentiment_pipeline):
    """
    Runs a pre-trained sentiment model on the text.
    Returns a label (POSITIVE/NEGATIVE) and a confidence score (0-1).
    """
    result = sentiment_pipeline(text[:512])[0]
    return result["label"], round(result["score"], 3)


def analyze_emotion(text, emotion_pipeline):
    """
    Runs a pre-trained emotion classifier on the text.
    Returns a dictionary of emotions and their confidence scores.
    """
    results = emotion_pipeline(text[:512])[0]
    return {r["label"]: round(r["score"], 3) for r in results}


def calculate_divergence(text1, text2, embedding_model):
    """
    Converts both articles into numerical vectors (embeddings) that
    capture their MEANING, and measures how similar those vectors
    are using Cosine Similarity. Divergence = 1 - similarity.
    """
    embedding1 = embedding_model.encode(text1, convert_to_tensor=True)
    embedding2 = embedding_model.encode(text2, convert_to_tensor=True)

    similarity = util.cos_sim(embedding1, embedding2).item()
    divergence_percent = round((1 - similarity) * 100, 2)

    return similarity, divergence_percent


def main():
    article1 = load_article("source1.txt")
    article2 = load_article("source2.txt")

    print("Loading models... (first run may take a minute)")

    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )

    emotion_pipeline = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None
    )

    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    label1, score1 = analyze_sentiment(article1, sentiment_pipeline)
    label2, score2 = analyze_sentiment(article2, sentiment_pipeline)

    emotions1 = analyze_emotion(article1, emotion_pipeline)
    emotions2 = analyze_emotion(article2, emotion_pipeline)

    similarity, divergence = calculate_divergence(
        article1, article2, embedding_model
    )

    print("\n" + "=" * 50)
    print("ECHOCHAMBER ANALYSIS REPORT")
    print("=" * 50)

    print(f"\nSource 1 Sentiment: {label1} ({score1})")
    print(f"Source 2 Sentiment: {label2} ({score2})")

    print(f"\nSource 1 Emotions: {emotions1}")
    print(f"Source 2 Emotions: {emotions2}")

    print(f"\nCosine Similarity: {round(similarity, 3)}")
    print(f"Divergence Score: {divergence}%")
    print("=" * 50)


if __name__ == "__main__":
    main()