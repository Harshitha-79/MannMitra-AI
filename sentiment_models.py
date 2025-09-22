from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

# Public, free emotion detection model
MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

# Create emotion classifier pipeline
emotion_classifier = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer,
    return_all_scores=True
)

def analyze_emotion(text: str):
    """
    Analyze the given text and return top 3 detected emotions with their scores.
    """
    # Analyze only the current input
    results = emotion_classifier(text)
    # Sort by score descending
    sorted_results = sorted(results[0], key=lambda x: x['score'], reverse=True)
    # Return top 3 emotions
    return sorted_results[:3]

# Map detected emotions to short micro-interventions
emotion_to_intervention = {
    "joy": "Keep enjoying the positive vibes! ✨",
    "anger": "Try grounding or breathing exercises 🧘",
    "fear": "Focus on the present moment 🌱",
    "sadness": "Take deep breaths or short mindfulness exercise 🌬️",
    "surprise": "Reflect calmly on what happened 🤔",
    "disgust": "Pause and breathe 🧘",
    "neutral": "Observe your feelings mindfully 🧘",
    "trust": "Think positively and acknowledge your support network 🌟",
    "anticipation": "Plan achievable steps for your goals 🚀",
    "love": "Connect with someone you care for 💖",
    "remorse": "Reflect on lessons learned 🌱",
    "optimism": "Set small goals to channel positivity ✨",
    # Add others if needed
}

def get_top_intervention(text: str):
    """
    Returns the top detected emotion and suggested micro-intervention.
    """
    top_emotions = analyze_emotion(text)
    top_emotion = top_emotions[0]['label']
    top_score = top_emotions[0]['score']
    intervention = emotion_to_intervention.get(top_emotion, "Take a moment to breathe 🌬️")
    
    return {
        "top_emotion": top_emotion,
        "score": top_score,
        "intervention": intervention,
        "top_3_emotions": top_emotions
    }
