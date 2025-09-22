# import streamlit as st
# from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

# # -------------------------------
# # Load sentiment/emotion model
# # -------------------------------
# MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"
# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

# emotion_classifier = pipeline(
#     "text-classification",
#     model=model,
#     tokenizer=tokenizer,
#     return_all_scores=True
# )

# # Map emotions to micro-interventions
# emotion_to_intervention = {
#     "joy": "Keep enjoying the positive vibes! ✨",
#     "anger": "Try grounding or breathing exercises 🧘",
#     "fear": "Focus on the present moment 🌱",
#     "sadness": "Take deep breaths or short mindfulness exercise 🌬️",
#     "surprise": "Reflect calmly on what happened 🤔",
#     "disgust": "Pause and breathe 🧘",
#     "neutral": "Observe your feelings mindfully 🧘",
#     "trust": "Think positively and acknowledge your support network 🌟",
#     "anticipation": "Plan achievable steps for your goals 🚀",
#     "love": "Connect with someone you care for 💖",
#     "remorse": "Reflect on lessons learned 🌱",
#     "optimism": "Set small goals to channel positivity ✨",
# }

# # -------------------------------
# # Functions
# # -------------------------------
# def analyze_emotion(text: str):
#     results = emotion_classifier(text)
#     sorted_results = sorted(results[0], key=lambda x: x['score'], reverse=True)
#     top_emotions = [r for r in sorted_results if r['score'] > 0.05]  # filter low-confidence
#     return top_emotions[:3]

# def generate_ai_reply(user_input, last_ai_question=None):
#     top_emotions = analyze_emotion(user_input)
#     emotion_text = ", ".join([f"{e['label']} ({e['score']:.2f})" for e in top_emotions])
    
#     # Determine micro-intervention based on highest scored emotion
#     main_emotion = top_emotions[0]['label'] if top_emotions else "neutral"
#     intervention = emotion_to_intervention.get(main_emotion, "Stay mindful 🌱")
    
#     # AI response
#     if last_ai_question:
#         reply = f"I see. Thank you for sharing! Based on what you said, {intervention}"
#     else:
#         # Start conversation with interactive question
#         reply = f"Hello! I'm here to listen. How has your day been so far? 🌱"
    
#     return reply, top_emotions, intervention

# # -------------------------------
# # Streamlit App
# # -------------------------------
# st.set_page_config(page_title="MannMitra - AI Chat", layout="centered")
# st.title("🌱 MannMitra - 5 Minute AI Chat")

# # Initialize session state
# if "chat_history" not in st.session_state:
#     st.session_state.chat_history = []
# if "last_ai_question" not in st.session_state:
#     st.session_state.last_ai_question = None

# # User input
# with st.form(key="user_input_form"):
#     user_input = st.text_input("You:", key="user_input")
#     submitted = st.form_submit_button("Send")

# if submitted and user_input:
#     # Get AI reply
#     ai_reply, emotions, intervention = generate_ai_reply(user_input, st.session_state.last_ai_question)
    
#     # Update chat history
#     st.session_state.chat_history.append({"role": "user", "text": user_input})
#     st.session_state.chat_history.append({"role": "ai", "text": ai_reply, "emotions": emotions, "intervention": intervention})
    
#     # Update last AI question
#     st.session_state.last_ai_question = ai_reply

# # Display chat history
# for chat in st.session_state.chat_history:
#     if chat["role"] == "user":
#         st.markdown(f"**You:** {chat['text']}")
#     else:
#         st.markdown(f"**AI:** {chat['text']}")
#         if "emotions" in chat:
#             em_text = ", ".join([f"{e['label']} ({e['score']:.2f})" for e in chat['emotions']])
#             st.markdown(f"🧠 Detected Emotions: {em_text}")
#             st.markdown(f"💡 Micro-Intervention: {chat['intervention']}")
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

# -------------------------------
# Load sentiment/emotion model
# -------------------------------
MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

emotion_classifier = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer,
    return_all_scores=True
)

# Map emotions to micro-interventions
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
}

# -------------------------------
# Functions
# -------------------------------
def analyze_emotion(text: str):
    results = emotion_classifier(text)
    sorted_results = sorted(results[0], key=lambda x: x['score'], reverse=True)
    top_emotions = [r for r in sorted_results if r['score'] > 0.05]  # filter low-confidence
    return top_emotions[:3]

def generate_ai_reply(user_input, last_ai_question=None):
    top_emotions = analyze_emotion(user_input)
    emotion_text = ", ".join([f"{e['label']} ({e['score']:.2f})" for e in top_emotions])
    
    main_emotion = top_emotions[0]['label'] if top_emotions else "neutral"
    intervention = emotion_to_intervention.get(main_emotion, "Stay mindful 🌱")
    
    # Make AI more interactive based on emotion
    if last_ai_question is None:
        reply = "Hello! I'm here to listen. How has your day been so far? 🌱"
    else:
        if main_emotion in ["neutral"]:
            reply = f"I see. That seems calm. {intervention} What are you thinking about right now?"
        elif main_emotion in ["joy", "love", "optimism"]:
            reply = f"You seem {main_emotion}. {intervention} Can you tell me what made you feel this way?"
        else:
            reply = f"It seems you're feeling {main_emotion}. {intervention} Can you share more about why you feel this way?"
    
    return reply, top_emotions, intervention

# -------------------------------
# Streamlit App
# -------------------------------
st.set_page_config(page_title="MannMitra - AI Chat", layout="centered")
st.title("🌱 MannMitra - 5 Minute AI Chat")

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_ai_question" not in st.session_state:
    st.session_state.last_ai_question = None

# User input
with st.form(key="user_input_form"):
    user_input = st.text_input("You:", key="user_input")
    submitted = st.form_submit_button("Send")

if submitted and user_input:
    ai_reply, emotions, intervention = generate_ai_reply(user_input, st.session_state.last_ai_question)
    
    st.session_state.chat_history.append({"role": "user", "text": user_input})
    st.session_state.chat_history.append({"role": "ai", "text": ai_reply, "emotions": emotions, "intervention": intervention})
    
    # Update last AI question
    st.session_state.last_ai_question = ai_reply

# Display chat history
for chat in st.session_state.chat_history:
    if chat["role"] == "user":
        st.markdown(f"**You:** {chat['text']}")
    else:
        st.markdown(f"**AI:** {chat['text']}")
        if "emotions" in chat:
            em_text = ", ".join([f"{e['label']} ({e['score']:.2f})" for e in chat['emotions']])
            st.markdown(f"🧠 Detected Emotions: {em_text}")
            st.markdown(f"💡 Micro-Intervention: {chat['intervention']}")
