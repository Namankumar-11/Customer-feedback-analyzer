# feedback.py

import joblib
import json
from langchain_ollama import OllamaLLM

# -------------------------------
# Step 1: Load your trained model
# -------------------------------

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# -------------------------------
# Step 2: Setup OllamaLLM for explanation
# -------------------------------

llm = OllamaLLM(model="llama2")

def generate_reason(feedback, sentiment):
    prompt = f"Explain why the customer feedback is {sentiment}: '{feedback}'"
    response = llm.invoke(prompt)  # ✅ Fixed: use .invoke() method
    return response

# -------------------------------
# Step 3: Analyze feedback
# -------------------------------

def analyze_feedback(feedback):
    feedback_vec = vectorizer.transform([feedback])
    
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(feedback_vec)[0]
        prob_neg = probs[0]
        prob_pos = probs[1]
        
        if max(prob_neg, prob_pos) < 0.7:
            sentiment = "Neutral"
            confidence = max(prob_neg, prob_pos) * 100
        elif prob_pos > prob_neg:
            sentiment = "Positive"
            confidence = prob_pos * 100
        else:
            sentiment = "Negative"
            confidence = prob_neg * 100
    else:
        pred_label = model.predict(feedback_vec)[0]
        sentiment = "Positive" if pred_label == 1 else "Negative"
        confidence = 100

    # Generate reason
    reason = generate_reason(feedback, sentiment)

    result = {
        "feedback": feedback,
        "sentiment": sentiment,
        "confidence": round(confidence, 2),
        "reason": reason
    }

    return result

# -------------------------------
# Step 4: Main
# -------------------------------

if __name__ == "__main__":
    print("=== Customer Feedback Sentiment Analyzer ===")
    feedback = input("Enter customer feedback: ")
    
    result = analyze_feedback(feedback)
    
    print("\nStructured Output:")
    print(json.dumps(result, indent=2))
    
    save = input("\nDo you want to save this result to a file? (y/n): ").lower()
    if save == "y":
        with open("feedback_results.json", "w") as f:
            json.dump(result, f, indent=2)
        print("✅ Result saved to feedback_results.json")