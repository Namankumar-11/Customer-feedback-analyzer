# app.py

import streamlit as st
from feedback import analyze_feedback  # ✅ correct import

st.set_page_config(
    page_title="Customer Feedback Sentiment Analyzer",
    page_icon="📝"
)

st.title("📝 Customer Feedback Sentiment Analyzer")

feedback_input = st.text_area(
    "Enter customer feedback:",
    placeholder="The product quality is amazing but delivery was slow."
)

if st.button("Analyze Feedback"):
    if not feedback_input.strip():
        st.warning("Please enter some feedback first!")
    else:
        with st.spinner("Analyzing..."):
            result = analyze_feedback(feedback_input)

        st.subheader("📊 Result")
        st.write(f"**Sentiment:** {result['sentiment']}")
        st.write(f"**Confidence:** {result['confidence']}%")
        st.write("**Reason / Explanation:**")
        st.write(result["reason"])

        if st.checkbox("Save result to file"):
            import json
            with open("feedback_results.json", "w") as f:
                json.dump(result, f, indent=2)
            st.success("✅ Result saved to feedback_results.json")
