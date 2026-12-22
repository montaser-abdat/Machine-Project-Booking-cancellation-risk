"""BookingGuard entry point: streamlit run app.py"""
import streamlit as st

from src.ui import CSS

st.set_page_config(page_title="BookingGuard", page_icon=":material/key:", layout="wide")
st.html(CSS)

assessment = st.Page("pages/booking_assessment.py", title="Booking Assessment", icon=":material/assignment:")
navigation = st.navigation({
    "Front desk": [st.Page("pages/overview.py", title="Overview", icon=":material/home:", default=True), assessment],
    "Evidence": [
        st.Page("pages/data_analysis.py", title="Data Analysis", icon=":material/bar_chart:"),
        st.Page("pages/model_evaluation.py", title="Model Evaluation", icon=":material/fact_check:"),
        st.Page("pages/experiments.py", title="Experiments and Explainability", icon=":material/science:"),
        st.Page("pages/methodology.py", title="Methodology and Limitations", icon=":material/menu_book:"),
    ],
})
with st.sidebar:
    st.caption("BookingGuard supports staff decisions. It never cancels a booking, charges a deposit or authorises overbooking.")
navigation.run()
