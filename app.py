"""BookingGuard entry point: streamlit run app.py

The page files live in app_pages/, not pages/: Streamlit treats a folder named pages/ as a second menu
and would open those files without this one, so the style and the menu would be missing.
"""
import streamlit as st

from src.ui import CSS

st.set_page_config(page_title="BookingGuard", page_icon=":material/key:", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

assessment = st.Page("app_pages/booking_assessment.py", title="Booking Assessment", icon=":material/assignment:")
navigation = st.navigation({
    "Front desk": [st.Page("app_pages/overview.py", title="Overview", icon=":material/home:", default=True), assessment],
    "Evidence": [
        st.Page("app_pages/data_analysis.py", title="Data Analysis", icon=":material/bar_chart:"),
        st.Page("app_pages/model_evaluation.py", title="Model Evaluation", icon=":material/fact_check:"),
        st.Page("app_pages/experiments.py", title="Experiments and Explainability", icon=":material/science:"),
        st.Page("app_pages/methodology.py", title="Methodology and Limitations", icon=":material/menu_book:"),
    ],
})
with st.sidebar:
    st.caption("BookingGuard supports staff decisions. It never cancels a booking, charges a deposit or authorises overbooking.")
navigation.run()
