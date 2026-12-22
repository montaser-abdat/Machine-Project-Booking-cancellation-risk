import pandas as pd
import streamlit as st

from src.ui import percent, result_json, table

facts = result_json("eda_overview.json")

st.title("BookingGuard")
st.markdown("##### Find the reservations that deserve a second look before the guest is due to arrive.")
st.write("Enter a reservation. BookingGuard compares it with past bookings from two hotels in Portugal "
         "and tells you whether an extra check is worthwhile.")
if st.button("Assess a booking", type="primary", icon=":material/assignment:"):
    st.switch_page("pages/booking_assessment.py")

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("How it supports your decision")
    st.markdown(
        "1. You enter the details from the booking request.\n"
        "2. The system gives the booking a risk score and compares it with a fixed review threshold.\n"
        "3. You see how often **similar past bookings** were cancelled, and the five closest examples.\n"
        "4. You decide. A useful next step can be a confirmation reminder, a manual review, or asking whether "
        "hotel policy allows a deposit.")
    st.subheader("What you need")
    st.write("Hotel, booking and stay dates, number of guests, how the booking reached the hotel, customer type and room type. "
             "It takes about a minute.")
with right:
    st.subheader("Who it is for")
    table(pd.DataFrame({"Role": ["Receptionist", "Hotel manager", "Revenue manager"],
                        "Typical use": ["Decide who receives a reminder", "Review flagged reservations",
                                        "Discuss expected cancellations with the team"]}))
    st.subheader("What it is based on")
    st.write(f"{facts['bookings']:,} development bookings with arrivals from July 2015 to December 2016. "
             f"{percent(facts['cancellation_rate'])} of them were cancelled, including no-shows.")

st.info("The score is not a guarantee about one guest. The data is from 2015 to 2017 and covers one city hotel and one resort hotel, "
        "so results for your hotel can differ.", icon=":material/info:")
