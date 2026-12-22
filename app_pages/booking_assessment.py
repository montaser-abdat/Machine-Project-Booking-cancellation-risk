from datetime import date, timedelta

import streamlit as st

from src import config
from src.prediction import LABELS, assess, split_nights, validate_booking
from src.ui import bundle_or_stop, percent, table

NAMES = {
    "City Hotel": "City hotel", "Resort Hotel": "Resort hotel",
    "Online TA": "Online travel agency", "Offline TA/TO": "Offline agent or tour operator", "Groups": "Group booking",
    "Direct": "Direct with the hotel", "Corporate": "Corporate", "Complementary": "Complimentary stay", "Aviation": "Airline",
    "Transient": "Individual booking", "Transient-Party": "Individual, linked to other bookings",
    "Contract": "Contract or allotment", "Group": "Group",
    "BB": "Bed and breakfast", "HB": "Half board", "FB": "Full board", "SC": "No meal package",
    "TA/TO": "Agent or tour operator", "GDS": "Global distribution system",
}
UNKNOWN = "Not known"
bundle = bundle_or_stop()
known, defaults, limits = bundle.config["categories"], bundle.config["defaults"], bundle.config["training_limits"]
# Any future week works: only the month, the lead time and the nights are used.
START = date.today()

BLANK = {
    "hotel": defaults["hotel"], "booked_on": START, "arrival": START + timedelta(days=defaults["lead_time"]),
    "departure": START + timedelta(days=defaults["lead_time"] + defaults["stays_in_weekend_nights"] + defaults["stays_in_week_nights"]),
    "adults": defaults["adults"], "children": defaults["children"], "babies": defaults["babies"],
    "market_segment": defaults["market_segment"], "customer_type": defaults["customer_type"],
    "reserved_room_type": defaults["reserved_room_type"], "is_repeated_guest": bool(defaults["is_repeated_guest"]),
    "meal": defaults["meal"], "distribution_channel": defaults["distribution_channel"],
    "booked_via_agent": bool(defaults["booked_via_agent"]), "booked_by_company": bool(defaults["booked_by_company"]),
}


def stay(lead: int, nights: int) -> dict:
    return {"arrival": START + timedelta(days=lead), "departure": START + timedelta(days=lead + nights)}


EXAMPLES = {     # invented bookings, only to show how the page works
    "Returning business guest": BLANK | stay(3, 2) | {
        "adults": 1, "market_segment": "Corporate", "distribution_channel": "Corporate", "is_repeated_guest": True,
        "booked_via_agent": False, "booked_by_company": True},
    "Family at the resort": BLANK | stay(60, 7) | {
        "hotel": "Resort Hotel", "children": 2, "market_segment": "Direct", "distribution_channel": "Direct",
        "booked_via_agent": False, "meal": "HB"},
    "Group block, one year ahead": BLANK | stay(340, 2) | {"market_segment": "Groups"},
}


def fill(values: dict):
    for name, value in values.items():
        st.session_state[f"in_{name}"] = value
    st.session_state.pop("assessed", None)


def value(name):
    return st.session_state[f"in_{name}"]


if "in_hotel" not in st.session_state:
    fill(BLANK)

st.title("Booking assessment")
st.write("Fill in the reservation, then select **Assess booking**. The form starts with the most typical values from past bookings.")

with st.container(horizontal=True, vertical_alignment="center"):
    st.markdown("Try an example (invented):")
    for label, example in EXAMPLES.items():
        st.button(label, on_click=fill, args=(example,), type="tertiary")


def choice(column, name, label, optional=False, help=None):
    options = ([UNKNOWN] if optional else []) + known[name]
    column.selectbox(label, options, key=f"in_{name}", format_func=lambda v: NAMES.get(v, f"Type {v}" if name == "reserved_room_type" else v), help=help)


with st.container(border=True):
    a, b, c, d = st.columns(4)
    choice(a, "hotel", "Hotel type")
    b.date_input("Booking made on", key="in_booked_on", format="DD/MM/YYYY")
    c.date_input("Arrival", key="in_arrival", format="DD/MM/YYYY")
    d.date_input("Departure", key="in_departure", format="DD/MM/YYYY")
    a, b, c, d = st.columns(4)
    a.number_input("Adults", 0, 100, key="in_adults", step=1)
    b.number_input("Children", 0, 20, key="in_children", step=1)
    choice(c, "reserved_room_type", "Room type", help="The hotels replaced room names with letters. A is by far the most common.")
    d.selectbox("Returning guest", [False, True], key="in_is_repeated_guest", format_func=lambda v: "Yes" if v else "No")
    a, b = st.columns(2)
    choice(a, "market_segment", "How did the booking reach the hotel?", help="The commercial segment recorded with the reservation.")
    choice(b, "customer_type", "Customer type", help="Linked: the booking belongs to a party with other individual bookings.")
    with st.expander("Optional details"):
        a, b, c = st.columns(3)
        a.number_input("Babies", 0, 10, key="in_babies", step=1)
        choice(b, "meal", "Meal plan", optional=True)
        choice(c, "distribution_channel", "Booking channel", optional=True)
        a, b, _ = st.columns(3)
        a.checkbox("Booked through a travel agent", key="in_booked_via_agent")
        b.checkbox("Booked or paid by a company", key="in_booked_by_company")

    lead = (value("arrival") - value("booked_on")).days
    weekend, week = split_nights(value("arrival"), value("departure"))
    if lead >= 0 and weekend + week > 0:
        st.caption(f"Lead time {lead} days. Length of stay {weekend + week} night{'s' if weekend + week != 1 else ''}.")
    with st.container(horizontal=True):
        pressed = st.button("Assess booking", type="primary", icon=":material/search:")
        st.button("Reset", on_click=fill, args=(BLANK,))

booking = {name: value(name) for name in config.FEATURES if f"in_{name}" in st.session_state}
booking = {k: (None if v == UNKNOWN else int(v) if isinstance(v, bool) else v) for k, v in booking.items()}
booking |= {"lead_time": lead, "stays_in_weekend_nights": weekend, "stays_in_week_nights": week,
            "arrival_date_month": config.MONTHS[value("arrival").month - 1]}

if pressed:
    problems = validate_booking(booking, bundle.config)
    if lead < 0:
        problems = ["The arrival date is before the booking date."] + [p for p in problems if "Lead time" not in p]
    if value("departure") <= value("arrival"):
        problems = ["The departure date must be after the arrival date."] + [p for p in problems if "night" not in p]
    st.session_state["assessed"] = None if problems else dict(booking)
    for problem in problems:
        st.error(problem)

if not st.session_state.get("assessed"):
    st.stop()
if st.session_state["assessed"] != booking:
    st.warning("The form changed after the last assessment. Select **Assess booking** again to update the result.")
    st.stop()

answer = assess(bundle, booking)
group, threshold = answer["group"], answer["threshold"]
overall = sum(g["cancellations"] for g in bundle.config["score_groups"]) / sum(g["bookings"] for g in bundle.config["score_groups"])

# Documented rule for the middle wording: not flagged, but similar bookings were cancelled more often than average.
if answer["flagged"]:
    style, title = "review", "Additional review recommended"
    advice = "Consider sending a confirmation reminder or reviewing the booking according to hotel policy."
elif group and group["observed_rate"] > overall:
    style, title = "watch", "No additional review indicated"
    advice = ("The score is below the review threshold, but similar bookings were cancelled more often than the average booking. "
              "A routine confirmation message is enough.")
else:
    style, title = "clear", "No additional review indicated"
    advice = "Handle this booking as usual."

st.subheader("Result")
st.html(f'<div class="verdict {style}"><h3>{title}</h3><p>{advice}</p></div>')
for warning in answer["warnings"]:
    st.warning(warning + " Treat the result with extra caution.", icon=":material/warning:")

a, b, c = st.columns(3)
a.metric("Model risk score", f"{answer['score']:.2f}", help=f"Review is recommended from {threshold:.2f}. Validation bookings scored between "
         f"{bundle.config['score_groups'][0]['score_low']:.1f} and {bundle.config['score_groups'][-1]['score_high']:.1f}. The score is not a probability.")
if group and group["enough_data"]:
    b.metric("Historical cancellation rate", percent(group["observed_rate"]))
    c.metric("Validation bookings in this group", f"{group['bookings']:,}")
else:
    b.metric("Historical cancellation rate", "Uncertain", help="Too few validation bookings had a comparable score.")
    c.metric("Validation bookings in this group", f"{group['bookings']:,}" if group else "None")

shades = ["#d8e6e7", "#c5dadb", "#b1cdcf", "#9cc0c2", "#87b2b5", "#71a3a7", "#5b9498", "#468488", "#327277", "#1f5e63"]
groups = bundle.config["score_groups"]


def position(score: float) -> float:
    """Place a score on a scale where every group of validation bookings has the same width (0-100)."""
    for index, g in enumerate(groups):
        if score <= g["score_high"]:
            inside = (score - g["score_low"]) / max(g["score_high"] - g["score_low"], 1e-9)
            return 100 * (index + min(max(inside, 0), 1)) / len(groups)
    return 100.0


segments = "".join(f'<div class="seg" style="flex:1;background:{shades[round(9 * g["observed_rate"])]}" '
                   f'title="Score {g["score_low"]:.2f} to {g["score_high"]:.2f}: {g["observed_rate"]:.0%} cancelled"></div>' for g in groups)
place, limit = position(answer["score"]), position(threshold)
st.html(f'<div class="scale" role="img" aria-label="Score {answer["score"]:.2f}, review threshold {threshold:.2f}">{segments}'
        f'<div class="tick" style="left:{limit:.2f}%"></div><div class="label below" style="left:{limit:.2f}%">Review from {threshold:.2f}</div>'
        f'<div class="label below" style="left:0;transform:none">Lowest scores</div>'
        f'<div class="mark" style="left:{place:.2f}%"></div><div class="label above" style="left:{min(max(place, 7), 93):.2f}%">This booking {answer["score"]:.2f}</div></div>')
if group:
    st.caption(f"Historical cancellation rate among validation bookings with similar risk scores (score range {group['score_low']:.2f} to "
               f"{group['score_high']:.2f}). Each section of the bar holds about a tenth of the validation bookings, and darker sections had more cancellations. This is not the personal probability of this guest.")
else:
    st.caption("No validation booking had a score in this range, so no historical rate can be given.")

st.subheader("Five most similar past bookings")
similar = answer["similar"]
view = similar.assign(
    Outcome=[("Cancelled" if s == n else "Not cancelled" if s == 0 else f"{s} of {n} cancelled") if n > 1 or s in (0, n) else "" for s, n in zip(similar["cancelled"], similar["bookings"])],
    Nights=(similar["stays_in_weekend_nights"] + similar["stays_in_week_nights"]).astype(int),
    Guests=(similar["adults"] + similar["children"].fillna(0) + similar["babies"]).astype(int),
    Segment=similar["market_segment"].map(lambda v: NAMES.get(v, v)), Hotel=similar["hotel"].map(NAMES),
    Customer=similar["customer_type"].map(NAMES))
view = view.rename(columns={"bookings": "Identical bookings", "arrival_date_month": "Month", "lead_time": "Lead time", "distance": "Distance"})
table(view[["Outcome", "Identical bookings", "Hotel", "Month", "Lead time", "Nights", "Guests", "Segment", "Customer", "Distance"]],
      {"Distance": "{:.2f}"})
st.caption("Anonymous training bookings from July 2015 to June 2016. A smaller distance means more alike. They give context and are not the reason "
           "for the model's result.")
with st.expander("What this result can and cannot tell you"):
    st.markdown(f"- The threshold was chosen so that an unnecessary flag counts twice as much as a missed cancellation, so **many real cancellations are not flagged**.\n"
                "- The model learned from two Portuguese hotels in 2015 and 2016. Guest behaviour and booking channels have changed since then.\n"
                "- It does not know prices, deposits or special requests, because their values in the data can depend on the outcome.\n"
                "- Do not cancel, charge or overbook because of this result alone.")
