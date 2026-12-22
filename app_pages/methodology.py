import pandas as pd
import streamlit as st

from src import config
from src.ui import bundle_or_stop, percent, result_json, table

frozen = bundle_or_stop().config
timing = result_json("dataset_audit.json")["label_timing"]

st.title("Methodology and limitations")

st.header("Data source")
st.markdown("Antonio, N., de Almeida, A. & Nunes, L. (2019). *Hotel booking demand datasets.* Data in Brief, 22, 41-49. "
            "[doi.org/10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126). Two hotels in Portugal, arrivals from July 2015 to August 2017.")

st.header("When the prediction is made")
st.write("BookingGuard is meant to be used once a booking request has been recorded. The dataset is not a perfect picture of that moment: its authors recorded each booking "
         "as it was **the day before arrival**. We therefore use only details that belong to the request itself. If a guest later changed the dates or the number of people, "
         "the data holds the changed value.")

st.header("Preventing leakage")
st.write(f"{len(config.EXCLUDED_COLUMNS)} columns were excluded, most of them because they are written or updated close to arrival. The Data Analysis page lists each one with its reason. "
         "Imputation, encoding and scaling are learned from training bookings only.")

st.header("Splitting by time")
table(pd.DataFrame([
    ["Training", "July 2015 to June 2016", "Fit models, tune with three forward-moving folds"],
    ["Validation", "July to December 2016", "Compare models, choose the threshold, study errors"],
    ["Final test", "January to August 2017", "One evaluation of the frozen model"]], columns=["Period", "Arrivals", "Purpose"]))
share = timing["validation_rows_created_after_cutoff"] / timing["validation_rows"]
st.write(f"Periods are defined by **arrival date**, not by booking date. Only {percent(share)} of validation bookings were created after the training period ended. "
         "The model did not exist when the others were made, and many of them had already been cancelled. **Models are therefore compared only on the later-created bookings**, "
         "whose longest lead time is " + f"{frozen['longest_validated_lead_time']} days.")

st.header("Model and decision rule")
table(pd.DataFrame([
    ["Model", frozen["model"]], ["Settings", ", ".join(f"{k} = {v}" for k, v in frozen["params"].items())], ["Preparation", frozen["preprocessing"]],
    ["Training", frozen["training_policy"]], ["Review threshold", f"{frozen['threshold']:.3f}"], ["Random seed", str(frozen["seed"])],
    ["Version", f"{frozen['version']}, frozen {frozen['frozen_at_utc'][:10]}"]], columns=["Item", "Value"]))
st.markdown("**Costs.** Total cost = missed cancellations + 2 x unnecessary flags. An unnecessary flag can annoy a guest who would have come and uses staff time, so we assume it is worse than "
            "missing a cancellation the hotel would have faced anyway. With other costs, the best model and threshold could change.")

st.header("What the historical rate means")
st.write("Validation bookings were sorted by score and divided into ten groups. The app shows the share of cancelled bookings in the group closest to the new score. "
         "It is a summary of the past, not a guarantee for one guest. The same validation bookings were used to choose the threshold, so this is not an independent calibration test.")

st.header("Limitations")
st.markdown(
    "- **Coverage.** Two hotels in one country. Results may not transfer to other hotels.\n"
    "- **Age.** The data ends in 2017. Booking channels, prices and travel habits have changed, and nothing here reflects later events.\n"
    "- **Previous exposure.** An earlier version of this project already evaluated on the 2017 bookings. Nothing from it was reused, but the final test is a re-isolated holdout, not a never-seen one. "
    "A strictly independent test needs data from another hotel.\n"
    "- **Little cost saving.** Under the assumed costs the model is not meaningfully cheaper than never flagging. Its value is the ranking of bookings by risk.\n"
    "- **Long lead times.** Bookings made further ahead than the validated range get an extra warning, because their scores were not checked.\n"
    "- **Group blocks.** Many rows are identical rooms of one group, so rows are not independent.\n"
    "- **Low recall.** Almost all cancellations are not flagged, because unnecessary flags are assumed to be expensive.\n"
    "- **Association, not cause.** The model finds patterns. It does not explain why a guest cancels.\n"
    "- **Human decision.** Staff stay responsible. The system never cancels, charges or overbooks.")
