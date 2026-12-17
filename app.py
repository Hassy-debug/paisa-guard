from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ART = Path(__file__).parent / "artifacts"
FEATURES = ["log_amount", "is_transfer", "hour"]

st.set_page_config(page_title="Paisa Guard", page_icon="🛡️", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(ART / "lgbm.joblib")


@st.cache_data
def load_data():
    d = np.load(ART / "scores.npz")
    scores = {k: d[k] for k in d.files}
    sample = pd.read_csv(ART / "sample_transactions.csv")
    ref = pd.read_csv(ART / "train_reference.csv")
    return scores, sample, ref


def make_features(d):
    return pd.DataFrame({
        "log_amount": np.log1p(d["amount"]),
        "is_transfer": (d["type"] == "TRANSFER").astype(int),
        "hour": d["step"] % 24,
    })


def prep(s, y):
    order = np.argsort(s)
    cum = np.concatenate([[0], np.cumsum(y[order])])
    return s[order], cum, int(y.sum()), len(y)


def losses(prepared, thresholds, c_miss, c_block):
    s_sorted, cum, P, n = prepared
    idx = np.searchsorted(s_sorted, thresholds, side="left")
    missed = cum[idx]
    flagged = n - idx
    blocked = flagged - (P - missed)
    return (c_miss * missed + c_block * blocked) / n


@st.cache_data
def prepare():
    sc, _, _ = load_data()
    val = prep(sc["val_scores"], sc["val_y"].astype(int))
    test = prep(sc["test_scores"], sc["test_y"].astype(int))
    cands = np.append(np.unique(np.quantile(val[0], np.linspace(0, 1, 3000))), 1.01)
    return val, test, cands


def psi(expected, actual, bins=10):
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


model = load_model()
scores, sample, ref = load_data()
val_prep, test_prep, cands = prepare()

st.title("🛡️ Paisa Guard")
st.caption("Fraud detection for mobile-money transfers. Research demo on simulated data (PaySim), not for real banking decisions.")

miss_cost = st.slider(
    "A missed fraud costs this many times more than blocking a good customer",
    1, 1000, 100)
thr = float(cands[np.argmin(losses(val_prep, cands, miss_cost, 1))])

tab1, tab2, tab3, tab4 = st.tabs(["Check", "Cost", "Drift", "Limitations"])

# ---------- Tab 1: check a transaction ----------
with tab1:
    st.session_state.setdefault("type", "TRANSFER")
    st.session_state.setdefault("amount", 5000.0)
    st.session_state.setdefault("hour", 12)

    def pick_random():
        row = sample.sample(1).iloc[0]
        st.session_state["type"] = row["type"]
        st.session_state["amount"] = float(row["amount"])
        st.session_state["hour"] = int(row["step"] % 24)

    st.button("🎲 Random sample transaction", on_click=pick_random)
    ttype = st.selectbox("Type", ["TRANSFER", "CASH_OUT"], key="type")
    amount = st.number_input("Amount", min_value=0.0, max_value=1e9, step=100.0, key="amount")
    hour = st.slider("Hour of day", 0, 23, key="hour")

    row = pd.DataFrame({"amount": [amount], "type": [ttype], "step": [hour]})
    X = make_features(row)[FEATURES]
    risk = float(model.predict_proba(X)[:, 1][0])
    contrib = model.booster_.predict(X, pred_contrib=True)[0][:-1]

    st.metric("Risk score", f"{risk:.2%}", help="Predicted chance this transaction is fraud")
    if risk >= thr:
        st.error(f"🚫 BLOCK (risk {risk:.2%} is at or above the threshold {thr:.2%})")
    else:
        st.success(f"✅ ALLOW (risk {risk:.2%} is below the threshold {thr:.2%})")

    st.subheader("Top 3 reasons")
    names = {
        "log_amount": f"Amount ({amount:,.0f})",
        "is_transfer": f"Transaction type ({ttype})",
        "hour": f"Hour of day ({hour}:00)",
    }
    for i in np.argsort(-np.abs(contrib))[:3]:
        arrow = "⬆️ raises risk" if contrib[i] > 0 else "⬇️ lowers risk"
        st.write(f"- **{names[FEATURES[i]]}**: {arrow}")

# ---------- Tab 2: cost ----------
with tab2:
    ts, ty = scores["test_scores"], scores["test_y"]
    flag = ts >= thr
    caught = int((flag & (ty == 1)).sum())
    fraud_total = int(ty.sum())
    good_blocked = int((flag & (ty == 0)).sum())

    model_cost = losses(test_prep, [thr], miss_cost, 1)[0] * 1000
    none_cost = losses(test_prep, [1.01], miss_cost, 1)[0] * 1000
    all_cost = losses(test_prep, [0.0], miss_cost, 1)[0] * 1000

    st.subheader("Expected loss per 1,000 transactions (test period)")
    c1, c2, c3 = st.columns(3)
    c1.metric("This model", f"{model_cost:,.0f}")
    c2.metric("Flag nothing", f"{none_cost:,.0f}")
    c3.metric("Flag everything", f"{all_cost:,.0f}")
    st.write(f"At this threshold the model catches **{caught:,} of {fraud_total:,}** frauds "
             f"and wrongly blocks **{good_blocked:,}** genuine transactions.")
    st.caption("The threshold is chosen on validation data, then applied to the test period.")

    grid = np.logspace(-4, 0, 150)
    curve = pd.DataFrame({
        "log10 threshold": np.log10(grid),
        "Validation": losses(val_prep, grid, miss_cost, 1),
        "Test": losses(test_prep, grid, miss_cost, 1),
    })
    st.subheader("Expected-cost curve")
    st.line_chart(curve, x="log10 threshold")

# ---------- Tab 3: drift ----------
with tab3:
    st.write("Compares recent transactions (the newest 15% of the data) with the training data.")
    recent = make_features(sample)
    rows = []
    for col in ["log_amount", "hour"]:
        v = psi(ref[col].values, recent[col].values)
        status = "Stable" if v < 0.1 else ("Moderate drift" if v < 0.25 else "Significant drift")
        rows.append({"Feature": col, "PSI": round(v, 3), "Status": status})
    st.table(pd.DataFrame(rows))
    st.write(f"Share of TRANSFER: training {ref['is_transfer'].mean():.1%} vs recent {recent['is_transfer'].mean():.1%}")
    st.write("Fraud rate: training 0.19%, validation 0.14%, test 0.98%")
    if max(r["PSI"] for r in rows) > 0.25:
        st.warning("🔁 Retraining trigger fired: drift is above 0.25, so retraining is recommended.")
    else:
        st.success("No retraining trigger: drift is below 0.25.")
    st.caption("PSI under 0.1 is stable, 0.1 to 0.25 is moderate and over 0.25 is significant.")

# ---------- Tab 4: limitations ----------
with tab4:
    st.subheader("Results (test period, time-based split)")
    st.table(pd.DataFrame({
        "Method": ["No skill (fraud rate)", "Amount rule", "Logistic regression", "LightGBM"],
        "PR-AUC": [0.0098, 0.122, 0.074, 0.399],
    }))
    st.write("Recall at 1% false-positive rate: **48.4%**")
    st.subheader("Ablation (validation PR-AUC)")
    st.table(pd.DataFrame({
        "Version": ["Amount, type, hour", "Without hour", "With balance leak feature"],
        "PR-AUC": [0.337, 0.166, 0.996],
    }))
    st.subheader("What this tool cannot do")
    st.markdown("""
- **Simulated data.** PaySim is synthetic, so real fraud may behave differently.
- **Leakage avoided.** In PaySim the sender's balance columns give away fraud (in 97.8% of fraud cases the amount equals the whole balance). They are excluded, and a score of 0.996 with that feature is meaningless.
- **Only three features.** The model sees amount, type and hour. It relies heavily on hour of day, which is probably a simulator pattern.
- **Time shift.** Fraud is about 7 times more common in the test period than in validation, so the threshold may be off.
- **Narrow scope.** Only TRANSFER and CASH_OUT transactions are covered, and logistic regression did worse than a simple amount rule on test.
- **Not for real decisions.** This is a research demo.
""")
