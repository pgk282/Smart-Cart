
# ===========================
# SmartCart R1 – FINAL FINAL Build (Histogram-safe)
# ===========================
import streamlit as st
import pandas as pd
import numpy as np
import os, glob, random, time, re
from datetime import datetime
from pathlib import Path
from PIL import Image, ImageDraw

st.set_page_config(page_title="SmartCart R1", layout="wide")
st.title("🛒 SmartCart – R1 Assessment Build")

# --------------------------
# Paths & Folders
# --------------------------
BASE = Path(".")
LOGS = BASE / "logs"
SESSIONS = BASE / "sessions"
SAMPLES = BASE / "sample_images"
CATALOG_PATH = BASE / "products.csv"

for p in [LOGS, SESSIONS, SAMPLES]:
    p.mkdir(parents=True, exist_ok=True)

# --------------------------
# Demo-asset bootstrap
# --------------------------
def _ensure_demo():
    # Catalog
    if not CATALOG_PATH.exists():
        df = pd.DataFrame([
            {"SKU":"1001","Item":"Apple","Category":"Fruit","Price":1.20},
            {"SKU":"1002","Item":"Banana","Category":"Fruit","Price":0.80},
            {"SKU":"1003","Item":"Milk 1L","Category":"Dairy","Price":2.00},
            {"SKU":"1004","Item":"Bread Loaf","Category":"Bakery","Price":2.50},
        ])
        df.to_csv(CATALOG_PATH, index=False)

    # Sample images
    if not any(SAMPLES.iterdir()):
        samples = {
            "apple_1.jpg": (200,25,25),
            "banana_1.jpg": (230,230,80),
            "milk_1.jpg": (240,240,240),
            "bread_1.jpg": (220,200,160),
        }
        for name, rgb in samples.items():
            im = Image.new("RGB", (512,384), rgb)
            d = ImageDraw.Draw(im)
            d.text((20,20), name.split("_")[0].upper(), fill=(0,0,0))
            im.save(SAMPLES / name)

_ensure_demo()

# --------------------------
# Data helpers
# --------------------------
@st.cache_data
def load_catalog():
    df = pd.read_csv(CATALOG_PATH)
    req = {"SKU","Item","Category","Price"}
    missing = req - set(map(str, df.columns))
    if missing:
        st.error(f"products.csv is missing columns: {', '.join(sorted(missing))}")
        st.stop()
    # Types
    df["SKU"] = df["SKU"].astype(str)
    df["Item"] = df["Item"].astype(str)
    df["Category"] = df["Category"].astype(str)
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce").fillna(0.0)
    return df


def _to_bool_series(s: pd.Series) -> pd.Series:
    """Coerce messy booleans from CSV (True/False/1/0/yes/no) to proper bools."""
    if s is None:
        return pd.Series(dtype=bool)
    return (
        pd.Series(s)
         .fillna(False)
         .astype(str)
         .str.strip()
         .str.lower()
         .map({"true": True, "false": False, "1": True, "0": False, "yes": True, "no": False})
         .fillna(False)
         .astype(bool)
    )


def load_events():
    f = LOGS / "events.csv"
    if f.exists():
        try:
            df = pd.read_csv(f, dtype=str)  # read as strings, then coerce
            if "correct" in df.columns:
                df["correct"] = _to_bool_series(df["correct"])
            if "overridden" in df.columns:
                df["overridden"] = _to_bool_series(df["overridden"])
            if "latency_ms" in df.columns:
                df["latency_ms"] = pd.to_numeric(df["latency_ms"], errors="coerce")
            if "pred_conf" in df.columns:
                df["pred_conf"] = pd.to_numeric(df["pred_conf"], errors="coerce")
            return df
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()
    return pd.DataFrame()

def append_event(row: dict):
    cols = ["ts","image_name","pred_item","pred_conf","final_item","final_sku","final_category",
            "overridden","correct","lighting","latency_ms","staff_id"]
    for k in cols:
        row.setdefault(k, None)
    df = pd.DataFrame([row], columns=cols)
    header = not (LOGS / "events.csv").exists()
    df.to_csv(LOGS / "events.csv", mode="a", header=header, index=False)
    # Mirror minimal row for lighting eval (simple)
    df.to_csv(LOGS / "lighting_eval.csv", mode="a", header=not (LOGS / "lighting_eval.csv").exists(), index=False)


def compute_latency_stats(ev: pd.DataFrame):
    if ev.empty or "latency_ms" not in ev.columns: 
        return 0,0,0
    xs = pd.to_numeric(ev["latency_ms"], errors="coerce").dropna()
    if xs.empty: 
        return 0,0,0
    p50 = float(np.percentile(xs, 50))
    p95 = float(np.percentile(xs, 95))
    return round(p50,1), round(p50,1), round(p95,1)


def compute_accuracy(ev: pd.DataFrame):
    if ev.empty or "correct" not in ev.columns: 
        return 0.0
    c = _to_bool_series(ev["correct"])
    return round(100.0 * c.mean(), 2)


def compute_override_rate(ev: pd.DataFrame):
    if ev.empty or "overridden" not in ev.columns: 
        return 0.0
    o = _to_bool_series(ev["overridden"])
    return round(100.0 * o.mean(), 2)


def compute_fairness_by_category(ev: pd.DataFrame, catalog: pd.DataFrame):
    if ev.empty:
        return pd.DataFrame(columns=["Category","TP","FP","FN","Precision","Recall","F1"])
    tmp = ev.copy()
    pred_map = catalog.set_index("Item")["Category"].to_dict()
    tmp["pred_category"] = tmp["pred_item"].map(pred_map).fillna("Unknown")
    if "correct" in tmp.columns:
        tmp["correct"] = _to_bool_series(tmp["correct"])
    else:
        tmp["correct"] = False
    if "overridden" in tmp.columns:
        tmp["overridden"] = _to_bool_series(tmp["overridden"])
    else:
        tmp["overridden"] = False
    tmp["Category"] = tmp.get("final_category", pd.Series(dtype=object)).fillna("Unknown")

    tp = tmp[tmp["correct"]].groupby("Category").size()
    fp = tmp[(~tmp["correct"]) & (tmp["pred_category"] == tmp["Category"])].groupby("Category").size()
    fn = tmp[tmp["overridden"]].groupby("Category").size()

    cats = sorted(set(list(tp.index) + list(fp.index) + list(fn.index)))
    rows = []
    for c in cats:
        TP = int(tp.get(c, 0))
        FP = int(fp.get(c, 0))
        FN = int(fn.get(c, 0))
        precision = TP / (TP + FP) if (TP + FP) else 0.0
        recall    = TP / (TP + FN) if (TP + FN) else 0.0
        f1 = (2*precision*recall)/(precision+recall) if (precision+recall) else 0.0
        rows.append({"Category": c, "TP": TP, "FP": FP, "FN": FN,
                     "Precision": round(precision,3), "Recall": round(recall,3), "F1": round(f1,3)})
    out = pd.DataFrame(rows)
    out.to_csv(LOGS / "fairness_categories.csv", index=False)
    return out

def load_all_receipts():
    cols = ["item","sku","category","price","confidence","lighting","overridden","pred_item","ts"]
    rows = []
    for f in glob.glob(str(SESSIONS / "receipt_*.csv")):
        try:
            df = pd.read_csv(f)
            for c in cols:
                if c not in df.columns:
                    df[c] = None
            df["__receipt_file"] = os.path.basename(f)
            rows.append(df[cols + ["__receipt_file"]])
        except Exception:
            continue
    if rows:
        return pd.concat(rows, ignore_index=True)
    return pd.DataFrame(columns=cols + ["__receipt_file"])

# --------------------------
# Item resolution helpers (ROBUST)
# --------------------------
def find_item_row(name: str, catalog: pd.DataFrame):
    """Find a catalog row by item name: exact, casefold, token/substring."""
    if "Item" not in catalog.columns or not isinstance(name, str) or not name.strip():
        return None
    name_cf = name.casefold().strip()

    # 1) exact (case-insensitive)
    hit = catalog[catalog["Item"].astype(str).str.casefold().eq(name_cf)]
    if not hit.empty:
        return hit.iloc[0]

    # 2) token / word-boundary match on first token
    tok = name.split()[0]
    patt = rf"\b{re.escape(tok)}\b"
    hit = catalog[catalog["Item"].astype(str).str.contains(patt, case=False, na=False, regex=True)]
    if not hit.empty:
        return hit.iloc[0]

    # 3) loose contains
    hit = catalog[catalog["Item"].astype(str).str.contains(re.escape(name), case=False, na=False)]
    if not hit.empty:
        return hit.iloc[0]
    return None

def resolve_to_catalog_item(pred_label: str, catalog: pd.DataFrame):
    row = find_item_row(pred_label, catalog)
    return None if row is None else str(row["Item"])

# --------------------------
# Session state
# --------------------------
if "cart" not in st.session_state:
    st.session_state.cart = []
if "lighting" not in st.session_state:
    st.session_state.lighting = "Normal"
if "threshold" not in st.session_state:
    st.session_state.threshold = 0.95

catalog = load_catalog()

# --------------------------
# Tabs
# --------------------------
tab_scan, tab_cart, tab_metrics, tab_exports, tab_graphs = st.tabs(
    ["📷 Scan", "🧺 Cart", "📈 Metrics", "⬇️ Exports", "📊 Graphs"]
)

# ===============================================================
# SCAN TAB
# ===============================================================
with tab_scan:
    st.subheader("Scan Item")
    lcol, rcol = st.columns([2,1], gap="large")

    with rcol:
        st.session_state.lighting = st.selectbox("Lighting", ["Normal","Dim","Glare","Backlit"],
                                                 index=["Normal","Dim","Glare","Backlit"].index(st.session_state.lighting))
        st.session_state.threshold = st.slider("Acceptance Threshold (Accuracy target ≥ 95%)",
                                               0.5, 0.99, st.session_state.threshold, 0.01)
        staff_id = st.text_input("Staff ID (for override audit)", value="")

    with lcol:
        uploaded = st.file_uploader("Upload a product image", type=["png","jpg","jpeg"])
        sample_files = sorted([p.name for p in SAMPLES.glob("*") if p.suffix.lower() in {".png",".jpg",".jpeg"}])
        sample = st.selectbox("Or pick a sample", ["<none>"] + sample_files)

        img, img_name = None, None
        if uploaded is not None:
            try:
                img = Image.open(uploaded).convert("RGB")
                img_name = uploaded.name
            except Exception as e:
                st.error(f"Cannot read image: {e}")
        elif sample != "<none>":
            ip = SAMPLES / sample
            img = Image.open(ip).convert("RGB")
            img_name = ip.name

        if img is not None:
            st.image(img, caption=img_name, use_column_width=True)

            # Simulated classifier from filename
            base = os.path.splitext(img_name)[0]
            pred_label = base.split("_")[0].replace("-", " ").title()
            pred_conf = round(random.uniform(0.70, 0.99), 3)

            st.info(f"Predicted: **{pred_label}** • Confidence {pred_conf:.2f}")
            low_conf = pred_conf < st.session_state.threshold

            # Override control
            st.markdown("**Confirm or Override**")
            colA, colB = st.columns([1,2])
            with colA:
                correct_chk = st.checkbox("Prediction is correct", value=not low_conf)
            with colB:
                do_override = st.checkbox("Override (select actual item)", value=low_conf)

            # Resolve final catalog row robustly
            final_row = None
            if do_override:
                picked = st.selectbox("Select actual item", catalog["Item"].tolist())
                final_row = find_item_row(picked, catalog)
            else:
                canon = resolve_to_catalog_item(pred_label, catalog)
                final_row = find_item_row(canon, catalog) if canon is not None else None

            if st.button("➕ Add to cart", type="primary"):
                if final_row is None:
                    st.error("Selected item not found in catalog. Please check products.csv.")
                    st.stop()

                final_item = str(final_row["Item"])
                final_sku  = str(final_row["SKU"])
                final_cat  = str(final_row["Category"])
                final_price = float(final_row["Price"])

                # latency simulation
                latency_ms = random.randint(50, 180)
                time.sleep(latency_ms/1000)

                # add to cart (session)
                st.session_state.cart.append({
                    "item": final_item, "sku": final_sku, "category": final_cat, "price": final_price,
                    "confidence": float(pred_conf), "lighting": st.session_state.lighting,
                    "overridden": bool(do_override), "pred_item": pred_label,
                    "ts": datetime.utcnow().isoformat(timespec="seconds")+"Z",
                })

                # log event
                append_event({
                    "ts": datetime.utcnow().isoformat(timespec="seconds")+"Z",
                    "image_name": img_name,
                    "pred_item": pred_label,
                    "pred_conf": float(pred_conf),
                    "final_item": final_item,
                    "final_sku": final_sku,
                    "final_category": final_cat,
                    "overridden": bool(do_override),
                    "correct": bool(correct_chk and not do_override),
                    "lighting": st.session_state.lighting,
                    "latency_ms": latency_ms,
                    "staff_id": staff_id,
                })
                st.success(f"Added {final_item} • {'OVERRIDDEN' if do_override else 'CONFIRMED'}")
                st.rerun()  # modern API

# ===============================================================
# CART TAB
# ===============================================================
with tab_cart:
    st.subheader("Cart")
    if st.session_state.cart:
        cart_df = pd.DataFrame(st.session_state.cart)
        cart_df["price"] = pd.to_numeric(cart_df["price"], errors="coerce").fillna(0.0)
        st.dataframe(cart_df, use_container_width=True, hide_index=True)
        subtotal = cart_df["price"].sum()
        st.metric("Subtotal", f"${subtotal:.2f}")

        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("🧾 Checkout & Save Receipt", type="primary"):
                rid = f"receipt_{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"
                out = SESSIONS / f"{rid}.csv"
                cart_df.to_csv(out, index=False)
                st.session_state.cart = []
                st.success(f"Saved {out.name}")
        with c2:
            if st.button("Remove last item"):
                st.session_state.cart.pop()
                st.toast("Removed last item")
        with c3:
            if st.button("Clear cart"):
                st.session_state.cart = []
                st.toast("Cart cleared")
    else:
        st.info("Cart is empty. Add from the Scan tab.")

# ===============================================================
# METRICS TAB
# ===============================================================
with tab_metrics:
    st.subheader("KPI & Telemetry")
    ev = load_events()

    # KPI Baseline vs Expected for slide math
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        baseline_queue = st.number_input("Baseline Avg Queue (min)", value=7.5, step=0.5)
    with k2:
        expected_queue = st.number_input("Expected Avg Queue (min)", value=1.25, step=0.25)
    with k3:
        baseline_acc = st.number_input("Baseline Accuracy (%)", value=82.0, step=1.0)
    with k4:
        expected_acc = st.number_input("Expected Accuracy (%)", value=96.0, step=0.5)

    q_drop_pct = 0.0 if baseline_queue<=0 else (baseline_queue - expected_queue)/baseline_queue * 100.0
    acc_gain_pp = expected_acc - baseline_acc
    st.write(f"- Queue time improvement: **{q_drop_pct:.1f}%**")
    st.write(f"- Accuracy improvement: **{acc_gain_pp:.1f} pp**")

    # Telemetry cards
    total_scans = len(ev)
    acc = compute_accuracy(ev)
    over = compute_override_rate(ev)
    med, p50, p95 = compute_latency_stats(ev)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Scans", total_scans)
    c2.metric("Accuracy (%)", f"{acc}")
    c3.metric("Override Rate (%)", f"{over}")
    c4.metric("Latency p50 / p95 (ms)", f"{p50} / {p95}")

    # Fairness table preview
    fair_df = compute_fairness_by_category(ev, load_catalog())
    if not fair_df.empty:
        st.markdown("### Fairness by Category (F1)")
        st.dataframe(fair_df, use_container_width=True, hide_index=True)

    # Lighting analysis
    if not ev.empty:
        st.markdown("### Lighting Analysis")
        by_l = ev.groupby("lighting").agg(
            scans=("lighting","count"),
            acc=("correct", lambda s: 100.0 * _to_bool_series(s).mean()),
            latency_p95=("latency_ms", lambda s: np.percentile(pd.to_numeric(s, errors='coerce').dropna(),95)
                         if pd.to_numeric(s, errors='coerce').notna().any() else 0.0)
        ).reset_index()
        st.dataframe(by_l, use_container_width=True, hide_index=True)

# ===============================================================
# EXPORTS TAB
# ===============================================================
with tab_exports:
    st.subheader("Exports for Power BI / Assessment")
    st.write("- `logs/events.csv`")
    st.write("- `logs/lighting_eval.csv`")
    st.write("- `logs/fairness_categories.csv`")
    st.write("- `sessions/receipt_*.csv`")

    # Download buttons
    for fname in ["events.csv","lighting_eval.csv","fairness_categories.csv"]:
        fpath = LOGS / fname
        if fpath.exists():
            st.download_button(f"Download {fname}", data=fpath.read_bytes(), file_name=fname)

# ===============================================================
# GRAPHS TAB
# ===============================================================
with tab_graphs:
    st.subheader("📊 Visual Analytics")
    ev = load_events()
    receipts_df = load_all_receipts()

    if ev.empty and receipts_df.empty:
        st.info("No data to visualize yet.")
    else:
        # Volume & Top Movers
        st.markdown("### Volume & Top Movers")
        cvol1, cvol2 = st.columns(2)
        with cvol1:
            if not ev.empty:
                top_items = ev["final_item"].value_counts().reset_index()
                top_items.columns = ["Item","Scans"]
                st.caption("Top Items (by scans)")
                st.bar_chart(top_items.set_index("Item"))
            elif not receipts_df.empty:
                top_items = receipts_df["item"].value_counts().reset_index()
                top_items.columns = ["Item","Sold"]
                st.caption("Top Items (by cart lines)")
                st.bar_chart(top_items.set_index("Item"))
        with cvol2:
            sums = {}
            for f in glob.glob(str(SESSIONS / "receipt_*.csv")):
                try:
                    ts = os.path.basename(f).split("_")[1]  # YYYYMMDD-HHMMSS
                    dt_obj = datetime.strptime(ts, "%Y%m%d-%H%M%S")
                    df = pd.read_csv(f)
                    sums[dt_obj] = float(pd.to_numeric(df.get("price", pd.Series(dtype=float)), errors="coerce").sum())
                except Exception:
                    continue
            if sums:
                trend = pd.DataFrame({"ts": list(sums.keys()), "subtotal": list(sums.values())}).sort_values("ts")
                trend.set_index("ts", inplace=True)
                st.caption("Revenue Trend (by receipt)")
                st.line_chart(trend)

        st.divider()

        # Confidence & Latency
        st.markdown("### Confidence & Latency Distributions")
        cl1, cl2 = st.columns(2)
        with cl1:
            if not receipts_df.empty and "confidence" in receipts_df.columns:
                conf = pd.to_numeric(receipts_df["confidence"], errors="coerce").dropna()
                if not conf.empty:
                    bins = pd.cut(conf, bins=[0.0,0.6,0.7,0.8,0.9,0.95,1.0])
                    dist = bins.value_counts().sort_index().reset_index()
                    dist.columns = ["Confidence Bin", "Count"]
                    dist["Confidence Bin"] = dist["Confidence Bin"].astype(str)
                    # use dataframe with explicit x/y columns to avoid Interval index
                    st.caption("Confidence Histogram")
                    st.bar_chart(data=dist, x="Confidence Bin", y="Count")
        with cl2:
            if not ev.empty and "latency_ms" in ev.columns:
                lat = pd.to_numeric(ev["latency_ms"], errors="coerce").dropna()
                if not lat.empty:
                    bins = pd.cut(lat, bins=[0,50,100,150,200,300,500,1000])
                    dist = bins.value_counts().sort_index().reset_index()
                    dist.columns = ["Latency Bin (ms)", "Count"]
                    dist["Latency Bin (ms)"] = dist["Latency Bin (ms)"].astype(str)
                    st.caption("Latency Histogram")
                    st.bar_chart(data=dist, x="Latency Bin (ms)", y="Count")

        st.divider()

        # Lighting Analysis
        st.markdown("### Lighting Analysis (Accuracy & p95 Latency)")
        if not ev.empty:
            by_l = ev.groupby("lighting").agg(
                scans=("lighting","count"),
                acc=("correct", lambda s: 100.0*s.fillna(False).mean()),
                latency_p95=("latency_ms", lambda s: np.percentile(pd.to_numeric(s, errors='coerce').dropna(),95)
                             if pd.to_numeric(s, errors='coerce').notna().any() else 0.0)
            ).reset_index()
            lcol1, lcol2 = st.columns(2)
            with lcol1:
                st.caption("Accuracy by Lighting (%)")
                st.bar_chart(by_l.set_index("lighting")[["acc"]])
            with lcol2:
                st.caption("p95 Latency by Lighting (ms)")
                st.bar_chart(by_l.set_index("lighting")[["latency_p95"]])

        st.divider()

        # Fairness by Category
        st.markdown("### Fairness by Category (F1)")
        fair_df = compute_fairness_by_category(ev, load_catalog()) if not ev.empty else pd.DataFrame()
        if not fair_df.empty:
            st.bar_chart(fair_df.set_index("Category")[["F1"]])
            st.dataframe(fair_df, use_container_width=True, hide_index=True)

        st.divider()

        # Confusion Table
        st.markdown("### Confusion Table (Predicted vs Final Item)")
        if not ev.empty:
            tab = (
                ev.assign(pred=lambda d: d["pred_item"].fillna("∅"),
                          final=lambda d: d["final_item"].fillna("∅"))
                  .pivot_table(index="final", columns="pred", values="ts", aggfunc="count", fill_value=0)
            )
            if not tab.empty:
                st.dataframe(tab, use_container_width=True)
