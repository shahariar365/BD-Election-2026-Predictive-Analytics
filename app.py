import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

# পেজ কনফিগারেশন
st.set_page_config(
    page_title="Bangladesh Election 2026 | Predictive Analytics",
    page_icon="🗳️",
    layout="wide",
)

# আধুনিক লুকের জন্য কাস্টম CSS
st.markdown("""
<style>
.main { background-color: #F0F2F6; }
.stMetric { background-color: #FFFFFF; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
</style>
""", unsafe_allow_html=True)

# ডেটা এবং মডেল লোড
@st.cache_data
def load_data():
    # নতুন ফাইলটির নাম ব্যবহার করুন
    df = pd.read_csv("final_dashboard_data.csv")
    return df

@st.cache_resource
def load_model():
    model = joblib.load("election_rf_model.pkl")
    return model

df = load_data()
model = load_model()

# --- সাইডবার ---
st.sidebar.title("🛠️ Control Panel")
st.sidebar.markdown("---")

all_districts = ["All Districts"] + sorted(df["district"].unique().tolist())
selected_district = st.sidebar.selectbox("Select a District to Analyze:", options=all_districts)

if selected_district == "All Districts":
    filtered_df = df
else:
    filtered_df = df[df["district"] == selected_district]

st.sidebar.header("🔮 Prediction Engine")
st.sidebar.info("Adjust factors to predict seat outcome.")

lit = st.sidebar.slider("Literacy Rate (%)", int(df['Literacy_Rate_Overall'].min()), int(df['Literacy_Rate_Overall'].max()), int(df['Literacy_Rate_Overall'].mean()))
neet = st.sidebar.slider("Youth Unemployment (NEET) (%)", int(df['NEET_Youth_Percent'].min()), int(df['NEET_Youth_Percent'].max()), int(df['NEET_Youth_Percent'].mean()))
internet = st.sidebar.slider("Internet Usage (%)", int(df['Internet_Usage_Percent'].min()), int(df['Internet_Usage_Percent'].max()), int(df['Internet_Usage_Percent'].mean()))
pucca = st.sidebar.slider("Wealth Index (Pucca House %)", int(df['Wealth_Proxy_Pucca_House_Percent'].min()), int(df['Wealth_Proxy_Pucca_House_Percent'].max()), int(df['Wealth_Proxy_Pucca_House_Percent'].mean()))

if st.sidebar.button("Predict Winning Party"):
    input_dict = {c: filtered_df[c].mean(numeric_only=True) for c in model.feature_names_in_}
    input_dict.update({
        'Literacy_Rate_Overall': lit, 'NEET_Youth_Percent': neet,
        'Internet_Usage_Percent': internet, 'Wealth_Proxy_Pucca_House_Percent': pucca
    })
    
    input_df = pd.DataFrame([input_dict])
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    
    prob_df = pd.DataFrame({'Party': model.classes_, 'Probability': probabilities})
    fig_prob = px.bar(prob_df, x='Party', y='Probability', color='Party', title="Prediction Confidence")
    st.sidebar.plotly_chart(fig_prob, use_container_width=True)

# --- মূল পেইজ ---
st.title("Bangladesh Election 2026: Big Data Insights")
st.markdown(f"### Deep Dive Analysis for: **{selected_district}**")

winner_counts = filtered_df['Winning_Party'].value_counts()
col1, col2, col3, col4 = st.columns(4)
col1.metric("Constituencies Analyzed", len(filtered_df))
col2.metric("Avg. Voter Turnout", f"{filtered_df['Turnout_Percentage'].mean():.2f}%")
col3.metric("BNP Led Seats", winner_counts.get('BNP_Led', 0))
col4.metric("Avg. Internet Usage", f"{filtered_df['Internet_Usage_Percent'].mean():.2f}%")

st.divider()

# ভিজ্যুয়ালাইজেশন ট্যাব
tab1, tab2, tab3 = st.tabs(["📊 Election Statistics", "📈 Socio-Economic Analysis", "🌐 Geographic & Cluster View"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"Winning Parties in {selected_district}")
        fig_pie = px.pie(filtered_df, names='Winning_Party', hole=.4)
        st.plotly_chart(fig_pie, use_container_width=True)
    with c2:
        st.subheader("Voter Turnout Distribution")
        fig_hist = px.histogram(filtered_df, x='Turnout_Percentage', nbins=20)
        st.plotly_chart(fig_hist, use_container_width=True)
    
    # নতুন যোগ করা ডিভিশন চার্ট
    st.subheader("Winning Party Distribution Across Divisions")
    fig_div = px.histogram(df, x='Division', color='Winning_Party', barmode='group', title='Party Performance by Division')
    st.plotly_chart(fig_div, use_container_width=True)

with tab2:
    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Literacy vs. Voter Turnout")
        fig_scatter = px.scatter(filtered_df, x="Literacy_Rate_Overall", y="Turnout_Percentage",
                                 color="Winning_Party", trendline="ols", hover_name="Constituency")
        st.plotly_chart(fig_scatter, use_container_width=True)
    with c4:
        # নতুন যোগ করা বাবল চার্ট (Wealth, Literacy & Turnout)
        st.subheader("Wealth, Literacy & Turnout Relation")
        fig_bubble = px.scatter(df, x="Wealth_Proxy_Pucca_House_Percent", y="Literacy_Rate_Overall",
                                size="Turnout_Percentage", color="Winning_Party", hover_name="Constituency",
                                size_max=40, title="Bubble size indicates Voter Turnout")
        st.plotly_chart(fig_bubble, use_container_width=True)
    
    # নতুন যোগ করা হিটম্যাপ
    st.subheader("Correlation Heatmap of Key Factors")
    corr_cols = ['Turnout_Percentage', 'Literacy_Rate_Overall', 'Internet_Usage_Percent', 'Wealth_Proxy_Pucca_House_Percent', 'Unemployment_Rate']
    corr_matrix = df[corr_cols].corr()
    fig_heatmap = go.Figure(data=go.Heatmap(
                   z=corr_matrix.values,
                   x=corr_matrix.columns,
                   y=corr_matrix.columns,
                   colorscale='Viridis',
                   colorbar=dict(title='Correlation')))
    st.plotly_chart(fig_heatmap, use_container_width=True)

with tab3:
    st.subheader("Socio-Economic Clusters (3D View)")
    # এখন 'prediction' কলামটি কাজ করবে
    fig_3d = px.scatter_3d(filtered_df, x='Literacy_Rate_Overall', y='Internet_Usage_Percent', z='Wealth_Proxy_Pucca_House_Percent',
                           color='prediction', symbol='Winning_Party', size='Turnout_Percentage', 
                           title="3D Cluster: Literacy, Internet & Wealth (Size represents Turnout)",
                           labels={'prediction': 'Economic Cluster'}, opacity=0.8)
    st.plotly_chart(fig_3d, use_container_width=True)
    

# ফুটার
st.divider()
st.caption("CSE488 Term Project | Spring 2026 | Developed by Shahariar Rahman Rafi | using PySpark & Streamlit")