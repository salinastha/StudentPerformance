import streamlit as st
import pandas as pd
import plotly.express as px

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="Student Performance Dashboard", layout="wide")

# Custom CSS for background + text colors
page_style = """
<style>
[data-testid="stAppViewContainer"] {
    background-color: #454b54; /* dark gray-blue background */
    color: #ffffff; /* text white */
}
[data-testid="stSidebar"] {
    background-color: #92a8d1; /* sidebar background */
    color: #000000;
}
[data-testid="stHeader"] {
    background: rgba(0,0,0,0); /* transparent header */
}
</style>
"""
st.markdown(page_style, unsafe_allow_html=True)

# -------------------------------
# Helper function for consistent figure styling
# -------------------------------
def style_fig(fig, bar_color="#92a8d1"):
    fig.update_layout(
        plot_bgcolor="#f0f4f7",   # light background inside chart
        paper_bgcolor="#f0f4f7",  # light background around chart
        font=dict(color="black"),
        xaxis=dict(color="black"),
        yaxis=dict(color="black"),
        title=dict(font=dict(color="black"))
    )
    return fig

# -------------------------------
# Load dataset
# -------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("dataset_final.csv")  # replace with your dataset
    return df

df = load_data()
# -------------------------------
# Sidebar Navigation with styled buttons
# -------------------------------
st.sidebar.title("Academic Year 2025")

# Custom CSS for sidebar buttons

button_style = """
<style>
    /* 1. Target the button container in the sidebar */
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
        background-color: transparent !important; /* Makes it the same as sidebar */
        color: #000000 !important;               /* Black text */
        border: none !important;                 /* Removes the white box */
        box-shadow: none !important;             /* Removes the shadow */
        width: 100% !important;
        display: block !important;
        text-align: left !important;
        padding: 0.5rem !important;
    }

    /* 2. Target the Hover state */
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
        background-color: #454b54 !important;    /* Dark gray from your main theme */
        color: #ffffff !important;               /* White text on hover */
        border-radius: 5px !important;
    }

    /* 3. Hide the little 'help' icon if it's bothering you */
    [data-testid="stSidebar"] .stActionButton {
        display: none !important;
    }
</style>
"""
st.markdown(button_style, unsafe_allow_html=True)

section = None
if st.sidebar.button("Overview", help="View project overview"):
    section = "Overview"
elif st.sidebar.button("Exploratory Data", help="Explore dataset correlations and scatterplots"):
    section = "Exploratory Data"
elif st.sidebar.button("OLS Regression", help="See regression coefficients and interpretation"):
    section = "OLS Regression"
elif st.sidebar.button("ML Models", help="Compare model performances"):
    section = "ML Models"
elif st.sidebar.button("Clustering", help="View student segmentation clusters"):
    section = "Clustering"
elif st.sidebar.button("Recommendations", help="Get tailored recommendations"):
    section = "Recommendations"

# Default section if none clicked
if section is None:
    section = "Overview"

# -------------------------------
# Overview
# -------------------------------
if section == "Overview":
    st.header("Student Performance Analysis")
    st.write("Predicting Academic Success Through Behavioral and Lifestyle Factors")

        # KPI metrics with styled cards
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"""
            <div style="background-color:#f0f4f7; padding:15px; border-radius:8px; text-align:center;">
                <h4 style="color:#333333;">Sample Size</h4>
                <h2 style="color:#2a4d69;">{len(df)}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""
            <div style="background-color:#f0f4f7; padding:15px; border-radius:8px; text-align:center;">
                <h4 style="color:#333333;">Variables</h4>
                <h2 style="color:#2a4d69;">{df.shape[1]}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            f"""
            <div style="background-color:#f0f4f7; padding:15px; border-radius:8px; text-align:center;">
                <h4 style="color:#333333;">Avg Exam Score</h4>
                <h2 style="color:#2a4d69;">{df['exam_score'].mean():.2f}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Figures side-by-side
    st.subheader("Dataset Snapshot")
    colA, colB = st.columns(2)

    with colA:
        fig_overview = px.histogram(df, x="exam_score", nbins=30, title="Distribution of Exam Scores")
        fig_overview.update_traces(marker_color="#92a8d1")
        st.plotly_chart(style_fig(fig_overview), use_container_width=True)

    with colB:
        if "academic_level" in df.columns:
            avg_scores = df.groupby("academic_level")["exam_score"].mean().reset_index()
            fig_level = px.bar(avg_scores, x="academic_level", y="exam_score",
                               title="Average Exam Score by Level",
                               color_discrete_sequence=["#92a8d1"])
            st.plotly_chart(style_fig(fig_level), use_container_width=True)
        else:
            st.info("Academic level column not found in dataset.")

# -------------------------------
# Exploratory Data
# -------------------------------
elif section == "Exploratory Data":
    st.header("Exploratory Data Analysis")

    # Correlation Heatmap
    st.subheader("Correlation Heatmap")
    corr = df.corr(numeric_only=True)
    fig_corr = px.imshow(
        corr.round(2),
        text_auto=True,
        aspect="auto",
        title="Correlation Heatmap",
        width=600,
        height=500,
        color_continuous_scale="RdBu"
    )
    fig_corr.update_traces(textfont_size=10, textfont_color="black")
    fig_corr.update_xaxes(tickangle=45, tickfont=dict(size=10, color="black"))
    fig_corr.update_yaxes(tickfont=dict(size=10, color="black"))
    st.plotly_chart(style_fig(fig_corr), use_container_width=True)

    # Scatterplots and boxplots
    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Productivity vs Exam Score")
        fig3 = px.scatter(df, x="productivity_score", y="exam_score", color="academic_level")
        st.plotly_chart(style_fig(fig3), use_container_width=True)
    with col4:
        st.subheader("Burnout vs Exam Score")
        fig4 = px.scatter(df, x="burnout_level", y="exam_score", color="academic_level")
        st.plotly_chart(style_fig(fig4), use_container_width=True)

    col5, col6 = st.columns(2)
    with col5:
        st.subheader("Focus Index vs Exam Score")
        fig5 = px.scatter(df, x="focus_index", y="exam_score", color="academic_level")
        st.plotly_chart(style_fig(fig5), use_container_width=True)
    with col6:
        st.subheader("Internet Quality vs Exam Score")
        fig6 = px.box(df, x="internet_quality", y="exam_score")
        st.plotly_chart(style_fig(fig6), use_container_width=True)

# -------------------------------
# OLS Regression
# -------------------------------
elif section == "OLS Regression":
    st.header("OLS Regression Results")
    st.write("""
    - R² = 83.4%  
    - Productivity (+0.477) and Focus (+0.267) are significant positive predictors  
    - Burnout (-0.185) is the strongest negative predictor  
    """)
    coef_data = pd.DataFrame({
        "Variable": ["Productivity", "Focus Index", "Burnout", "Study Hours", "Sleep Hours", "Social Media Hours"],
        "Coefficient": [0.477, 0.267, -0.185, 0.052, -0.068, -0.036]
    })
    fig_coef = px.bar(coef_data, x="Coefficient", y="Variable", orientation="h", title="OLS Coefficients",
                      color_discrete_sequence=["#92a8d1"])
    st.plotly_chart(style_fig(fig_coef), use_container_width=True)
    st.write("""
    - Productivity Score is the strongest positive predictor (coef = +0.477).  
    - Burnout Level shows the strongest negative impact (coef = -0.185).  
    """)

# -------------------------------
# ML Models
# -------------------------------
elif section == "ML Models":
    st.header("Machine Learning Models")
    st.write("Comparing OLS, Random Forest, and XGBoost performance.")
    model_data = pd.DataFrame({
        "Model": ["OLS Regression", "XGBoost", "Random Forest"],
        "R2": [83.4, 86.5, 92.5],
        "MAE": [None, 3.49, 2.60]
    })
    fig_perf = px.bar(model_data, x="Model", y="R2", text="R2", title="Model R² Comparison",
                      color_discrete_sequence=["#92a8d1"])
    st.plotly_chart(style_fig(fig_perf), use_container_width=True)
    st.caption("Random Forest achieves the highest performance, followed by XGBoost, while OLS Regression has the lowest.")

# -------------------------------
# Clustering
# -------------------------------
elif section == "Clustering":
    st.header("Student Segmentation (K-Means Clusters)")
    st.write("""
    - Cluster 0: Burnt-Out Strivers  
    - Cluster 1: Efficient High-Achievers  
    - Cluster 2: Passive Learners  
    """)
    cluster_data = pd.DataFrame({
        "Cluster": ["Burnt-Out Strivers", "Efficient High-Achievers", "Passive Learners"],
        "Count": [1500, 2000, 1500]
    })
    fig_cluster = px.pie(cluster_data, names="Cluster", values="Count", title="Cluster Distribution",
                         color_discrete_sequence=["#92a8d1", "#748299", "#a3b5d9"])
    st.plotly_chart(style_fig(fig_cluster), use_container_width=True)

# -------------------------------
# Recommendations
# -------------------------------
elif section == "Recommendations":
    st.header("Recommendations")
    st.write("""
    **Group 0: Burnt-Out Strivers**  
    - Stress management workshops  
    - Balanced study schedules  

    **Group 1: Efficient High-Achievers**  
    - Peer mentoring roles  
    - Knowledge sharing sessions  

    **Group 2: Passive Learners**  
    - Focus and concentration training  
    - Study skills workshops (Pomodoro, active recall)  
    - Reduce raw study hours, increase intensity  

    **Strategic Peer-Learning Pairs**  
    - Pair Group 1 with Group 2 for weekly study sessions  
    - Expected outcomes: +15–20% score improvement, -30% burnout  
    """)
