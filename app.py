# Page Configuration - MUST BE FIRST
import streamlit as st
st.set_page_config(
    page_title="Retention Audit",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import io

# Premium SaaS CSS Styling (Dark Mode Compatible)
st.markdown("""
<style>
    /* Reduce top padding for cleaner look */
    .block-container {
        padding-top: 1rem;
        padding-bottom: 0.5rem;
    }
    
    /* Dark Mode Metric Cards - Tight Alignment */
    [data-testid="stMetric"] {
        background-color: #1E1E1E !important;
        border: 1px solid #333333 !important;
        border-radius: 8px !important;
        padding: 0.75rem 1rem !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.3) !important;
        margin-bottom: 0 !important;
        height: 100% !important;
    }
    
    /* Ensure metric containers have equal height */
    [data-testid="column"] > div {
        display: flex;
        flex-direction: column;
    }
    
    [data-testid="stMetric"] {
        flex: 1;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    
    /* Metric text colors for dark mode */
    [data-testid="stMetric"] > div {
        color: #FFFFFF !important;
    }
    
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 600;
        color: #FFFFFF !important;
        margin-top: 0.25rem !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: #E0E0E0 !important;
        font-size: 0.9rem !important;
        margin-bottom: 0 !important;
    }
    
    [data-testid="stMetricDelta"] {
        color: #E0E0E0 !important;
        font-size: 0.85rem !important;
    }
    
    /* Tight spacing for containers */
    .element-container {
        margin-bottom: 0.75rem !important;
    }
    
    /* Reduce spacing between columns */
    [data-testid="column"] {
        padding-left: 0.5rem !important;
        padding-right: 0.5rem !important;
    }
    
    [data-testid="column"]:first-child {
        padding-left: 0 !important;
    }
    
    [data-testid="column"]:last-child {
        padding-right: 0 !important;
    }
    
    /* Hide Streamlit menu and footer */
    #MainMenu {
        visibility: hidden !important;
    }
    
    header {
        visibility: hidden !important;
    }
    
    footer {
        visibility: hidden !important;
    }
    
    /* Hide the default Streamlit hamburger menu */
    .stDeployButton {
        display: none !important;
    }
    
    /* Additional spacing adjustments */
    .stApp > header {
        background-color: transparent;
        visibility: hidden !important;
    }
    
    /* Remove extra margin from markdown elements */
    .stMarkdown {
        margin-bottom: 0.5rem !important;
    }
    
    /* Tighten file uploader spacing */
    [data-testid="stFileUploader"] {
        margin-bottom: 0.5rem !important;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.title("Retention Audit")
st.caption("Customer Churn Analysis & Cancellation Cliff Detection")

# Sidebar
with st.sidebar:
    st.header("Data Format Guide")
    st.markdown("""
    **Required Columns:**
    - **Customer ID**: Unique identifier
    - **Subscription Start Date**: Start date
    - **Subscription End Date** or **Cancellation Date**: End date (optional for active customers)
    
    **Alternative Format:**
    - **tenure**: Duration in days/months
    - **Churn**: "Yes"/"No" or True/False
    
    **Supported Date Formats:**
    - YYYY-MM-DD, MM/DD/YYYY, DD-MM-YYYY
    - Most standard date formats
    """)
    
    st.markdown("---")
    st.caption("No file uploaded? A demo dataset will be generated automatically.")


def generate_dummy_data():
    """Generate realistic dummy data for a Coffee Subscription service."""
    np.random.seed(42)
    
    n_customers = 500
    base_date = datetime(2023, 1, 1)
    
    customer_ids = [f"CUST-{i:04d}" for i in range(1, n_customers + 1)]
    
    # Generate start dates over the past year
    days_back = np.random.randint(0, 365, n_customers)
    start_dates = [base_date + timedelta(days=int(d)) for d in days_back]
    
    end_dates = []
    
    # Create realistic churn patterns:
    # - Day 30 cliff (trial period ends)
    # - Day 60 cliff (second billing cycle)
    # - Some random churn throughout
    # - About 40% retention
    
    for i, start_date in enumerate(start_dates):
        days_since_start = (datetime.now() - start_date).days
        
        if days_since_start < 30:
            # Very new customers - mostly active
            if np.random.random() < 0.05:
                end_dates.append(start_date + timedelta(days=np.random.randint(5, 30)))
            else:
                end_dates.append(None)
        elif days_since_start < 60:
            # Around Day 30 cliff - high churn
            if np.random.random() < 0.35:
                # Churn around day 30
                end_dates.append(start_date + timedelta(days=np.random.randint(28, 35)))
            elif np.random.random() < 0.10:
                # Random early churn
                end_dates.append(start_date + timedelta(days=np.random.randint(30, 60)))
            else:
                end_dates.append(None)
        elif days_since_start < 90:
            # Around Day 60 cliff - moderate churn
            if np.random.random() < 0.25:
                end_dates.append(start_date + timedelta(days=np.random.randint(55, 65)))
            elif np.random.random() < 0.10:
                end_dates.append(start_date + timedelta(days=np.random.randint(60, 90)))
            else:
                end_dates.append(None)
        else:
            # Older customers - lower churn rate, but still some
            if np.random.random() < 0.15:
                end_dates.append(start_date + timedelta(days=np.random.randint(90, min(days_since_start, 365))))
            else:
                end_dates.append(None)
    
    df = pd.DataFrame({
        'Customer ID': customer_ids,
        'Subscription Start Date': start_dates,
        'Subscription End Date': end_dates
    })
    
    # Format dates as strings for CSV-like display
    df['Subscription Start Date'] = df['Subscription Start Date'].dt.strftime('%Y-%m-%d')
    df['Subscription End Date'] = df['Subscription End Date'].apply(
        lambda x: x.strftime('%Y-%m-%d') if pd.notna(x) else ''
    )
    
    return df


def parse_date_column(series):
    """Attempt to parse dates from various formats."""
    if series.dtype == 'datetime64[ns]':
        return series
    
    # Try common date formats
    date_formats = [
        '%Y-%m-%d',
        '%m/%d/%Y',
        '%d/%m/%Y',
        '%d-%m-%Y',
        '%Y/%m/%d',
        '%m-%d-%Y',
        '%d.%m.%Y',
        '%Y.%m.%d',
    ]
    
    for fmt in date_formats:
        try:
            parsed = pd.to_datetime(series, format=fmt, errors='coerce')
            if parsed.notna().sum() > parsed.notna().sum() * 0.8:  # If 80%+ parsed successfully
                return parsed
        except:
            continue
    
    # Last resort: let pandas infer
    return pd.to_datetime(series, errors='coerce')


def prepare_survival_data(df):
    """
    Process the dataframe for survival analysis.
    Supports two modes:
    1. Kaggle-style: Pre-calculated tenure and Churn columns
    2. Raw Date: Start/End date columns to calculate duration
    
    Returns:
        tuple: (mode_string, dataframe with 'T' and 'E' columns)
    """
    # Make a copy to avoid modifying original
    df_clean = df.copy()
    
    # Normalize column names (case-insensitive, strip whitespace)
    df_clean.columns = df_clean.columns.str.strip().str.lower()
    
    # MODE 1: Check for Kaggle-style pre-calculated data
    tenure_col = None
    churn_col = None
    
    for col in df_clean.columns:
        col_lower = col.lower().strip()
        if col_lower == 'tenure':
            tenure_col = col
        if col_lower == 'churn':
            churn_col = col
    
    # If both tenure and churn are found, use Kaggle-style mode
    if tenure_col is not None and churn_col is not None:
        # Extract T (duration) from tenure column
        df_result = pd.DataFrame()
        df_result['T'] = pd.to_numeric(df_clean[tenure_col], errors='coerce')
        
        # Extract E (event) from Churn column
        # Handle case sensitivity: "Yes", "yes", "YES", " Yes ", "True", "1", etc.
        churn_values = df_clean[churn_col].astype(str).str.strip().str.lower()
        df_result['E'] = churn_values.isin(['yes', 'true', '1', 'churned', 'churn']).astype(int)
        
        # Remove invalid rows (negative tenure, NaN tenure)
        df_result = df_result[
            (df_result['T'] >= 0) & 
            (df_result['T'].notna())
        ].copy()
        
        if len(df_result) == 0:
            raise ValueError("No valid data rows found in tenure/Churn columns. Please check your data.")
        
        return "Kaggle-style data (tenure & Churn)", df_result
    
    # MODE 2: Raw Date Data (original logic)
    # Try to find relevant columns
    id_col = None
    start_col = None
    end_col = None
    
    for col in df_clean.columns:
        col_lower = col.lower()
        if 'id' in col_lower and id_col is None:
            id_col = col
        if ('start' in col_lower and 'date' in col_lower) or ('subscription' in col_lower and 'start' in col_lower):
            start_col = col
        if ('end' in col_lower and 'date' in col_lower) or ('cancellation' in col_lower and 'date' in col_lower) or ('cancel' in col_lower):
            end_col = col
    
    if start_col is None:
        raise ValueError(
            "Could not detect data format. Expected either:\n"
            "1. Kaggle-style: 'tenure' and 'Churn' columns, OR\n"
            "2. Raw dates: 'Subscription Start Date' and optional 'Subscription End Date' columns"
        )
    
    # Parse dates
    df_clean['start_date'] = parse_date_column(df_clean[start_col])
    
    if end_col:
        df_clean['end_date'] = parse_date_column(df_clean[end_col])
    else:
        df_clean['end_date'] = pd.NaT
    
    # Calculate duration (T) in days
    today = datetime.now()
    df_clean['T'] = df_clean.apply(
        lambda row: (row['end_date'] - row['start_date']).days if pd.notna(row['end_date']) 
        else (today - row['start_date']).days,
        axis=1
    )
    
    # Create event indicator (E): 1 if cancelled, 0 if active
    df_clean['E'] = df_clean['end_date'].notna().astype(int)
    
    # Remove invalid rows
    df_clean = df_clean[
        (df_clean['T'] >= 0) & 
        (df_clean['start_date'].notna())
    ].copy()
    
    if len(df_clean) == 0:
        raise ValueError("No valid data rows found after processing. Please check your dates.")
    
    return "Raw Date data (calculated from dates)", df_clean[['T', 'E']].copy()


def detect_churn_cliff(kmf):
    """Detect the biggest drop in retention (churn cliff)."""
    timeline = kmf.timeline
    # Get the first column of survival_function_ (works with any label)
    survival_prob = kmf.survival_function_.iloc[:, 0].values
    
    if len(timeline) < 2:
        return None, None, None
    
    # Calculate differences between consecutive survival probabilities
    drops = np.diff(survival_prob)
    
    # Find the maximum drop (most negative value)
    max_drop_idx = np.argmin(drops)
    max_drop = drops[max_drop_idx]
    
    # Get the time period where the drop occurs
    cliff_day = timeline[max_drop_idx + 1]
    
    # Calculate percentage drop
    if max_drop_idx < len(survival_prob) - 1:
        survival_before = survival_prob[max_drop_idx]
        survival_after = survival_prob[max_drop_idx + 1]
        pct_drop = ((survival_before - survival_after) / survival_before) * 100
    else:
        pct_drop = abs(max_drop) * 100
    
    return cliff_day, max_drop, pct_drop


def plot_survival_curve_plotly(kmf, cliff_day=None):
    """Create a professional survival curve plot using Plotly."""
    timeline = kmf.timeline
    # Get the first column of survival_function_ (works with any label)
    survival_prob = kmf.survival_function_.iloc[:, 0].values
    
    # Create the main survival curve
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=timeline,
        y=survival_prob,
        mode='lines',
        name='Survival Probability',
        line=dict(color='#1f77b4', width=3),
        fill='tozeroy',
        fillcolor='rgba(31, 119, 180, 0.1)'
    ))
    
    # Add confidence intervals if available
    if kmf.confidence_interval_ is not None and len(kmf.confidence_interval_.columns) >= 2:
        # Get the lower and upper CI columns (typically the 2nd and 3rd columns)
        ci_lower = kmf.confidence_interval_.iloc[:, 0].values
        ci_upper = kmf.confidence_interval_.iloc[:, 1].values
        
        fig.add_trace(go.Scatter(
            x=timeline,
            y=ci_upper,
            mode='lines',
            name='95% CI Upper',
            line=dict(color='rgba(31, 119, 180, 0.2)', width=1, dash='dash'),
            showlegend=False
        ))
        
        fig.add_trace(go.Scatter(
            x=timeline,
            y=ci_lower,
            mode='lines',
            name='95% CI Lower',
            line=dict(color='rgba(31, 119, 180, 0.2)', width=1, dash='dash'),
            fill='tonexty',
            fillcolor='rgba(31, 119, 180, 0.05)',
            showlegend=False
        ))
    
    # Highlight the churn cliff if detected
    if cliff_day is not None:
        # Find the closest point to the cliff day
        cliff_idx = np.argmin(np.abs(timeline - cliff_day))
        cliff_survival = survival_prob[cliff_idx]
        
        fig.add_trace(go.Scatter(
            x=[cliff_day],
            y=[cliff_survival],
            mode='markers+text',
            name='Critical Drop-off Point',
            marker=dict(size=12, color='#dc3545', symbol='x', line=dict(width=2, color='white')),
            text=[f"Day {int(cliff_day)}"],
            textposition='top center',
            showlegend=True,
            textfont=dict(size=10, color='#dc3545')
        ))
    
    fig.update_layout(
        title=dict(
            text='Customer Survival Probability',
            font=dict(size=16, color='#E0E0E0'),
            x=0.5,
            xanchor='center'
        ),
        xaxis=dict(
            title=dict(text='Time (Days)', font=dict(color='#E0E0E0')),
            tickfont=dict(color='#E0E0E0'),
            gridcolor='rgba(128,128,128,0.2)',
            showline=True,
            linecolor='rgba(128,128,128,0.3)'
        ),
        yaxis=dict(
            title=dict(text='Retention Rate', font=dict(color='#E0E0E0')),
            tickfont=dict(color='#E0E0E0'),
            gridcolor='rgba(128,128,128,0.2)',
            showline=True,
            linecolor='rgba(128,128,128,0.3)',
            range=[0, 1.05]
        ),
        hovermode='x unified',
        template='plotly_dark',
        height=450,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(
            orientation="h",
            yanchor="top",
            y=0.98,
            xanchor="right",
            x=0.98,
            bgcolor='rgba(30,30,30,0.9)',
            bordercolor='rgba(128,128,128,0.3)',
            borderwidth=1,
            font=dict(color='#E0E0E0')
        ),
        margin=dict(l=0, r=0, t=50, b=0)
    )
    
    return fig


# Main App Logic
uploaded_file = st.file_uploader(
    "Upload subscription data CSV",
    type=['csv'],
    help="CSV file with Customer ID, Start Date, and optional End Date columns"
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        use_demo = False
    except Exception as e:
        st.error(f"Error reading file: {str(e)}")
        df = generate_dummy_data()
        use_demo = True
else:
    df = generate_dummy_data()
    use_demo = True

# Data preview (minimal)
if st.checkbox("Show data preview", value=False):
    st.dataframe(df.head(10), use_container_width=True)
    st.caption(f"Total rows: {len(df)}")

# Process data for survival analysis
try:
    data_mode, survival_data = prepare_survival_data(df)
    
    # Subtle mode indicator
    st.caption(f"Data format: {data_mode}")
    
    # Fit Kaplan-Meier model
    kmf = KaplanMeierFitter()
    kmf.fit(survival_data['T'], survival_data['E'], label='Customer Retention')
    
    # Detect churn cliff
    cliff_day, max_drop, pct_drop = detect_churn_cliff(kmf)
    
    # Key Metrics Row - Tight Layout
    col1, col2, col3, col4 = st.columns(4, gap="small")
    
    total_customers = len(survival_data)
    active_customers = (survival_data['E'] == 0).sum()
    churned_customers = (survival_data['E'] == 1).sum()
    median_retention = kmf.median_survival_time_
    
    with col1:
        st.metric(
            "Total Customers",
            f"{total_customers:,}"
        )
    
    with col2:
        active_pct = (active_customers/total_customers)*100
        st.metric(
            "Active Customers",
            f"{active_customers:,}",
            delta=f"{active_pct:.1f}%"
        )
    
    with col3:
        churned_pct = (churned_customers/total_customers)*100
        st.metric(
            "Churned Customers",
            f"{churned_customers:,}",
            delta=f"{churned_pct:.1f}%",
            delta_color="inverse"
        )
    
    with col4:
        if pd.notna(median_retention):
            st.metric(
                "Median Retention",
                f"{median_retention:.0f} days"
            )
        else:
            st.metric(
                "Median Retention",
                "N/A",
                ">50% active"
            )
    
    # Churn Cliff Alert - Tight Layout
    if cliff_day is not None:
        cliff_idx = np.argmin(np.abs(kmf.timeline - cliff_day))
        survival_at_cliff = kmf.survival_function_.iloc[cliff_idx, 0]
        
        st.markdown(f"""
        <div style='background-color: #e7f3ff; border-left: 4px solid #0066cc; padding: 0.75rem 1rem; border-radius: 6px; margin: 0.5rem 0;'>
            <strong style='color: #0066cc; font-size: 1rem;'>⚠️ Critical Insight: High Churn Risk detected at Day {int(cliff_day)}</strong>
            <p style='color: #004085; margin: 0.25rem 0 0 0; font-size: 0.85rem;'>Retention drops by {abs(pct_drop):.1f}% at this critical point.</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2, gap="small")
        with col1:
            st.metric(
                "Retention at Cliff",
                f"{survival_at_cliff*100:.1f}%"
            )
        with col2:
            st.metric(
                "Drop Magnitude",
                f"{abs(pct_drop):.1f}%",
                delta=f"-{abs(pct_drop):.1f}%",
                delta_color="inverse"
            )
    else:
        st.info("No clear churn cliff detected. Churn appears evenly distributed.")
    
    # Survival Curve
    fig = plot_survival_curve_plotly(kmf, cliff_day)
    st.plotly_chart(fig, use_container_width=True)
    
    # Additional Statistics & Export
    with st.expander("Detailed Statistics", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Retention Milestones**")
            milestones = [7, 30, 60, 90, 180, 365]
            milestone_data = []
            for milestone in milestones:
                if milestone <= kmf.timeline.max():
                    retention = kmf.predict(milestone)
                    milestone_data.append({"Day": milestone, "Retention Rate": f"{retention*100:.1f}%"})
                else:
                    milestone_data.append({"Day": milestone, "Retention Rate": "N/A"})
            st.dataframe(pd.DataFrame(milestone_data), use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown("**Duration Distribution**")
            summary_df = pd.DataFrame({
                'Statistic': ['Min', '25th Percentile', 'Median', '75th Percentile', 'Max'],
                'Days': [
                    int(survival_data['T'].min()),
                    int(survival_data['T'].quantile(0.25)),
                    int(survival_data['T'].median()),
                    int(survival_data['T'].quantile(0.75)),
                    int(survival_data['T'].max())
                ]
            })
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
        
        # Export in expander
        st.markdown("---")
        output = io.StringIO()
        survival_data.to_csv(output, index=False)
        st.download_button(
            label="Download Processed Data (CSV)",
            data=output.getvalue(),
            file_name="retention_analysis_data.csv",
            mime="text/csv",
            use_container_width=True
        )

except ValueError as e:
    st.error(f"Data Processing Error: {str(e)}")
    st.info("Please check your CSV format. Ensure required columns are present (see sidebar).")
    if use_demo:
        with st.expander("Demo Data Format Example"):
            st.dataframe(df.head(5))

except Exception as e:
    st.error(f"An unexpected error occurred: {str(e)}")
    with st.expander("Error Details"):
        st.exception(e)
