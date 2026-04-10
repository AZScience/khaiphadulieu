import pandas as pd
import numpy as np
import datetime as dt

def clean_data(df):
    """
    Cleans the retail dataset by removing cancellations and dropping NAs.
    (Global market enabled)
    """
    # 1. Validate Columns Guardrail
    required_cols = ['InvoiceNo', 'StockCode', 'Description', 'Quantity', 'InvoiceDate', 'UnitPrice', 'CustomerID', 'Country']
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Thiếu các cột dữ liệu bắt buộc: {', '.join(missing_cols)}")
    
    # Remove canceled orders (Quantity <= 0) and make a copy to avoid SettingWithCopyWarning
    df_clean = df[df['Quantity'] > 0].copy()
    
    # Remove rows where CustomerID is NA
    df_clean.dropna(subset=['CustomerID'], how='all', inplace=True)
    
    # Ensure InvoiceDate is datetime. 'coerce' safely maps junk formats to NaT instead of crashing.
    df_clean['InvoiceDate'] = pd.to_datetime(df_clean['InvoiceDate'], errors='coerce')
    df_clean.dropna(subset=['InvoiceDate'], inplace=True)
    
    return df_clean

def calculate_rfm(df):
    """
    Calculates Recency, Frequency, and Monetary metrics for each customer.
    """
    # Reference date for Recency (usually the day after the last transaction)
    max_date = df['InvoiceDate'].max()
    now = max_date + dt.timedelta(days=1)
    
    # Create total cost column
    df['TotalCost'] = df['Quantity'] * df['UnitPrice']
    
    # Group by CustomerID
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (now - x.max()).days,
        'InvoiceNo': 'count',
        'TotalCost': 'sum'
    })
    
    rfm.rename(columns={
        'InvoiceDate': 'Recency',
        'InvoiceNo': 'Frequency',
        'TotalCost': 'Monetary'
    }, inplace=True)
    
    return rfm

def get_segments(rfm_df):
    """
    Scores customers using quartiles and assigns segments.
    """
    # Calculate quantiles
    quantiles = rfm_df.quantile(q=[0.25, 0.5, 0.75]).to_dict()
    
    def r_score(x, p, d):
        if x <= d[p][0.25]: return 4
        elif x <= d[p][0.50]: return 3
        elif x <= d[p][0.75]: return 2
        else: return 1
        
    def fm_score(x, p, d):
        if x <= d[p][0.25]: return 1
        elif x <= d[p][0.50]: return 2
        elif x <= d[p][0.75]: return 3
        else: return 4

    rfm_df['R_Quartile'] = rfm_df['Recency'].apply(r_score, args=('Recency', quantiles,))
    rfm_df['F_Quartile'] = rfm_df['Frequency'].apply(fm_score, args=('Frequency', quantiles,))
    rfm_df['M_Quartile'] = rfm_df['Monetary'].apply(fm_score, args=('Monetary', quantiles,))
    
    rfm_df['RFMScore'] = rfm_df.R_Quartile.map(str) + rfm_df.F_Quartile.map(str) + rfm_df.M_Quartile.map(str)
    
    # Mapping to human-readable segments
    def segment_name(score):
        if score == '444': return 'Champions'
        elif score[1] == '4': return 'Loyal Customers'
        elif score[2] == '4': return 'Big Spenders'
        elif score == '244': return 'Almost Lost'
        elif score == '144': return 'Lost Customers'
        elif score == '111': return 'Lost Cheap Customers'
        else: return 'Others'
        
    rfm_df['Segment'] = rfm_df['RFMScore'].apply(segment_name)
    
    return rfm_df

def get_sales_trends(df):
    """
    Groups data by month and hour for trend analysis.
    """
    # Ensure InvoiceDate is datetime robustly
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')
    df = df.dropna(subset=['InvoiceDate']).copy()
    df['TotalCost'] = df['Quantity'] * df['UnitPrice']
    
    # Monthly Trends (Use 'ME' instead of 'M' to fix Pandas deprecation warning)
    monthly_sales = df.resample('ME', on='InvoiceDate')['TotalCost'].sum().reset_index()
    monthly_sales.columns = ['Month', 'Revenue']
    monthly_sales['MonthStr'] = monthly_sales['Month'].dt.strftime('%b %Y')
    
    # Hourly Trends
    df['Hour'] = df['InvoiceDate'].dt.hour
    hourly_sales = df.groupby('Hour')['TotalCost'].sum().reset_index()
    hourly_sales.columns = ['Hour', 'Revenue']
    
    return monthly_sales, hourly_sales

def get_top_products(df, top_n=10):
    """
    Returns the top N products by revenue.
    """
    df_copy = df.copy()
    df_copy['TotalCost'] = df_copy['Quantity'] * df_copy['UnitPrice']
    product_sales = df_copy.groupby(['Description'])['TotalCost'].sum().sort_values(ascending=False).reset_index()
    product_sales.columns = ['Product', 'Revenue']
    return product_sales.head(top_n)

# --- Machine Learning (K-Means) ---
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib
import numpy as np
import os

def prepare_rfm_for_kmeans(rfm_df):
    """
    Log transforms and scales the RFM data for ML.
    """
    rfm_log = rfm_df[['Recency', 'Frequency', 'Monetary']].copy()
    
    # Handle zeros or negative values before log (clip to 0 -> log1p handles 0 gracefully)
    rfm_log['Recency'] = np.log1p(rfm_log['Recency'].clip(lower=0))
    rfm_log['Frequency'] = np.log1p(rfm_log['Frequency'].clip(lower=0))
    rfm_log['Monetary'] = np.log1p(rfm_log['Monetary'].clip(lower=0))
    
    scaler = StandardScaler()
    rfm_normalized = scaler.fit_transform(rfm_log)
    return rfm_normalized, scaler

def get_elbow_data(rfm_df, max_k=10):
    rfm_normalized, _ = prepare_rfm_for_kmeans(rfm_df)
    sse = {}
    for k in range(1, max_k+1):
        # n_init is set explicitly to avoid sklearn warnings
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(rfm_normalized)
        sse[k] = kmeans.inertia_
    return pd.DataFrame(list(sse.items()), columns=['K', 'SSE'])

def assign_kmeans_clusters(rfm_df, k=4):
    rfm_normalized, scaler = prepare_rfm_for_kmeans(rfm_df)
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(rfm_normalized)
    
    # Save the brains
    os.makedirs('models', exist_ok=True)
    joblib.dump(kmeans, 'models/kmeans_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    
    rfm_result = rfm_df.copy()
    rfm_result['ClusterNum'] = kmeans.labels_ + 1
    
    # Calculate Silhouette
    sample_size = min(5000, len(rfm_normalized))
    if len(rfm_normalized) > sample_size:
        idx = np.random.choice(len(rfm_normalized), sample_size, replace=False)
        sil_score = silhouette_score(rfm_normalized[idx], kmeans.labels_[idx])
    else:
        sil_score = silhouette_score(rfm_normalized, kmeans.labels_)
        
    # Auto-labelling Logic
    cluster_avg = rfm_result.groupby('ClusterNum')[['Recency', 'Frequency', 'Monetary']].mean()
    labels = {}
    r_mean = rfm_result['Recency'].mean()
    m_mean = rfm_result['Monetary'].mean()
    
    for c in cluster_avg.index:
        r = cluster_avg.loc[c, 'Recency']
        m = cluster_avg.loc[c, 'Monetary']
        
        # High Monentary = Good, Low Recency = Good
        if m > m_mean and r <= r_mean: name = f"💎 Điểm Sáng / VIP (Cụm {c})"
        elif m <= m_mean and r <= r_mean: name = f"🟢 Khách Hàng Phổ Thông (Cụm {c})"
        elif m > m_mean and r > r_mean: name = f"⚠️ Đại Gia Ngủ Đông (Cụm {c})"
        else: name = f"🔴 Báo động Rời Bỏ (Cụm {c})"
        
        labels[c] = name
        
    rfm_result['Cluster'] = rfm_result['ClusterNum'].map(labels)
    
    return rfm_result, sil_score

