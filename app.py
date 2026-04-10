import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from rfm_engine import clean_data, calculate_rfm, get_segments, get_sales_trends, get_top_products, get_elbow_data, assign_kmeans_clusters
import os
from sklearn.preprocessing import MinMaxScaler

# Language Dictionary
LANGUAGES = {
    "Tiếng Việt": {
        "title": "📊 Khai phá dữ liệu: Dữ liệu Bán lẻ",
        "subtitle": "Khai phá dữ liệu từ cơ bản (RFM) đến Nâng cao (K-Means Clustering).",
        "config": "Cấu hình", "upload": "Tải lên tệp CSV bán lẻ",
        "use_default": "Đang dùng dữ liệu mặc định: ", "use_input": "Đang dùng dữ liệu từ: ", "no_data": "Vui lòng tải lên CSV.",
        "tabs": ["Phân khúc (RFM)", "Khám phá (EDA)", "Học máy (K-Means 3D)", "Xu hướng Doanh thu", "Phân tích Sản phẩm"],
        "metrics": {"total_customers": "Tổng khách hàng", "total_revenue": "Tổng doanh thu", "avg_freq": "Tần suất TB", "top_segment": "Nhóm chủ đạo"},
        "dist_chart": "Quy mô số lượng từng Phân khúc", "treemap": "Sơ đồ mật độ phân khúc",
        "eda": {"hist": "Phân bố tự nhiên của Dữ liệu (Histograms)", "box": "Phát hiện Nhóm khách hàng Ngoại lai (Boxplots)", "r": "Recency (Ngày)", "f": "Frequency (Số đơn)", "m": "Monetary (Chi tiêu)"},
        "ml": {"elbow": "1. Chọn số cụm bằng Phương pháp Chiếc khuỷu tay", "select_k": "Chọn số lượng cụm (K):", "radar": "2. Phân tích Chân dung Cụm (Radar)", "scatter3d": "3. Phân tán 3D (Tối đa 5000 mẫu)", "heatmap": "4. Ma trận Nhiệt RFM (Doanh thu TB)", "cluster": "Cụm"},
        "trends": {"monthly": "Xu hướng doanh thu", "hourly": "Khung giờ vàng", "month": "Tháng", "revenue": "Doanh thu", "hour": "Giờ trong ngày"},
        "products": {"top_n": "Top 10 Sản phẩm", "name": "Tên sản phẩm", "revenue": "Doanh thu (£)"},
        "details": "Danh sách Khách hàng", "filter": "Lọc theo nhóm", "all": "Tất cả", "download": "📥 Tải danh sách", "strategy": "Gợi ý chiến lược", "select_segment": "Chọn một nhóm.",
        "strategies": {
            "Champions": "Thưởng cho họ. Giới thiệu sản phẩm mới.", "Loyal Customers": "Bán thêm sản phẩm giá trị cao.",
            "Big Spenders": "Cung cấp dịch vụ cao cấp.", "Almost Lost": "Email ưu đãi 'Chúng tôi nhớ bạn'.",
            "Lost Customers": "Chiến dịch kích hoạt lại.", "Lost Cheap Customers": "Tập trung vào nhóm tiềm năng hơn.", "Others": "Bản tin tiêu chuẩn."
        },
        "segment_names": {"Champions": "Khách hàng Vàng", "Loyal Customers": "KH Thân thiết", "Big Spenders": "Chi tiêu mạnh", "Almost Lost": "Sắp rời bỏ", "Lost Customers": "Đã rời bỏ", "Lost Cheap Customers": "KH rẻ đã mất", "Others": "Nhóm khác"},
        "overview": {"title": "ℹ️ Nguồn gốc & Khái quát Dữ liệu", "rows": "Dung lượng (Số dòng)", "market": "Thị trường chính", "period": "Thời gian phân tích", "source_lbl": "Nguồn cung cấp", "source_val": "Giao dịch Bán lẻ Trực tuyến (Kaggle/UCI)"},
        "insights": {
            "good": "🟢 **Tín hiệu Tốt:**", "bad": "🔴 **Cảnh báo (Xấu):**", "neutral": "💡 **Ý nghĩa & Hành động:**",
            "dist": "Khách hàng Vàng hoặc Thân thiết chiếm đa số. Doanh nghiệp đang có tệp khách trung thành mạnh mẽ.",
            "dist_bad": "Khách hàng Đã rời bỏ hoặc Sắp rời bỏ chiếm tỷ trọng quá lớn. Cần lập tức dừng việc 'đốt tiền' kéo khách mới, thay bằng chiến dịch CSKH và Retargeting để vá 'lỗ hổng'.",
            "eda_hist": "Dữ liệu thực tế thường bị lệch phải. Phần lớn dồn ở mức chi tiêu thấp, nhưng có một lượng nhỏ VIP chi tiêu rất lớn kéo dài đuôi đồ thị.",
            "eda_box": "Các chấm đen nằm ngoài hộp là các CÁ MẬP (Đại gia). Việc duy nhất cần làm là tách tệp này ra và cho Sales gọi điện trực tiếp 1-1, không dùng kịch bản tự động đại trà.",
            "ml_elbow": "Điểm gãy (Khuỷu tay) biểu thị số lượng cụm phân chia tối ưu nhất về mặt toán học. Sự giảm trơn tru có nghĩa dữ liệu khó phân hóa.",
            "ml_radar": "Các đỉnh chạm viền ngoài thể hiện sức mua mạnh hoặc tần suất cao. Cụm nào có đỉnh nhọn về cả R, F, M chính là Nhóm VIP.",
            "ml_heat": "Màu càng đậm thể hiện sự kết hợp giữa Điểm R và Điểm F mang lại giá trị Doanh thu cao nhất cho bạn. Hãy ưu tiên Marketing vào tệp này.",
            "trends": "Đồ thị tăng dần (Tốt). Nắm bắt xu hướng theo giờ để Launch (khởi động) quảng cáo 1-2 tiếng trước khung giờ cao điểm để hứng Max Traffic.",
            "trends_bad": "Dòng tiền không ổn định / sụt giảm. Kiểm tra ngay đứt gãy sự kiện Marketing hoặc lỗi dịch vụ trong các tháng này.",
            "products": "Quy tắc 80/20. Nếu 1-2 hàng hóa gánh toàn bộ doanh thu (Rủi ro cao), cần có chiến lược bán chéo (Cross-sell) để đẩy mạnh các sản phẩm hạng 3-4."
        }
    },
    "English": {
        "title": "📊 Retail Data Science Dashboard", "subtitle": "Discover insights from basic RFM to Advanced K-Means Clustering.",
        "config": "Configuration", "upload": "Upload CSV", "use_default": "Using default: ", "use_input": "Using input: ", "no_data": "Upload CSV to begin.",
        "tabs": ["Segments (RFM)", "Exploratory (EDA)", "Machine Learning (3D)", "Sales Trends", "Product Analytics"],
        "metrics": {"total_customers": "Total Customers", "total_revenue": "Total Revenue", "avg_freq": "Avg Frequency", "top_segment": "Top Segment"},
        "dist_chart": "Segment Size & Distribution", "treemap": "Segmentation Treemap",
        "eda": {"hist": "Natural Data Distribution (Histograms)", "box": "Outlier Detection (Boxplots)", "r": "Recency (Days)", "f": "Frequency (Count)", "m": "Monetary (Value)"},
        "ml": {"elbow": "1. Find Optimal Clusters (Elbow)", "select_k": "Select number of clusters (K):", "radar": "2. Cluster Profiling (Radar)", "scatter3d": "3. 3D Cluster Vis (5000 samples max)", "heatmap": "4. RFM Heatmap (Avg Revenue)", "cluster": "Cluster"},
        "trends": {"monthly": "Monthly Trends", "hourly": "Golden Hour", "month": "Month", "revenue": "Revenue", "hour": "Hour"},
        "products": {"top_n": "Top 10 Products", "name": "Product Name", "revenue": "Revenue (£)"},
        "details": "Customer Details", "filter": "Filter", "all": "All", "download": "📥 Download List", "strategy": "Strategy Tips", "select_segment": "Select a segment.",
        "strategies": {
            "Champions": "Reward them.", "Loyal Customers": "Upsell higher value products.", "Big Spenders": "Premium services.",
            "Almost Lost": "Reactivation email.", "Lost Customers": "Aggressive campaigns.", "Lost Cheap Customers": "Don't overspend.", "Others": "Standard newsletter."
        },
        "segment_names": {"Champions": "Champions", "Loyal Customers": "Loyal Customers", "Big Spenders": "Big Spenders", "Almost Lost": "Almost Lost", "Lost Customers": "Lost Customers", "Lost Cheap Customers": "Lost Cheap Customers", "Others": "Others"},
        "overview": {"title": "ℹ️ Data Source & Overview", "rows": "Data Volume (Rows)", "market": "Primary Market", "period": "Analysis Period", "source_lbl": "Data Origin", "source_val": "Online Retail Transactions (Kaggle/UCI)"},
        "insights": {
            "good": "🟢 **Good Signal:**", "bad": "🔴 **Warning (Bad):**", "neutral": "💡 **Insight & Action:**",
            "dist": "Champions or Loyal limit bounds are dominating. You have an extremely strong retention rate.",
            "dist_bad": "Almost Lost and Lost Customers are consuming the majority of your userbase! Stop pushing ads to new users and urgently build a Retention plan to patch the leaking bucket.",
            "eda_hist": "Real-world data is skewed to the right. Most customers spend little, but a long tail represents highly profitable VIPs.",
            "eda_box": "Dots beyond the box limits are Whales (Outliers). Immediately segment them out for 1-1 personalized phone/email care rather than automated campaigns.",
            "ml_elbow": "The 'elbow' break in the line points to mathematically optimal 'K' clusters.",
            "ml_radar": "Spikes hitting the outer rim show strongest traits. Clusters showing spikes in all RFM dimensions are your elite buyers.",
            "ml_heat": "Darker zones map the intersection of R and F scores driving max revenue. Double-down marketing on these particular grids.",
            "trends": "Steady upward trends. Match ad campaigns to peak hours by launching them 1-2 hours prior.",
            "trends_bad": "Sinking/Volatile trend observed. Investigate operational failures or marketing gaps during dips.",
            "products": "Pareto Rule 80/20. If 1 or 2 products carry all revenue (High Risk), initiate cross-selling bundles to clear mid-tier stock."
        }
    }
}

st.set_page_config(page_title="Retail Data Science", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    h1 { color: #1e3a8a; font-weight: 700; margin-bottom: 0px;}
    .stTabs [data-baseweb="tab-list"] { gap: 20px; }
    .stTabs [data-baseweb="tab"] { padding: 10px 20px; background-color: #f1f5f9; border-radius: 5px 5px 0 0; }
    .insight-card { padding: 15px; background-color: #e0f2fe; border-left: 5px solid #0284c7; border-radius: 5px; margin-bottom: 20px;}
    .warning-card { padding: 15px; background-color: #fce7f3; border-left: 5px solid #be185d; border-radius: 5px; margin-bottom: 20px;}
</style>
""", unsafe_allow_html=True)

st.sidebar.header("Language / Ngôn ngữ")
lang_choice = st.sidebar.selectbox("Choose Language:", list(LANGUAGES.keys()))
txt = LANGUAGES[lang_choice]

st.title(txt["title"])
st.markdown(txt["subtitle"])

st.sidebar.markdown("---")
st.sidebar.header(txt["config"])
uploaded_file = st.sidebar.file_uploader(txt["upload"], type=["csv"])

massive_data_path, default_data_path = "data_massive_2023_2026.csv", "data.csv"
data_source = None

if uploaded_file is not None: data_source = uploaded_file
elif os.path.exists(massive_data_path):
    data_source, msg = massive_data_path, f"{txt['use_default']} `{massive_data_path}`"
    st.sidebar.info(msg)
elif os.path.exists(default_data_path):
    data_source, msg = default_data_path, f"{txt['use_default']} `{default_data_path}`"
    st.sidebar.info(msg)
else:
    st.warning(txt["no_data"])
    st.stop()

@st.cache_data
def load_and_process(source):
    try:
        df = pd.read_csv(source, encoding="ISO-8859-1", dtype={'CustomerID': str})
        cleaned_df = clean_data(df)
        rfm_df = calculate_rfm(cleaned_df)
        segmented_df = get_segments(rfm_df)
        monthly_trends, hourly_trends = get_sales_trends(cleaned_df)
        top_products = get_top_products(cleaned_df)
        return cleaned_df, rfm_df, segmented_df, monthly_trends, hourly_trends, top_products
    except Exception as e:
        st.error(f"❌ Quá trình đọc dữ liệu thất bại: {str(e)}")
        st.info("💡 Hướng dẫn: Đảm bảo file cấu trúc bảng có các cột sau: InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country.")
        return None, None, None, None, None, None

cleaned_data, rfm_base, segmented_data, monthly_trends, hourly_trends, top_products = load_and_process(data_source)

if segmented_data is not None:
    # --- DATA OVERVIEW SECTION ---
    st.markdown(f"#### {txt['overview']['title']}")
    col_ov1, col_ov2, col_ov3, col_ov4 = st.columns(4)
    col_ov1.info(f"📄 **{txt['overview']['source_lbl']}:** {txt['overview']['source_val']}")
    col_ov2.info(f"📊 **{txt['overview']['rows']}:** {len(cleaned_data):,} dòng")
    
    market = cleaned_data['Country'].mode()[0] if 'Country' in cleaned_data.columns else 'Toàn cầu / Global'
    col_ov3.info(f"🌍 **{txt['overview']['market']}:** {market}")
    
    date_range = f"{cleaned_data['InvoiceDate'].min().strftime('%m/%Y')} - {cleaned_data['InvoiceDate'].max().strftime('%m/%Y')}"
    col_ov4.info(f"🕒 **{txt['overview']['period']}:** {date_range}")
    
    st.markdown("---")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(txt["tabs"])

    # --- TAB 1: CUSTOMER SEGMENTS ---
    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(txt["metrics"]["total_customers"], f"{len(segmented_data):,}")
        c2.metric(txt["metrics"]["total_revenue"], f"£{segmented_data['Monetary'].sum():,.0f}")
        c3.metric(txt["metrics"]["avg_freq"], f"{segmented_data['Frequency'].mean():.2f}")
        top_seg_internal = segmented_data['Segment'].value_counts().idxmax()
        c4.metric(txt["metrics"]["top_segment"], txt["segment_names"].get(top_seg_internal, top_seg_internal))

        st.markdown("---")
        col_left, col_right = st.columns(2)
        segmented_data['DisplayName'] = segmented_data['Segment'].map(txt["segment_names"])
        segment_counts = segmented_data['DisplayName'].value_counts().reset_index()
        segment_counts.columns = ['Segment', 'Count']

        with col_left:
            st.subheader(txt["dist_chart"])
            fig_bar = px.bar(segment_counts, x='Segment', y='Count', color='Segment', text_auto=True, color_discrete_sequence=px.colors.qualitative.Prism)
            fig_bar.update_layout(showlegend=False)
            st.plotly_chart(fig_bar, width="stretch")
            
        with col_right:
            st.subheader(txt["treemap"])
            fig_tree = px.treemap(segment_counts, path=['Segment'], values='Count', color='Segment', color_discrete_sequence=px.colors.qualitative.Prism)
            st.plotly_chart(fig_tree, width="stretch")
            
        # Insights for Tab 1
        top_2_segments = segment_counts.nlargest(2, 'Count')['Segment'].tolist()
        bad_segments = [txt["segment_names"]["Lost Customers"], txt["segment_names"]["Lost Cheap Customers"], txt["segment_names"]["Almost Lost"]]
        if any(seg in bad_segments for seg in top_2_segments):
            st.markdown(f'<div class="warning-card">{txt["insights"]["bad"]} {txt["insights"]["dist_bad"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="insight-card">{txt["insights"]["good"]} {txt["insights"]["dist"]}</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.subheader(txt["details"])
        selected_disp = st.selectbox(txt["filter"], [txt["all"]] + list(segmented_data['DisplayName'].unique()))
        
        display_df = segmented_data.copy()
        if selected_disp != txt["all"]: display_df = display_df[display_df['DisplayName'] == selected_disp]
        
        st.dataframe(display_df[['Recency', 'Frequency', 'Monetary', 'RFMScore', 'DisplayName']].rename(columns={'DisplayName': 'Segment'}).sort_values('Monetary', ascending=False), width='stretch')
        
        csv_df = display_df.reset_index()
        st.download_button(label=txt["download"], data=csv_df[['CustomerID', 'Recency', 'Frequency', 'Monetary', 'RFMScore', 'DisplayName']].to_csv(index=False).encode('utf-8'), file_name="danh_sach_rfm.csv", mime='text/csv')
        
        st.sidebar.markdown("---")
        st.sidebar.subheader(txt["strategy"])
        rev_mapping = {v: k for k, v in txt["segment_names"].items()}
        if rev_mapping.get(selected_disp) in txt["strategies"]:
            st.sidebar.info(f"**{selected_disp}:**\n{txt['strategies'][rev_mapping.get(selected_disp)]}")

    # --- TAB 2: EDA ---
    with tab2:
        st.subheader(txt["eda"]["hist"])
        c1, c2, c3 = st.columns(3)
        c1.plotly_chart(px.histogram(segmented_data, x="Recency", title=txt["eda"]["r"], color_discrete_sequence=['#3b82f6']), width="stretch")
        f_max = segmented_data['Frequency'].quantile(0.99)
        c2.plotly_chart(px.histogram(segmented_data[segmented_data['Frequency'] < f_max], x="Frequency", title=txt["eda"]["f"], color_discrete_sequence=['#10b981']), width="stretch")
        m_max = segmented_data['Monetary'].quantile(0.99)
        c3.plotly_chart(px.histogram(segmented_data[segmented_data['Monetary'] < m_max], x="Monetary", title=txt["eda"]["m"], color_discrete_sequence=['#8b5cf6']), width="stretch")
        st.markdown(f'<div class="insight-card">{txt["insights"]["neutral"]} {txt["insights"]["eda_hist"]}</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.subheader(txt["eda"]["box"])
        c4, c5, c6 = st.columns(3)
        c4.plotly_chart(px.box(segmented_data, y="Recency", title=txt["eda"]["r"], color_discrete_sequence=['#3b82f6']), width="stretch")
        c5.plotly_chart(px.box(segmented_data, y="Frequency", title=txt["eda"]["f"], color_discrete_sequence=['#10b981']), width="stretch")
        c6.plotly_chart(px.box(segmented_data, y="Monetary", title=txt["eda"]["m"], color_discrete_sequence=['#8b5cf6']), width="stretch")
        st.markdown(f'<div class="insight-card">{txt["insights"]["neutral"]} {txt["insights"]["eda_box"]}</div>', unsafe_allow_html=True)

    # --- TAB 3: MACHINE LEARNING (K-Means) ---
    with tab3:
        st.subheader(txt["ml"]["elbow"])
        with st.spinner("Đang tính toán thuật toán AI (K-Means)..."):
            elbow_df = get_elbow_data(segmented_data, max_k=8)
            fig_elbow = px.line(elbow_df, x="K", y="SSE", markers=True, template="plotly_white")
            fig_elbow.update_traces(marker=dict(size=10, color="red"), line=dict(color="#1e3a8a", width=3))
            st.plotly_chart(fig_elbow, width="stretch")
            st.markdown(f'<div class="insight-card">{txt["insights"]["neutral"]} {txt["insights"]["ml_elbow"]}</div>', unsafe_allow_html=True)

        max_possible_k = min(8, len(segmented_data))
        if max_possible_k < 2:
            st.error("⚠️ Dữ liệu phân tích quá ít (dưới 2 đối tượng KH) để AI K-Means thiết lập cụm K.")
            st.stop()
            
        default_k = min(4, max_possible_k)
        selected_k = st.slider(txt["ml"]["select_k"], min_value=2, max_value=max_possible_k, value=default_k)
        kmeans_df, sil_score = assign_kmeans_clusters(segmented_data, k=selected_k)
        
        st.success(f"🌟 **Điểm kiểm định mức độ tách rời cụm (Silhouette Score): {sil_score:.3f}** / 1.000")
        
        st.markdown("---")
        st.subheader("Trích xuất Cỗ máy Trí Tuệ Nhân Tạo (Deploy AI)")
        st.info("Hệ thống đã nén Mạng lưới K-Means vừa đào tạo lên 1 triệu KH của bạn thành tệp nhị phân (`.pkl`). Cấu trúc file này có thể được tải về và nhúng thẳng vào quá trình Thanh toán trên App của công ty để chạy đoán khách tự động (Real-time Prediction).")
        try:
            with open("models/kmeans_model.pkl", "rb") as f:
                st.download_button("🧠 Tải K-Means Model (.pkl)", data=f.read(), file_name="kmeans_model.pkl")
        except FileNotFoundError: pass

        st.markdown("---")
        r_col, l_col = st.columns([1, 1])
        with r_col:
            st.subheader(txt["ml"]["radar"])
            cluster_avg = kmeans_df.groupby("Cluster")[['Recency', 'Frequency', 'Monetary']].mean().reset_index()
            radar_scaled = MinMaxScaler().fit_transform(cluster_avg[['Recency', 'Frequency', 'Monetary']])
            fig_radar = go.Figure()
            for i in range(len(cluster_avg)):
                fig_radar.add_trace(go.Scatterpolar(r=radar_scaled[i], theta=['Recency', 'Frequency', 'Monetary'], fill='toself', name=str(cluster_avg["Cluster"][i])))
            fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), showlegend=True)
            st.plotly_chart(fig_radar, width="stretch")
            st.markdown(f'<div class="insight-card">{txt["insights"]["neutral"]} {txt["insights"]["ml_radar"]}</div>', unsafe_allow_html=True)
        
        with l_col:
            st.subheader(txt["ml"]["heatmap"])
            heatmap_data = segmented_data.groupby(['R_Quartile', 'F_Quartile'])['Monetary'].mean().unstack().fillna(0)
            fig_heat = px.imshow(heatmap_data, text_auto=".0f", color_continuous_scale="Blues", origin="lower", labels=dict(x="Frequency Score (F)", y="Recency Score (R)", color="Monetary"))
            st.plotly_chart(fig_heat, width="stretch")
            st.markdown(f'<div class="insight-card">{txt["insights"]["neutral"]} {txt["insights"]["ml_heat"]}</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.subheader(txt["ml"]["scatter3d"])
        sample_size = min(5000, len(kmeans_df))
        fig_3d = px.scatter_3d(kmeans_df.sample(sample_size, random_state=42), x='Recency', y='Frequency', z='Monetary', color=kmeans_df.sample(sample_size, random_state=42)['Cluster'].astype(str), opacity=0.8, color_discrete_sequence=px.colors.qualitative.Plotly)
        fig_3d.update_layout(margin=dict(l=0, r=0, b=0, t=0))
        st.plotly_chart(fig_3d, width="stretch")

    # --- TAB 4: SALES TRENDS ---
    with tab4:
        st.subheader(txt["trends"]["monthly"])
        fig_line = px.line(monthly_trends, x='MonthStr', y='Revenue', markers=True, labels={'MonthStr': txt['trends']['month'], 'Revenue': txt['trends']['revenue']})
        st.plotly_chart(fig_line, width="stretch")
        if (monthly_trends.iloc[-1]['Revenue'] < monthly_trends.iloc[-2]['Revenue']):
            st.markdown(f'<div class="warning-card">{txt["insights"]["bad"]} {txt["insights"]["trends_bad"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="insight-card">{txt["insights"]["good"]} {txt["insights"]["trends"]}</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.subheader(txt["trends"]["hourly"])
        fig_hour = px.bar(hourly_trends, x='Hour', y='Revenue', labels={'Hour': txt['trends']['hour'], 'Revenue': txt['trends']['revenue']}, color='Revenue', color_continuous_scale='Viridis')
        st.plotly_chart(fig_hour, width="stretch")
        st.markdown(f'<div class="insight-card">{txt["insights"]["neutral"]} Khung giờ đem lại doanh thu TỐT NHẤT theo lịch sử là lúc **{hourly_trends.loc[hourly_trends["Revenue"].idxmax()]["Hour"]} giờ**.</div>', unsafe_allow_html=True)

    # --- TAB 5: PRODUCT ANALYTICS ---
    with tab5:
        st.subheader(txt["products"]["top_n"])
        fig_prod = px.bar(top_products, y='Product', x='Revenue', orientation='h', labels={'Product': txt['products']['name'], 'Revenue': txt['products']['revenue']}, color='Revenue', color_continuous_scale='Agsunset')
        fig_prod.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_prod, width="stretch")
        st.markdown(f'<div class="insight-card">{txt["insights"]["neutral"]} {txt["insights"]["products"]}</div>', unsafe_allow_html=True)
