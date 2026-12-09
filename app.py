import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_VERBOSE"] = "0"

import joblib
import streamlit as st
from preprocess import clean_text

st.set_page_config(page_title="Phân loại cảm xúc bình luận", page_icon="💬")

@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    model = joblib.load("sentiment_model.pkl")
    return vectorizer, model

vectorizer, model = load_artifacts()

st.title("💬 Phân loại cảm xúc bình luận tiếng Việt")
st.write("Hệ thống tự động chuẩn hóa teencode, xử lý emoji, tách từ tiếng Việt và dự đoán sắc thái bình luận.")

# Khởi tạo session_state để hỗ trợ các nút chọn mẫu nhanh
if "sample_input" not in st.session_state:
    st.session_state.sample_input = ""

st.caption("Chọn nhanh ví dụ mẫu để kiểm thử:")
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("👍 Mẫu Tích cực"):
        st.session_state.sample_input = "Shop ship nhanhhh, check fullbox okie lắm nha 😍"
with col2:
    if st.button("👎 Mẫu Tiêu cực"):
        st.session_state.sample_input = "Hàng fakeee 100%, đg quá tệeee, cho 1* thôi 😡"
with col3:
    if st.button("🧹 Mẫu lẫn từ rác"):
        st.session_state.sample_input = "asdask aohs sp nhìn đc, ko có gì để chê"

comment = st.text_area(
    "Nhập nội dung bình luận:",
    value=st.session_state.sample_input,
    placeholder="Ví dụ: sp dùng rất ok, đg cẩn thận, ko có gì để chê...",
    height=120,
)

if st.button("Phân tích cảm xúc", type="primary", use_container_width=True):
    if not comment.strip():
        st.warning("Vui lòng nhập nội dung bình luận trước khi phân tích.")
    else:
        # 1. Làm sạch bình luận đầu vào giống hệt lúc train
        cleaned = clean_text(comment)
        
        if not cleaned:
            st.warning("⚠️ Không tìm thấy từ khóa tiếng Việt hợp lệ sau khi lọc rác/ký tự đặc biệt. Vui lòng nhập bình luận rõ nghĩa hơn.")
        else:
            st.info(f"**Văn bản sau tiền xử lý:** `{cleaned}`")

            # 2. Vector hóa và dự đoán xác suất
            vec = vectorizer.transform([cleaned])
            prediction = model.predict(vec)[0]
            probabilities = model.predict_proba(vec)[0]

            neg_prob = float(probabilities[0])
            pos_prob = float(probabilities[1])

            # 3. Hiển thị kết quả trực quan
            if prediction == 1:
                st.success(f"**Kết quả: TÍCH CỰC** (Độ tin cậy: {pos_prob * 100:.1f}%)")
            else:
                st.error(f"**Kết quả: TIÊU CỰC** (Độ tin cậy: {neg_prob * 100:.1f}%)")

            # Thanh phân bố xác suất 2 lớp
            st.write("**Phân bố xác suất dự đoán:**")
            c1, c2 = st.columns(2)
            c1.metric("Tiêu cực (0)", f"{neg_prob * 100:.1f}%")
            c2.metric("Tích cực (1)", f"{pos_prob * 100:.1f}%")
            st.progress(pos_prob)