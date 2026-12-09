import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_VERBOSE"] = "0"

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Đọc dữ liệu đã làm sạch
df_train = pd.read_csv("train_clean.csv").dropna(subset=["clean_comment", "label"])
df_test = pd.read_csv("test_clean.csv").dropna(subset=["clean_comment", "label"])

X_train = df_train["clean_comment"].astype(str)
y_train = df_train["label"].astype(int)

X_test = df_test["clean_comment"].astype(str)
y_test = df_test["label"].astype(int)

# 2. Vector hóa văn bản bằng TF-IDF tối ưu cho tiếng Việt đã tách từ (word_tokenize)
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),          # Bắt cả từ đơn (tệ) và cụm 2 từ (không_tốt, rất_thích)
    max_features=20000,          # Tăng vốn từ vựng lên 20.000 từ/cụm từ phổ biến nhất
    min_df=2,                    # Loại bỏ từ nhiễu chỉ xuất hiện đúng 1 lần trong toàn bộ tập train
    sublinear_tf=True,           # Dùng thang log cho tần suất từ (1 + log(tf)), giúp giảm nhiễu câu dài
    token_pattern=r"(?u)\b\w+\b" # Giữ nguyên các token nối bằng dấu gạch dưới (_) như sản_phẩm, 1_sao
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 3. Huấn luyện mô hình Logistic Regression
model = LogisticRegression(
    C=2.0,                       # Giảm nhẹ regularization để mô hình học kỹ các từ khóa cảm xúc
    class_weight="balanced",     # Cân bằng trọng số giữa lớp Tiêu cực (0) và Tích cực (1)
    max_iter=1000,
    random_state=42
)
model.fit(X_train_vec, y_train)

# 4. Đánh giá chi tiết trên tập test_clean.csv
y_pred = model.predict(X_test_vec)
print(f"Độ chính xác tổng thể (Accuracy): {accuracy_score(y_test, y_pred):.2%}\n")
print("Báo cáo phân loại chi tiết:")
print(classification_report(y_test, y_pred, target_names=["Tiêu cực (0)", "Tích cực (1)"]))

# 5. Lưu đè vectorizer và mô hình mới
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
joblib.dump(model, "sentiment_model.pkl")
print("Đã cập nhật xong 'tfidf_vectorizer.pkl' và 'sentiment_model.pkl'!")