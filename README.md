# 💬 Phân Loại Cảm Xúc Bình Luận Tiếng Việt (Sentiment Analysis - AIVIVN 2019)

Hệ thống Xử lý Ngôn ngữ Tự nhiên (NLP) tự động phân loại sắc thái bình luận của khách hàng trên sàn thương mại điện tử thành hai nhóm: **Tích cực (1)** và **Tiêu cực (0)**, tích hợp giao diện web tương tác trực quan bằng **Streamlit**.

---

## 📌 1. Tổng quan & Tính năng chính

* **Tiền xử lý tiếng Việt chuyên sâu (`preprocess.py`):**
  * Chuẩn hóa bảng mã Unicode NFC và đưa văn bản về chữ thường.
  * Ánh xạ các biểu tượng cảm xúc (Emoji & Emoticon như `😍`, `😡`, `👎`, `:))`, `:(`) và đánh giá sao (`1*`, `5 sao`) thành từ khóa mang ngữ nghĩa cảm xúc.
  * Rút gọn ký tự kéo dài quá mức (ví dụ: `đẹpppp` -> `đẹp`, `tệeeee` -> `tệ`).
  * Chuẩn hóa từ viết tắt, teencode phổ biến trên sàn thương mại điện tử (`sp`, `đc`, `ko`, `đg`, `auth`, `fake`, `okie`...).
  * Lọc từ rác sai cấu trúc âm tiết tiếng Việt bằng Biểu thức chính quy (Regex) kết hợp danh sách thuật ngữ công nghệ/thương mại điện tử hợp lệ.
  * Tách từ ghép tiếng Việt bằng thư viện `underthesea` và loại bỏ từ dừng (Stopwords) nhưng **giữ lại các từ phủ định** (*không, chưa, chẳng, kém, tệ...*).
* **Trích xuất đặc trưng & Huấn luyện mô hình (`train_model.py`):**
  * Sử dụng **TF-IDF Vectorizer** kết hợp N-gram `(1, 2)` và `sublinear_tf=True` để nắm bắt cả từ đơn lẫn cụm từ ghép tiếng Việt.
  * Huấn luyện thuật toán **Logistic Regression** với `class_weight="balanced"` giúp xử lý cân bằng giữa hai lớp cảm xúc.
  * Tích hợp sẵn cấu hình `OPENBLAS_NUM_THREADS=1` chống tràn bộ nhớ trên Windows.
* **Ứng dụng Web Demo (`app.py`):**
  * Giao diện thân thiện trên nền tảng **Streamlit**, có sẵn nút chọn mẫu thử nhanh, hiển thị trực tiếp văn bản sau tiền xử lý, nhãn dự đoán và thanh phân bố xác suất tin cậy của hai lớp.

---

## 📂 2. Cấu trúc thư mục dự án

```text
Sentiment_AIVIVN2019/
├── train.csv                 # Dữ liệu huấn luyện gốc
├── test.csv                  # Dữ liệu kiểm thử gốc
├── train_clean.csv           # Dữ liệu huấn luyện đã qua tiền xử lý (tự động sinh)
├── test_clean.csv            # Dữ liệu kiểm thử đã qua tiền xử lý (tự động sinh)
├── preprocess.py             # Module làm sạch, chuẩn hóa teencode và tách từ tiếng Việt
├── train_model.py            # Script vector hóa TF-IDF, huấn luyện và đánh giá mô hình
├── tfidf_vectorizer.pkl      # Bộ từ điển & trọng số TF-IDF đã lưu
├── sentiment_model.pkl       # Mô hình Logistic Regression đã huấn luyện
├── app.py                    # Giao diện ứng dụng Web Streamlit
├── requirements.txt          # Danh sách thư viện Python cần thiết
└── README.md                 # Tài liệu hướng dẫn dự án
```

---

## ⚙️ 3. Cài đặt môi trường

Yêu cầu cài đặt **Python 3.10+** trên hệ thống. Mở terminal (Git Bash / PowerShell) tại thư mục dự án và chạy lệnh:

```bash
pip install -r requirements.txt
```

---

## 🚀 4. Hướng dẫn chạy dự án

Đặt 2 file dữ liệu gốc `train.csv` và `test.csv` vào cùng thư mục dự án, sau đó thực hiện tuần tự **3 bước** sau từ terminal:

### Bước 1: Tiền xử lý dữ liệu
Làm sạch dữ liệu thô từ `train.csv` và `test.csv`, tạo ra hai file `train_clean.csv` và `test_clean.csv`:
```bash
python preprocess.py
```

### Bước 2: Huấn luyện và đánh giá mô hình
Vector hóa văn bản, huấn luyện mô hình Logistic Regression, in báo cáo độ chính xác (`Accuracy`, `Precision`, `Recall`, `F1-score`) và xuất ra 2 file `tfidf_vectorizer.pkl` cùng `sentiment_model.pkl`:
```bash
python train_model.py
```

### Bước 3: Khởi chạy giao diện Web Streamlit
Mở ứng dụng phân tích cảm xúc trên trình duyệt tại địa chỉ `http://localhost:8501`:
```bash
python -m streamlit run app.py
```