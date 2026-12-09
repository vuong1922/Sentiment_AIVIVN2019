import re
import unicodedata
import pandas as pd
from underthesea import word_tokenize

# 1. Từ điển chuẩn hóa teencode & viết tắt
TEENCODE_DICT = {
    "ko": "không", "k": "không", "kh": "không", "hok": "không", "hem": "không", "kg": "không",
    "dc": "được", "đc": "được", "dk": "được", "đk": "được",
    "sp": "sản phẩm", "spham": "sản phẩm",
    "sz": "size", "sd": "sử dụng", "sdung": "sử dụng",
    "tr": "triệu",
    "ok": "tốt", "oke": "tốt", "okie": "tốt", "okey": "tốt", "gud": "tốt", "good": "tốt",
    "tks": "cảm ơn", "thank": "cảm ơn", "thanks": "cảm ơn", "tk": "cảm ơn",
    "fb": "facebook", "aw": "apple watch", "bb": "blackberry",
    "mk": "mình", "mik": "mình", "mh": "mình",
    "bn": "bạn", "b": "bạn",
    "ntn": "như thế nào", "vs": "với", "v": "vậy", "z": "vậy",
    "cx": "cũng", "cg": "cũng",
    "đt": "điện thoại", "dt": "điện thoại",
    "mn": "mọi người", "nv": "nhân viên",
    "qc": "quảng cáo", "đg": "đóng gói",
    "bt": "bình thường", "bth": "bình thường", "bthg": "bình thường",
    "qá": "quá", "wa": "quá", "lun": "luôn", "r": "rồi", "rùi": "rồi",
    "j": "gì", "gj": "gì", "ns": "nói", "bik": "biết", "bit": "biết",
    "h": "giờ", "bh": "bây giờ", "nt": "nhắn tin", "ib": "nhắn tin",
    "ship": "giao hàng", "shiper": "người giao hàng", "shipper": "người giao hàng",
    "auth": "chính hãng", "aut": "chính hãng", "fake": "giả"
}

# 2. Bản đồ chuyển đổi Emoji / Emoticon sang sắc thái trước khi xóa dấu câu
EMOJI_MAP = {
    "😍": " rất_thích ", "❤️": " yêu_thích ", "❤": " yêu_thích ", "👍": " tốt ",
    "👌": " tốt ", "😊": " hài_lòng ", "😁": " hài_lòng ", "🥰": " rất_thích ",
    "⭐": " sao ", "🌟": " sao ",
    "😡": " tức_giận ", "🤬": " tức_giận ", "👎": " tệ ", "😭": " thất_vọng ",
    "😢": " buồn ", "😞": " thất_vọng ", "😒": " chán ", "🤮": " tệ ",
    ":))": " vui ", ":)": " vui ", "^^": " vui ",
    ":((": " buồn ", ":(": " buồn ", "-_-": " chán "
}

# Tập hợp các từ khóa cảm xúc sinh ra từ EMOJI_MAP để không bị bộ lọc từ rác xóa mất
EMOJI_WORDS = {w.strip() for w in EMOJI_MAP.values()}

# 3. Danh sách từ dừng (Stopwords) - Giữ lại các từ phủ định (không, chưa, chẳng, kém, tệ...)
STOPWORDS = {
    "thì", "là", "mà", "ở", "của", "và", "với", "cho", "từ", "tới", "đến",
    "những", "các", "cái", "chiếc", "bộ", "sự", "việc", "này", "kia", "đó", "ấy",
    "tôi", "mình", "bạn", "anh", "chị", "em", "nó", "họ", "người_ta",
    "đã", "đang", "sẽ", "vẫn", "cũng", "lại", "nữa", "thôi", "nhé", "nha", "ạ", "ơi"
}

# 4. Các từ tiếng Anh / thuật ngữ công nghệ & thương mại điện tử hợp lệ được giữ lại
VALID_TECH_WORDS = {
    "facebook", "apple", "watch", "blackberry", "size", "shop", "sale", "app",
    "lag", "pin", "wifi", "camera", "video", "game", "android", "iphone", "ipad",
    "tiki", "shopee", "lazada", "box", "full", "fullbox", "seal", "check", "test",
    "review", "order", "feedback", "voucher", "deal", "flash", "combo", "mini",
    "pro", "max", "plus", "lite", "air", "usb", "bluetooth", "led", "loa", "mic",
    "shock", "screen", "ram", "rom", "chip", "ios", "windows", "laptop", "pc"
}

# 5. Biểu thức chính quy kiểm tra cấu trúc âm tiết tiếng Việt chuẩn
VIETNAMESE_SYLLABLE_REGEX = re.compile(
    r"^(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdđghklmnpqrstvx])?"
    r"[aàáạảãâầấậẩẫăằắặẳẵeèéẹẻẽêềếệểễiìíịỉĩoòóọỏõôồốộổỗơờớợởỡuùúụủũưừứựửữyỳýỵỷỹ]{1,3}"
    r"(ch|ng|nh|[cmnpt])?$"
)

def is_valid_word(word):
    """Giữ lại từ tiếng Việt đúng cấu trúc âm tiết, từ công nghệ hoặc từ khóa cảm xúc hợp lệ"""
    if word in VALID_TECH_WORDS or word in EMOJI_WORDS or re.match(r"^[1-5]_sao$", word):
        return True
    if len(word) > 7:
        return False
    return bool(VIETNAMESE_SYLLABLE_REGEX.match(word))

def clean_text(text):
    if not isinstance(text, str):
        return ""
    
    # Bước 1: Chuẩn hóa Unicode NFC và đưa về chữ thường
    text = unicodedata.normalize("NFC", text).lower()
    
    # Bước 2: Xóa URL
    text = re.sub(r"http\S+|www\S+", " ", text)
    
    # Bước 3: Chuyển đổi Emoji & Emoticon thành từ khóa cảm xúc
    for emo, sentiment_word in EMOJI_MAP.items():
        if emo in text:
            text = text.replace(emo, sentiment_word)
            
    # Bước 4: Giữ lại thông tin đánh giá sao (vd: "1 sao", "5*") trước khi xóa số
    text = re.sub(r"\b([1-5])\s*(\*|sao)\b", r" \1_sao ", text)
    
    # Bước 5: Rút gọn ký tự kéo dài quá mức (vd: "đẹpppp" -> "đẹp", "tệeeee" -> "tệ")
    text = re.sub(r"([a-zàáạảãâầấậẩẫăằắặẳẵeèéẹẻẽêềếệểễiìíịỉĩoòóọỏõôồốộổỗơờớợởỡuùúụủũưừứựửữyỳýỵỷỹđ])\1+", r"\1", text)
    
    # Bước 6: Xóa ký tự đặc biệt, dấu câu và các số không mang ý nghĩa
    text = re.sub(r"[^\w\sàáạảãâầấậẩẫăằắặẳẵeèéẹẻẽêềếệểễiìíịỉĩoòóọỏõôồốộổỗơờớợởỡuùúụủũưừứựửữyỳýỵỷỹđ]", " ", text)
    text = re.sub(r"\b\d+\b", " ", text)
    
    # Bước 7: Chuẩn hóa teencode & Lọc bỏ từ rác sai cấu trúc tiếng Việt
    cleaned_words = []
    for w in text.split():
        if re.match(r"^[1-5]_sao$", w) or w in EMOJI_WORDS:
            cleaned_words.append(w)
            continue
            
        w = TEENCODE_DICT.get(w, w)
        for sub_w in w.split():
            if is_valid_word(sub_w):
                cleaned_words.append(sub_w)
                
    text = " ".join(cleaned_words)
    if not text.strip():
        return ""
    
    # Bước 8: Tách từ ghép tiếng Việt
    text = word_tokenize(text, format="text")
    
    # Bước 9: Loại bỏ từ dừng (Stopwords)
    final_tokens = [token for token in text.split() if token not in STOPWORDS]
    
    return " ".join(final_tokens).strip()

if __name__ == "__main__":
    df_train = pd.read_csv("train.csv")
    df_test = pd.read_csv("test.csv")

    df_train = df_train.dropna(subset=["comment", "label"]).copy()
    df_test["comment"] = df_test["comment"].fillna("")

    df_train["clean_comment"] = df_train["comment"].astype(str).apply(clean_text)
    df_test["clean_comment"] = df_test["comment"].astype(str).apply(clean_text)

    df_train = df_train[df_train["clean_comment"] != ""].reset_index(drop=True)
    df_test["clean_comment"] = df_test["clean_comment"].replace("", "empty_comment")

    df_train.to_csv("train_clean.csv", index=False, encoding="utf-8-sig")
    df_test.to_csv("test_clean.csv", index=False, encoding="utf-8-sig")
    print(f"Hoàn tất! Train: {len(df_train)} dòng | Test: {len(df_test)} dòng.")