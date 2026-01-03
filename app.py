import streamlit as st
import pickle
import re
import string
from pythainlp import word_tokenize
from pythainlp.corpus import thai_stopwords

# --- 1. ฟังก์ชันทำความสะอาดและตัดคำ (ต้องเหมือนตอนเทรนเป๊ะๆ) ---

stop_words = set(thai_stopwords())
my_stop_words = {'ร้าน', 'บาท', 'ๆ', 'สำหรับ', 'เลี้ยว'}
stop_words.update(my_stop_words)

def clean_text(text):
    text = str(text)
    text = re.sub(r'\d+', '', text) # ลบตัวเลข
    text = text.translate(str.maketrans('', '', string.punctuation)) # ลบเครื่องหมายวรรคตอน
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    return text

def process_text(text):
    text_cleaned = clean_text(text)
    tokens = word_tokenize(text_cleaned, engine='newmm', keep_whitespace=False)
    # ลบ Stop words
    tokens = [word for word in tokens if word not in stop_words and len(word) > 1]
    return ' '.join(tokens) # คืนค่าเป็น String ที่คั่นด้วยวรรค (เพื่อให้เข้า TF-IDF ได้)

# --- 2. โหลดโมเดล (Load Model) ---
# ใช้ @st.cache_resource เพื่อให้โหลดแค่ครั้งเดียว ไม่ต้องโหลดใหม่ทุกครั้งที่กดปุ่ม
@st.cache_resource
def load_model():
    with open('sentiment_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    return model, tfidf

model, tfidf = load_model()

# --- 3. ส่วนหน้าตาเว็บไซต์ (User Interface) ---

st.title("🍜 Thai Food Review Sentiment Analyzer")
st.write("ระบบวิเคราะห์อารมณ์จากรีวิวร้านอาหาร (AI Project by Data Scientist)")

# กล่องกรอกข้อความ
user_text = st.text_area("พิมพ์รีวิวของคุณที่นี่:", height=150, placeholder="เช่น อาหารอร่อยมาก บริการดีสุดๆ...")

# ปุ่มกดทำนาย
if st.button("วิเคราะห์ผล"):
    if user_text:
        # 1. เตรียมข้อมูล
        processed_text = process_text(user_text)
        
        # 2. แปลงเป็นตัวเลข
        # vectorizer รับ input เป็น list หรือ iterable ดังนั้นต้องใส่ [] ครอบ string
        text_vec = tfidf.transform([processed_text]) 
        
        # 3. ทำนายผล
        prediction = model.predict(text_vec)[0]
        probability = model.predict_proba(text_vec)[0]
        confidence = probability[prediction] * 100
        
        # 4. แสดงผลลัพธ์
        st.markdown("---")
        if prediction == 1:
            st.success(f"### 😊 ผลลัพธ์: Positive (รู้สึกดี)")
            st.write(f"ความมั่นใจของ AI: **{confidence:.2f}%**")
        else:
            st.error(f"### 😡 ผลลัพธ์: Negative (รู้สึกแย่)")
            st.write(f"ความมั่นใจของ AI: **{confidence:.2f}%**")
            
    else:
        st.warning("กรุณาพิมพ์ข้อความก่อนกดปุ่มครับ")