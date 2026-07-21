import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import google.generativeai as genai

# ตั้งค่าหน้าจอสำหรับมือถือ
st.set_page_config(page_title="ห้องแล็บเคมี AI", page_icon="🧪", layout="centered")

# สร้างหน่วยความจำระบบ
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "graph_data" not in st.session_state:
    st.session_state.graph_data = {"equation": "", "r_squared": ""}

st.title("🧪 ห้องแล็บเคมี AI")

# ==========================================
# 📌 ส่วนที่ 1: แถบสารบัญกิจกรรมการทดลอง (Sidebar)
# ==========================================
st.sidebar.header("📋 สารบัญกิจกรรมการทดลอง")
lab_choice = st.sidebar.radio(
    "เลือกใบงานการทดลอง:",
    [
        "1. สารละลายและการดูดกลืนแสง",
        "2. อัตราการเกิดปฏิกิริยาเคมี",
        "3. การไทเทรตกรด-เบส"
    ]
)

# กำหนดรูปแบบข้อมูลตามแล็บที่เลือก
if lab_choice == "1. สารละลายและการดูดกลืนแสง":
    col_x, col_y = "ความเข้มข้น (mol/L)", "ค่าการดูดกลืนแสง (Abs)"
    init_x = [0.1, 0.2, 0.3, 0.4, 0.5]
    init_y = [0.0, 0.0, 0.0, 0.0, 0.0]
    lab_context = "เรื่องสารละลายและการดูดกลืนแสง (Beer-Lambert Law)"

elif lab_choice == "2. อัตราการเกิดปฏิกิริยาเคมี":
    col_x, col_y = "เวลา (วินาที)", "ปริมาณสารผลิตภัณฑ์"
    init_x = [10, 20, 30, 40, 50]
    init_y = [0.0, 0.0, 0.0, 0.0, 0.0]
    lab_context = "เรื่องอัตราการเกิดปฏิกิริยาเคมี และความสัมพันธ์กับเวลา"

else:
    col_x, col_y = "ปริมาตรสารละลายมาตรฐาน (mL)", "ค่า pH"
    init_x = [2, 4, 6, 8, 10]
    init_y = [7.0, 7.0, 7.0, 7.0, 7.0]
    lab_context = "เรื่องการไทเทรตกรด-เบส และการเปลี่ยนแปลงค่า pH"

st.sidebar.divider()
st.sidebar.info(f"📍 **กำลังทำแล็บ:**\n{lab_choice}")

# ==========================================
# 📌 ส่วนที่ 2: แบ่งแท็บการใช้งาน
# ==========================================
tab1, tab2 = st.tabs(["📊 1. ตารางบันทึกและกราฟ", "🤖 2. ผู้ช่วย AI วิเคราะห์"])

# --- แท็บที่ 1: ตารางและกราฟ ---
with tab1:
    st.subheader(f"📊 {lab_choice}")
    st.caption("กรอกข้อมูลจากการทดลองในตารางด้านล่างเพื่อประมวลผลกราฟ")
    
    # ตารางแบบไดนามิก ปรับชื่อคอลัมน์ตามแล็บที่เลือก
    df_init = pd.DataFrame({
        col_x: init_x,
        col_y: init_y
    })
    edited_df = st.data_editor(df_init, num_rows="dynamic", use_container_width=True)
    
    if st.button("📈 คำนวณและสร้างกราฟ", type="primary", use_container_width=True):
        x = edited_df.iloc[:, 0].values
        y = edited_df.iloc[:, 1].values
        
        if len(x) > 1 and not np.all(y == 0):
            m, c = np.polyfit(x, y, 1)
            y_pred = m * x + c
            
            correlation_matrix = np.corrcoef(x, y)
            r_squared = (correlation_matrix[0,1])**2
            
            st.session_state.graph_data["equation"] = f"y = {m:.4f}x + {c:.4f}"
            st.session_state.graph_data["r_squared"] = f"{r_squared:.4f}"
            
            st.success(f"สมการเส้นตรง: {st.session_state.graph_data['equation']} (R² = {st.session_state.graph_data['r_squared']})")
            
            fig, ax = plt.subplots()
            ax.scatter(x, y, color='blue', label='จุดข้อมูลทดลอง')
            ax.plot(x, y_pred, color='red', linestyle='--', label='เส้นแนวโน้ม')
            ax.set_xlabel(col_x)
            ax.set_ylabel(col_y)
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)
        else:
            st.warning("⚠️ กรุณากรอกข้อมูลในตารางให้เรียบร้อยก่อนสร้างกราฟครับ")

# --- แท็บที่ 2: AI แชต ---
with tab2:
    st.markdown("### 💬 พูดคุยและวิเคราะห์ผลกับครู AI")
    api_key = st.text_input("🔑 รหัส Gemini API Key", type="password")
    
    if api_key:
        genai.configure(api_key=api_key)
        # ใช้โมเดล gemini-2.5-flash สำหรับวิเคราะห์ข้อมูลเสถียรและรวดเร็ว
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        if st.session_state.graph_data["equation"]:
            st.success(f"💡 AI พร้อมช่วยวิเคราะห์ {lab_choice} (สมการ: {st.session_state.graph_data['equation']})")
        else:
            st.info("💡 สร้างกราฟในแท็บแรกก่อนสลับมาคุยกับ AI นะครับ")

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        
        if user_prompt := st.chat_input("พิมพ์คำถามถามครู AI ที่นี่..."):
            st.session_state.chat_history.append({"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)
                
            eq = st.session_state.graph_data["equation"]
            r2 = st.session_state.graph_data["r_squared"]
            
            # ส่งบริบทบทเรียน + ค่ากราฟ ให้ AI วิเคราะห์ได้อย่างตรงแล็บ
            system_prompt = f"คุณคือ AI ครูเคมี สอนบทเรียน {lab_context} ให้ใช้การสอนแบบสืบเสาะ (Inquiry) ห้ามบอกคำตอบตรงๆ ให้ตั้งคำถามกระตุ้นคิด ข้อมูลกราฟปัจจุบันของเด็กคือ สมการ {eq} และค่า R² = {r2} คำถามนักเรียน: {user_prompt}"
            
            with st.chat_message("assistant"):
                response = model.generate_content(system_prompt)
                st.markdown(response.text)
                st.session_state.chat_history.append({"role": "assistant", "content": response.text})
    else:
        st.warning("กรุณากรอกรหัส API Key เพื่อเปิดใช้งานระบบสนทนา")
