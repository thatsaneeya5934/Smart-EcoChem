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

st.title("🧪 ห้องแล็บเคมี AI: สารละลาย")

# แบ่งแท็บการใช้งาน
tab1, tab2 = st.tabs(["📊 1. สร้างกราฟมาตรฐาน", "🤖 2. ผู้ช่วย AI วิเคราะห์"])

# --- แท็บที่ 1: กรอกข้อมูลและสร้างกราฟ ---
with tab1:
    st.info("กรอกค่าความเข้มข้น (X) และค่าการดูดกลืนแสง (Y) ของสารละลาย")
    df_init = pd.DataFrame({
        "ความเข้มข้น (mol/L)": [0.1, 0.2, 0.3, 0.4, 0.5],
        "ค่าที่วัดได้ (Y)": [0.0, 0.0, 0.0, 0.0, 0.0]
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
            ax.scatter(x, y, color='blue', label='Data Points')
            ax.plot(x, y_pred, color='red', linestyle='--', label='Trendline')
            ax.set_xlabel("Concentration (X)")
            ax.set_ylabel("Absorbance (Y)")
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)
        else:
            st.warning("⚠️ กรุณากรอกข้อมูลในช่อง Y ให้ครบถ้วนก่อนครับ")

# --- แท็บที่ 2: หน้าต่างแชต AI ---
with tab2:
    st.markdown("### 💬 พูดคุยและวิเคราะห์ผลกับครู AI")
    api_key = st.text_input("🔑 รหัส Gemini API Key", type="password")
    
    if api_key:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-3.5-flash')
        
        if st.session_state.graph_data["equation"]:
            st.success(f"💡 AI เห็นข้อมูลกราฟแล้ว: {st.session_state.graph_data['equation']}")
        else:
            st.info("💡 กรุณาสร้างกราฟในแท็บแรกก่อนสลับมาคุยกับ AI นะครับ")

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        
        if user_prompt := st.chat_input("พิมพ์คำถามถามครู AI ที่นี่..."):
            st.session_state.chat_history.append({"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)
                
            eq = st.session_state.graph_data["equation"]
            r2 = st.session_state.graph_data["r_squared"]
            
            # ยุบคำสั่งสืบเสาะให้อยู่บรรทัดเดียว ป้องกันปัญหาระบบอ่านเว้นวรรคผิดพลาด
            system_prompt = f"คุณคือ AI ครูเคมี สอนเรื่องสารละลาย ม.4 ให้ใช้การสอนแบบสืบเสาะ (Inquiry) ห้ามบอกคำตอบตรงๆ ให้ใช้คำถามกระตุ้นคิด ข้อมูลกราฟปัจจุบันของเด็กคือ สมการ {eq} และค่า R² = {r2} คำถามของนักเรียนคือ: {user_prompt}"
            
            with st.chat_message("assistant"):
                response = model.generate_content(system_prompt)
                st.markdown(response.text)
                st.session_state.chat_history.append({"role": "assistant", "content": response.text})
    else:
        st.warning("กรุณากรอกรหัส API Key เพื่อเปิดใช้งานระบบสนทนา")
