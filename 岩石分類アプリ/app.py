import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# --- 1. モデルとクラスリストの準備 ---
@st.cache_resource # モデルのロードは一度だけ行うようにキャッシュします
def load_trained_model():
    """学習済みモデルをロードする"""
    try:
        # ファイル名を .keras に変更
        model_path = 'rock_classification_model.keras' 
        model = load_model(model_path)
        return model
    except Exception as e:
        st.error(f"モデルのロードに失敗しました。ファイル名を確認してください: {e}")
        return None

def load_class_labels():
    """岩石のクラス名リストをファイルからロードする"""
    try:
        # クラス名リストのファイル名を指定
        with open('class_labels.txt', 'r', encoding='utf-8') as f:
            labels = [line.strip() for line in f]
        return labels
    except FileNotFoundError:
        st.error("class_labels.txt が見つかりません。")
        return None

# グローバル変数としてロード
MODEL = load_trained_model()
CLASS_LABELS = load_class_labels()
IMAGE_SIZE = (128, 128) # モデル学習時のサイズと合わせる

# --- 2. 予測関数の定義 ---
def predict_rock_type(img_path, model, class_labels):
    """画像ファイルを読み込み、モデルで予測を行う"""
    if model is None or class_labels is None:
        return "エラー", 0.0

    # 画像の読み込みと前処理（モデルが学習した形式に合わせる）
    img = image.load_img(img_path, target_size=IMAGE_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) # バッチ次元の追加
    img_array /= 255.0 # 正規化（学習時と同じ前処理）

    # 予測
    predictions = model.predict(img_array, verbose=0)[0]
    
    # 最も確率の高いクラスを取得
    predicted_index = np.argmax(predictions)
    predicted_class = class_labels[predicted_index]
    confidence = predictions[predicted_index] * 100

    return predicted_class, confidence

# --- 3. Streamlitアプリのレイアウト設定 ---
st.title("🪨 中学生向け 岩石画像分類アプリ")
st.subheader("撮影した岩石の写真をアップロードして、種類をAIに判定してもらおう！")

# ファイルアップロードウィジェット
uploaded_file = st.file_uploader("写真をアップロードしてください", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # アップロードされた画像を一時的に保存
    with open(os.path.join("temp_img", uploaded_file.name), "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    temp_filepath = os.path.join("temp_img", uploaded_file.name)
    
    # アップロードされた画像を表示
    # use_column_width を use_container_width に置き換えます
    st.image(uploaded_file, caption='アップロードされた写真', use_container_width=True)
    
    # 予測ボタン
    if st.button("AIに判定させる！"):
        with st.spinner('判定中... AIが岩石の特徴を分析しています...'):
            # 予測の実行
            predicted_type, conf = predict_rock_type(temp_filepath, MODEL, CLASS_LABELS)
        
        # 結果の表示
        st.success("✅ 判定完了！")
        st.markdown(f"**AIの予測結果:**")
        st.markdown(f"### この岩石は **{predicted_type}** です！")
        
        # 信頼度のゲージ表示
        # float() で明示的にPythonの標準float型に変換する
        st.progress(float(conf / 100)) 
        st.info(f"AIによる自信度: {conf:.2f}%")
        
        # 教育的なフィードバック (例: 閃緑岩の場合)
        if predicted_type == "閃緑岩":
            st.markdown(
                """
                > 💬 **先生からのコメント:**
                > 閃緑岩は、黒っぽい鉱物（黒雲母や角閃石）と白っぽい鉱物（斜長石）がほぼ同量含まれていて、全体的に**ゴマシオ**のような見た目になるのが特徴だよ。花崗岩と斑れい岩のちょうど中間にあたる岩石だね！
                """
            )
        # 他の岩石についても、同様に先生のコメントを追加できます。

# 一時フォルダの作成（初回実行時のみ）
if not os.path.exists("temp_img"):
    os.makedirs("temp_img")