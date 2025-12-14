# app.py
import streamlit as st
import torch
import random
import gc

from diffusers import StableDiffusionPipeline, UniPCMultistepScheduler

# =================================================
# Streamlit 基本設定
# =================================================
st.set_page_config(
    page_title="MajicMIX v6 Image Generator",
    layout="wide"
)

st.title("🎨 MajicMIX v6 互動圖像生成器")
st.markdown("Stable Diffusion（自動判斷 CUDA / MPS / CPU）")

# =================================================
# 裝置自動判斷
# =================================================
def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"

# =================================================
# 模型載入（只載入一次）
# =================================================
@st.cache_resource
def load_model():
    device = get_device()
    dtype = torch.float16 if device != "cpu" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        "digiplay/majicMIX_realistic_v6",
        torch_dtype=dtype,
        use_safetensors=True
    )

    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config
    )

    pipe = pipe.to(device)
    return pipe, device


with st.spinner("🔄 載入模型中（第一次會較久）..."):
    pipe, device = load_model()

st.success(f"✅ 模型載入完成｜使用裝置：{device.upper()}")

if device == "cpu":
    st.warning("⚠️ 目前為 CPU 模式，生成速度會非常慢（數分鐘/張）")
elif device == "mps":
    st.info("🍎 使用 Apple MPS，加速有限但可用")

# =================================================
# 預設 Prompt
# =================================================
default_enhance = (
    "masterpiece, ultra high quality, intricate skin details, cinematic lighting"
)

default_negative = (
    "bad anatomy, blurry, disfigured, poorly drawn hands, extra fingers, "
    "mutated hands, low quality, worst quality"
)

# =================================================
# Sidebar：使用者設定
# =================================================
with st.sidebar:
    st.header("⚙️ 生成設定")

    prompt = st.text_area(
        "Prompt",
        placeholder="請輸入你的提示詞 (prompt)",
        height=120
    )

    use_enhance = st.checkbox("加強 Prompt", value=True)
    enhance_text = st.text_area(
        "加強內容",
        value=default_enhance,
        height=80
    )

    use_negative = st.checkbox("使用 Negative Prompt", value=True)
    negative_text = st.text_area(
        "Negative Prompt",
        value=default_negative,
        height=100
    )

    use_custom_seed = st.checkbox("自訂 Random Seed", value=False)
    custom_seed = st.number_input(
        "指定 Seed",
        value=42,
        step=1
    )

    height = st.selectbox("高度 Height", [512, 768, 1024], index=0)
    width = st.selectbox("寬度 Width", [512, 768, 1024], index=0)

    steps = st.slider("生成步數 (Steps)", 10, 50, 20, step=5)
    num_images = st.slider("生成張數", 1, 4, 1)

    generate_btn = st.button("🚀 開始生成")

# =================================================
# 生成邏輯
# =================================================
def generate_images():
    if height % 8 != 0 or width % 8 != 0:
        st.error("高度和寬度必須是 8 的倍數")
        return None, None

    if use_custom_seed:
        base_seed = int(custom_seed)
    else:
        base_seed = random.randint(0, 2**32 - 1)

    seeds = [base_seed + i for i in range(num_images)]

    final_prompt = prompt
    if use_enhance and enhance_text.strip():
        final_prompt += ", " + enhance_text.strip()

    final_negative = negative_text if use_negative else None

    gc.collect()
    if device != "cpu":
        torch.cuda.empty_cache()

    images = []

    for seed in seeds:
        generator = torch.Generator(device).manual_seed(seed)

        with torch.no_grad():
            image = pipe(
                prompt=final_prompt,
                negative_prompt=final_negative,
                height=height,
                width=width,
                num_inference_steps=steps,
                guidance_scale=7.5,
                generator=generator
            ).images[0]

        images.append(image)

    return images, seeds

# =================================================
# 主畫面輸出
# =================================================
if generate_btn:
    if not prompt.strip():
        st.warning("⚠️ 請先輸入 Prompt")
    else:
        with st.spinner("🎨 圖像生成中，請稍候..."):
            images, seeds = generate_images()

        if images:
            st.subheader("🖼️ 生成結果")
            cols = st.columns(2)

            for i, img in enumerate(images):
                cols[i % 2].image(
                    img,
                    caption=f"Seed: {seeds[i]}",
                    use_container_width=True
                )

            st.info(f"使用的 Random Seeds：{seeds}")
