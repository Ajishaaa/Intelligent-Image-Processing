
import streamlit as st
import pandas as pd
import numpy as np
import cv2
import time
import hashlib
import matplotlib.pyplot as plt

from pathlib import Path
from io import BytesIO
from PIL import Image

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

from skimage.feature import graycomatrix, graycoprops
from sklearn.decomposition import PCA


# ==========================================
# 1. PATHS AND CONFIGURATION
# ==========================================

BASE_PATH = Path(__file__).parent
OUTPUT_PATH = BASE_PATH / "outputs"
MODEL_PATH = BASE_PATH / "models" / "EDSR_x4.pb"

OUTPUT_PATH.mkdir(exist_ok=True)

st.set_page_config(
    page_title="Super Resolution Image Processing Studio",
    page_icon="🖼️",
    layout="wide"
)


# ==========================================
# 2. LAVENDER DASHBOARD THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg, #f5f0ff 0%, #e9ddff 50%, #f8f5ff 100%
    );
    color: #352653;
}

h1, h2, h3 {
    color: #6842a6 !important;
    font-weight: 750;
}

p, label, .stMarkdown {
    color: #493b63;
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg, #d9c7ff, #eee6ff
    );
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #49316f !important;
}

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #d6c3f5;
    padding: 18px;
    border-radius: 15px;
    box-shadow: 0 4px 12px rgba(104, 66, 166, 0.12);
}

.stButton > button {
    background: linear-gradient(
        90deg, #9370db, #7c4dba
    );
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 650;
}

.stButton > button:hover {
    background: #6842a6;
}

.stDownloadButton > button {
    background: #8064c8;
    color: white !important;
    border-radius: 10px;
    border: none;
}

hr {
    border-color: #d6c3f5;
}

[data-testid="stDataFrame"] {
    border: 1px solid #d6c3f5;
    border-radius: 10px;
}

[data-testid="stFileUploader"] {
    background: #ffffff !important;
    border: 1px solid #d6c3f5 !important;
    border-radius: 14px !important;
    padding: 12px !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: #ffffff !important;
    border: 2px dashed #a78bda !important;
    border-radius: 14px !important;
}

[data-testid="stFileUploaderDropzone"] * {
    color: #49316f !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #9370db !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
}

[data-testid="stFileUploaderDropzone"] button * {
    color: white !important;
}

[data-baseweb="select"] > div {
    background-color: white;
    border-color: #d6c3f5;
    border-radius: 9px;
}

[data-baseweb="input"] {
    background: white;
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def show_image(filename, caption=None):

    file_path = OUTPUT_PATH / filename

    if file_path.exists():

        st.image(
            str(file_path),
            caption=caption or filename,
            use_container_width=True
        )

        return True

    return False


def show_csv(filename, title=None):

    file_path = OUTPUT_PATH / filename

    if file_path.exists():

        st.subheader(title or filename)

        data = pd.read_csv(file_path)

        st.dataframe(
            data,
            use_container_width=True
        )

        return data

    st.info(f"{filename} is not available yet.")

    return None


def run_edsr(low_resolution):

    if not hasattr(cv2, "dnn_superres"):

        raise RuntimeError(
            "OpenCV super-resolution module is unavailable. "
            "Install opencv-contrib-python."
        )

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"EDSR model not found: {MODEL_PATH}"
        )

    model = cv2.dnn_superres.DnnSuperResImpl_create()

    model.readModel(str(MODEL_PATH))
    model.setModel("edsr", 4)

    low_bgr = cv2.cvtColor(
        low_resolution,
        cv2.COLOR_RGB2BGR
    )

    result = model.upsample(low_bgr)

    return cv2.cvtColor(
        result,
        cv2.COLOR_BGR2RGB
    )


def calculate_metrics(original, output):

    if output.shape[:2] != original.shape[:2]:

        output = cv2.resize(
            output,
            (original.shape[1], original.shape[0]),
            interpolation=cv2.INTER_CUBIC
        )

    psnr = peak_signal_noise_ratio(
        original,
        output,
        data_range=255
    )

    ssim = structural_similarity(
        original,
        output,
        channel_axis=2,
        data_range=255
    )

    mse = np.mean(
        (
            original.astype(np.float32) -
            output.astype(np.float32)
        ) ** 2
    )

    return psnr, ssim, mse


# ==========================================
# 4. AUTOMATIC IMAGE PROCESSING FUNCTION
# ==========================================

def process_image(uploaded_rgb):

    original = uploaded_rgb.copy()

    height, width = original.shape[:2]

    if width < 8 or height < 8:

        raise ValueError(
            "Please upload an image with width and height "
            "of at least 8 pixels."
        )

    # --------------------------------------
    # A. IMAGE PREPROCESSING
    # --------------------------------------

    gray = cv2.cvtColor(
        original,
        cv2.COLOR_RGB2GRAY
    )

    resized = cv2.resize(
        original,
        (512, 512),
        interpolation=cv2.INTER_AREA
    )

    # --------------------------------------
    # B. FREQUENCY DOMAIN ANALYSIS
    # --------------------------------------

    gray_small = cv2.resize(
        gray,
        (512, 512)
    )

    # Fourier Transform
    fft = np.fft.fft2(gray_small)

    fft_shift = np.fft.fftshift(fft)

    # Fourier magnitude spectrum
    magnitude = 20 * np.log(
        np.abs(fft_shift) + 1
    )

    # Normalize Fourier spectrum for display
    fourier_display = cv2.normalize(
        magnitude,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    rows, cols = gray_small.shape

    center_row = rows // 2
    center_col = cols // 2

    y, x = np.ogrid[:rows, :cols]

    distance = np.sqrt(
        (x - center_col) ** 2 +
        (y - center_row) ** 2
    )

    # Low-frequency mask
    low_mask = (distance <= 30).astype(np.float32)

    # High-frequency mask
    high_mask = (distance > 30).astype(np.float32)

    # Low-frequency components
    low_fft = fft_shift * low_mask

    low_result = np.fft.ifft2(
        np.fft.ifftshift(low_fft)
    )

    low_frequency = np.abs(low_result)

    low_frequency = np.clip(
        low_frequency,
        0,
        255
    ).astype(np.uint8)

    # High-frequency components
    high_fft = fft_shift * high_mask

    high_result = np.fft.ifft2(
        np.fft.ifftshift(high_fft)
    )

    high_frequency = np.abs(high_result)

    # Normalize high-frequency image
    high_frequency = cv2.normalize(
        high_frequency,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    # --------------------------------------
    # C. SHAPE FEATURE EXTRACTION
    # --------------------------------------

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    _, threshold = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        threshold,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    shape_data = []

    for contour in contours:

        area = cv2.contourArea(contour)

        perimeter = cv2.arcLength(
            contour,
            True
        )

        if area > 0:

            shape_data.append({
                "Area": area,
                "Perimeter": perimeter,
                "Circularity": (
                    4 * np.pi * area /
                    (perimeter ** 2 + 1e-8)
                )
            })

    shape_df = pd.DataFrame(
        shape_data,
        columns=[
            "Area",
            "Perimeter",
            "Circularity"
        ]
    )

    # --------------------------------------
    # D. TEXTURE FEATURE EXTRACTION
    # --------------------------------------

    texture_gray = cv2.resize(
        gray,
        (256, 256)
    )

    quantized = (
        texture_gray // 32
    ).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=[1],
        angles=[0],
        levels=8,
        symmetric=True,
        normed=True
    )

    texture_df = pd.DataFrame([{

        "Contrast": graycoprops(
            glcm, "contrast"
        )[0, 0],

        "Dissimilarity": graycoprops(
            glcm, "dissimilarity"
        )[0, 0],

        "Homogeneity": graycoprops(
            glcm, "homogeneity"
        )[0, 0],

        "Energy": graycoprops(
            glcm, "energy"
        )[0, 0],

        "Correlation": graycoprops(
            glcm, "correlation"
        )[0, 0]

    }])

    # --------------------------------------
    # E. COLOUR FEATURE EXTRACTION
    # --------------------------------------

    colour_data = {}

    for i, channel in enumerate(
        ["Red", "Green", "Blue"]
    ):

        colour_data[f"{channel}_Mean"] = np.mean(
            original[:, :, i]
        )

        colour_data[f"{channel}_Std"] = np.std(
            original[:, :, i]
        )

    colour_df = pd.DataFrame([
        colour_data
    ])

    # --------------------------------------
    # F. PCA ANALYSIS
    # --------------------------------------

    pixels = original.reshape(-1, 3)

    sample_indices = np.linspace(
        0,
        len(pixels) - 1,
        min(5000, len(pixels)),
        dtype=int
    )

    sampled_pixels = pixels[
        sample_indices
    ].astype(np.float32)

    pca = PCA(n_components=2)

    pca.fit(sampled_pixels)

    pca_variance = pca.explained_variance_ratio_

    # --------------------------------------
    # G. SUPER RESOLUTION
    # --------------------------------------

    low_resolution = cv2.resize(
        original,
        (width // 4, height // 4),
        interpolation=cv2.INTER_AREA
    )

    bicubic = cv2.resize(
        low_resolution,
        (width, height),
        interpolation=cv2.INTER_CUBIC
    )

    lanczos = cv2.resize(
        low_resolution,
        (width, height),
        interpolation=cv2.INTER_LANCZOS4
    )

    edsr = None

    try:

        edsr = run_edsr(low_resolution)

        if edsr.shape[:2] != original.shape[:2]:

            edsr = cv2.resize(
                edsr,
                (width, height),
                interpolation=cv2.INTER_CUBIC
            )

    except Exception as error:

        st.warning(
            f"EDSR could not run: {error}. "
            "Bicubic and Lanczos are still available."
        )

    # --------------------------------------
    # H. QUALITY METRICS
    # --------------------------------------

    metric_rows = []

    methods = [
        ("Bicubic", bicubic),
        ("Lanczos", lanczos)
    ]

    if edsr is not None:

        methods.append(
            ("EDSR", edsr)
        )

    for name, output in methods:

        psnr, ssim, mse = calculate_metrics(
            original,
            output
        )

        metric_rows.append({

            "Method": name,
            "PSNR": psnr,
            "SSIM": ssim,
            "MSE": mse

        })

    metrics_df = pd.DataFrame(
        metric_rows
    )

    # --------------------------------------
    # I. RETURN ALL RESULTS
    # --------------------------------------

    return {

        "original": original,
        "gray": gray,

        "fourier": fourier_display,
        "low_frequency": low_frequency,
        "high_frequency": high_frequency,

        "shape_df": shape_df,
        "texture_df": texture_df,
        "colour_df": colour_df,

        "pca_variance": pca_variance,

        "low_resolution": low_resolution,
        "bicubic": bicubic,
        "lanczos": lanczos,
        "edsr": edsr,

        "metrics_df": metrics_df

    }


# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🖼️ Navigation")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Go to",
    [
        "Project Overview",
        "Image Upload",
        "Image Preprocessing",
        "Super Resolution",
        "Quality Evaluation",
        "Dataset Analysis",
        "Intelligent Analytics",
        "Download Results"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Super Resolution Image Processing Studio"
)

st.sidebar.caption(
    "MSc Data Science Mini Project"
)

st.sidebar.markdown("### 📌 Project Details")

st.sidebar.write("**Project:** Super Resolution")
st.sidebar.write("**Dataset:** DIV2K")
st.sidebar.write("**Methods:** Bicubic, Lanczos, EDSR")
st.sidebar.write("**Scale Factor:** 4×")

st.sidebar.markdown("---")

st.sidebar.success("System Ready")


# ==========================================
# 6. MAIN DASHBOARD HEADER
# ==========================================

st.title(
    "🖼️ Super Resolution Image Processing Studio"
)

st.markdown("""
### AI-Based Intelligent Image Processing and Analysis System

This project performs image preprocessing, frequency analysis,
segmentation, feature extraction, PCA and super-resolution
comparison.
""")

st.divider()


# ==========================================
# 7. IMAGE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload an image for processing",
    type=["jpg", "jpeg", "png"],
    key="main_image_upload"
)

image = None

if uploaded_file is not None:

    try:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

    except Exception as error:

        st.error(
            f"Unable to open image: {error}"
        )


# ==========================================
# 8. AUTOMATIC IMAGE PROCESSING
# ==========================================

uploaded_rgb = None

if image is not None:

    uploaded_rgb = np.array(image)

    image_key = hashlib.md5(
        uploaded_file.getvalue()
    ).hexdigest()

    if st.session_state.get(
        "processed_image_key"
    ) != image_key:

        keys_to_clear = [

            "image_results",
            "uploaded_metrics",
            "quality_original",
            "quality_bicubic",
            "quality_lanczos",
            "quality_edsr",
            "sr_result",
            "sr_low",
            "sr_method",
            "sr_time"

        ]

        for key in keys_to_clear:

            st.session_state.pop(
                key,
                None
            )

        with st.spinner(
            "Processing your uploaded image. Please wait..."
        ):

            try:

                results = process_image(
                    uploaded_rgb
                )

                st.session_state["image_results"] = results

                st.session_state["processed_image_key"] = image_key

                st.session_state["processed_image_name"] = uploaded_file.name

                st.success(
                    "Image processing completed successfully!"
                )

            except Exception as error:

                st.session_state.pop(
                    "image_results",
                    None
                )

                st.session_state.pop(
                    "processed_image_key",
                    None
                )

                st.error(
                    f"Image processing failed: {error}"
                )

    else:

        st.success(
            f"Currently analysing: {uploaded_file.name}"
        )

else:

    keys_to_clear = [

        "image_results",
        "processed_image_key",
        "processed_image_name",
        "uploaded_metrics",
        "quality_original",
        "quality_bicubic",
        "quality_lanczos",
        "quality_edsr",
        "sr_result",
        "sr_low",
        "sr_method",
        "sr_time"

    ]

    for key in keys_to_clear:

        st.session_state.pop(
            key,
            None
        )


# ==========================================
# 9. PROJECT OVERVIEW
# ==========================================

if page == "Project Overview":

    st.header("📊 Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Images", "800")
    col2.metric("Validation Images", "100")
    col3.metric("Total Images", "900")

    st.success(
        "DIV2K dataset analysis completed."
    )

    st.subheader("Project Workflow")

    workflow = [

        "1. Image Acquisition",
        "2. Preprocessing and Enhancement",
        "3. Frequency Domain Analysis",
        "4. Segmentation and Edge Detection",
        "5. Feature Extraction",
        "6. PCA and Classification",
        "7. Super Resolution",
        "8. Quality Evaluation and Dashboard"

    ]

    for step in workflow:

        st.write("✓", step)


# ==========================================
# 10. IMAGE UPLOAD PAGE
# ==========================================

elif page == "Image Upload":

    st.header("📤 Image Acquisition")

    if image is not None:

        st.image(
            image,
            caption="Uploaded Original Image",
            use_container_width=True
        )

        width, height = image.size

        col1, col2, col3 = st.columns(3)

        col1.metric("Width", f"{width} pixels")
        col2.metric("Height", f"{height} pixels")
        col3.metric("Channels", "3 (RGB)")

        st.success(
            "Image uploaded and validated successfully!"
        )

    else:

        st.info(
            "Upload an image using the uploader above."
        )


# ==========================================
# 11. IMAGE PREPROCESSING
# ==========================================

elif page == "Image Preprocessing":

    st.header("🛠️ Image Preprocessing")

    if image is not None:

        original = np.array(image)

        image_bgr = cv2.cvtColor(
            original,
            cv2.COLOR_RGB2BGR
        )

        gray = cv2.cvtColor(
            image_bgr,
            cv2.COLOR_BGR2GRAY
        )

        resized = cv2.resize(
            image_bgr,
            (512, 512)
        )

        resized_rgb = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2RGB
        )

        hsv = cv2.cvtColor(
            image_bgr,
            cv2.COLOR_BGR2HSV
        )

        smoothed = cv2.GaussianBlur(
            image_bgr,
            (5, 5),
            0
        )

        sharpen_kernel = np.array([

            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]

        ])

        sharpened = cv2.filter2D(
            image_bgr,
            -1,
            sharpen_kernel
        )

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        enhanced_gray = clahe.apply(
            gray
        )

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Grayscale Image")

            st.image(
                gray,
                use_container_width=True
            )

            st.subheader("HSV Image")

            st.image(
                cv2.cvtColor(
                    hsv,
                    cv2.COLOR_HSV2RGB
                ),
                use_container_width=True
            )

            st.subheader("Smoothed Image")

            st.image(
                cv2.cvtColor(
                    smoothed,
                    cv2.COLOR_BGR2RGB
                ),
                use_container_width=True
            )

        with col2:

            st.subheader("Resized Image")

            st.image(
                resized_rgb,
                use_container_width=True
            )

            st.subheader("Sharpened Image")

            st.image(
                cv2.cvtColor(
                    sharpened,
                    cv2.COLOR_BGR2RGB
                ),
                use_container_width=True
            )

            st.subheader("Contrast Enhanced Image")

            st.image(
                enhanced_gray,
                use_container_width=True
            )

        st.subheader("RGB Colour Histogram")

        fig, ax = plt.subplots()

        for i, channel in enumerate(
            ["Red", "Green", "Blue"]
        ):

            ax.hist(
                original[:, :, i].ravel(),
                bins=256,
                alpha=0.4,
                label=channel
            )

        ax.set_title("RGB Histogram")
        ax.set_xlabel("Pixel Intensity")
        ax.set_ylabel("Frequency")
        ax.legend()

        st.pyplot(fig)

        plt.close(fig)

        st.success(
            "Image preprocessing completed!"
        )

    else:

        st.info(
            "Upload an image to view preprocessing results."
        )


# ==========================================
# 12. SUPER RESOLUTION
# ==========================================

elif page == "Super Resolution":

    st.header("🚀 Super Resolution")

    if image is not None:

        method = st.selectbox(
            "Select Super Resolution Method",
            ["Bicubic", "Lanczos", "EDSR"]
        )

        if st.button("Run Super Resolution"):

            original = np.array(image)

            height, width = original.shape[:2]

            if width < 8 or height < 8:

                st.error(
                    "Please upload a larger image."
                )

            else:

                low_resolution = cv2.resize(
                    original,
                    (width // 4, height // 4),
                    interpolation=cv2.INTER_AREA
                )

                try:

                    with st.spinner(
                        "Processing image..."
                    ):

                        start = time.time()

                        if method == "Bicubic":

                            result = cv2.resize(
                                low_resolution,
                                (width, height),
                                interpolation=cv2.INTER_CUBIC
                            )

                        elif method == "Lanczos":

                            result = cv2.resize(
                                low_resolution,
                                (width, height),
                                interpolation=cv2.INTER_LANCZOS4
                            )

                        else:

                            result = run_edsr(
                                low_resolution
                            )

                            if result.shape[:2] != (height, width):

                                result = cv2.resize(
                                    result,
                                    (width, height),
                                    interpolation=cv2.INTER_CUBIC
                                )

                        processing_time = time.time() - start

                    st.session_state["sr_result"] = result
                    st.session_state["sr_low"] = low_resolution
                    st.session_state["sr_method"] = method
                    st.session_state["sr_time"] = processing_time

                except Exception as error:

                    st.error(
                        f"Super resolution failed: {error}"
                    )

        if "sr_result" in st.session_state:

            st.subheader(
                f"{st.session_state['sr_method']} Result"
            )

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    st.session_state["sr_low"],
                    caption="Low Resolution Image",
                    use_container_width=True
                )

            with col2:

                st.image(
                    st.session_state["sr_result"],
                    caption="Super Resolution Image",
                    use_container_width=True
                )

            st.metric(
                "Processing Time",
                f"{st.session_state['sr_time']:.2f} seconds"
            )

            output_buffer = BytesIO()

            Image.fromarray(
                st.session_state["sr_result"]
            ).save(
                output_buffer,
                format="PNG"
            )

            st.download_button(
                "Download Super Resolution Image",
                data=output_buffer.getvalue(),
                file_name="super_resolution_result.png",
                mime="image/png"
            )

    else:

        st.info(
            "Upload an image to perform super resolution."
        )


# ==========================================
# 13. QUALITY EVALUATION
# ==========================================

elif page == "Quality Evaluation":

    st.header("📈 Image Quality Evaluation")

    if image is not None:

        st.image(
            image,
            caption="Uploaded Original Image",
            use_container_width=True
        )

        if st.button("Calculate Quality Metrics"):

            original = np.array(image)

            height, width = original.shape[:2]

            if width < 8 or height < 8:

                st.error(
                    "Please upload a larger image."
                )

            else:

                low_resolution = cv2.resize(
                    original,
                    (width // 4, height // 4),
                    interpolation=cv2.INTER_AREA
                )

                results = []

                try:

                    with st.spinner(
                        "Calculating image quality metrics..."
                    ):

                        # Bicubic
                        start = time.time()

                        bicubic = cv2.resize(
                            low_resolution,
                            (width, height),
                            interpolation=cv2.INTER_CUBIC
                        )

                        bicubic_time = time.time() - start

                        # Lanczos
                        start = time.time()

                        lanczos = cv2.resize(
                            low_resolution,
                            (width, height),
                            interpolation=cv2.INTER_LANCZOS4
                        )

                        lanczos_time = time.time() - start

                        methods = [

                            ("Bicubic", bicubic, bicubic_time),
                            ("Lanczos", lanczos, lanczos_time)

                        ]

                        # EDSR
                        try:

                            start = time.time()

                            edsr = run_edsr(
                                low_resolution
                            )

                            if edsr.shape[:2] != (height, width):

                                edsr = cv2.resize(
                                    edsr,
                                    (width, height),
                                    interpolation=cv2.INTER_CUBIC
                                )

                            edsr_time = time.time() - start

                            methods.append(
                                ("EDSR", edsr, edsr_time)
                            )

                        except Exception as edsr_error:

                            edsr = None

                            st.warning(
                                f"EDSR unavailable: {edsr_error}"
                            )

                    for name, output, processing_time in methods:

                        psnr, ssim, mse = calculate_metrics(
                            original,
                            output
                        )

                        results.append({

                            "Method": name,
                            "PSNR": round(psnr, 4),
                            "SSIM": round(ssim, 4),
                            "MSE": round(mse, 4),
                            "Time (seconds)": round(
                                processing_time, 4
                            )

                        })

                    st.session_state["uploaded_metrics"] = pd.DataFrame(
                        results
                    )

                    st.session_state["quality_original"] = original
                    st.session_state["quality_bicubic"] = bicubic
                    st.session_state["quality_lanczos"] = lanczos
                    st.session_state["quality_edsr"] = edsr

                except Exception as error:

                    st.error(
                        f"Quality evaluation failed: {error}"
                    )

        if "uploaded_metrics" in st.session_state:

            metrics_df = st.session_state["uploaded_metrics"]

            st.divider()

            st.subheader("Super Resolution Results")

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    st.session_state["quality_original"],
                    caption="Original Image",
                    use_container_width=True
                )

                st.image(
                    st.session_state["quality_bicubic"],
                    caption="Bicubic Result",
                    use_container_width=True
                )

            with col2:

                st.image(
                    st.session_state["quality_lanczos"],
                    caption="Lanczos Result",
                    use_container_width=True
                )

                if st.session_state["quality_edsr"] is not None:

                    st.image(
                        st.session_state["quality_edsr"],
                        caption="EDSR Result",
                        use_container_width=True
                    )

            st.divider()

            st.subheader("Quality Metrics Comparison")

            st.dataframe(
                metrics_df,
                use_container_width=True
            )

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("PSNR Comparison")

                st.bar_chart(
                    metrics_df.set_index("Method")["PSNR"]
                )

                st.subheader("SSIM Comparison")

                st.bar_chart(
                    metrics_df.set_index("Method")["SSIM"]
                )

            with col2:

                st.subheader("MSE Comparison")

                st.bar_chart(
                    metrics_df.set_index("Method")["MSE"]
                )

                st.subheader("Processing Time")

                st.bar_chart(
                    metrics_df.set_index("Method")[
                        "Time (seconds)"
                    ]
                )

            st.download_button(
                "⬇️ Download Quality Metrics",
                metrics_df.to_csv(index=False),
                file_name="uploaded_image_metrics.csv",
                mime="text/csv"
            )

    else:

        st.info(
            "Upload an image to calculate quality metrics."
        )


# ==========================================
# 14. DATASET ANALYSIS
# ==========================================

elif page == "Dataset Analysis":

    st.header("📁 DIV2K Dataset Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Images", "800")
    col2.metric("Validation Images", "100")
    col3.metric("Total Images", "900")

    st.subheader("Image Quality Report")

    show_csv(
        "image_quality_report.csv"
    )

    st.subheader("Dataset Visualizations")

    charts = [

        ("resolution_distribution.png", "Resolution Distribution"),
        ("brightness_distribution.png", "Brightness Distribution"),
        ("contrast_distribution.png", "Contrast Distribution"),
        ("rgb_analysis.png", "RGB Channel Analysis"),
        ("file_size_distribution.png", "File Size Distribution")

    ]

    for filename, caption in charts:

        show_image(
            filename,
            caption
        )


# ==========================================
# 15. INTELLIGENT ANALYTICS
# ==========================================

elif page == "Intelligent Analytics":

    st.header("🧠 Intelligent Analytics")

    results = st.session_state.get(
        "image_results"
    )

    if results is not None:

        st.success(
            f"Analysing current uploaded image: "
            f"{st.session_state.get('processed_image_name', '')}"
        )

        # ----------------------------------
        # 1. UPLOADED IMAGE
        # ----------------------------------

        st.subheader("Uploaded Image")

        st.image(
            results["original"],
            caption="Current Uploaded Image",
            use_container_width=True
        )

        # ----------------------------------
        # 2. FREQUENCY DOMAIN ANALYSIS
        # ----------------------------------

        st.divider()

        st.subheader("Frequency Domain Analysis")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.write("**Fourier Transform**")

            st.image(
                results["fourier"],
                caption="Fourier Magnitude Spectrum",
                use_container_width=True
            )

        with col2:

            st.write("**Low Frequency**")

            st.image(
                results["low_frequency"],
                caption="Low-Frequency Components",
                use_container_width=True
            )

        with col3:

            st.write("**High Frequency**")

            st.image(
                results["high_frequency"],
                caption="High-Frequency Components",
                use_container_width=True
            )

        st.info(
            "Low frequencies represent gradual image variations "
            "and broad structures. High frequencies represent "
            "fine details, edges and rapid intensity changes."
        )

        # ----------------------------------
        # 3. SHAPE FEATURES
        # ----------------------------------

        st.divider()

        st.subheader("🔷 Shape Feature Analysis")

        st.dataframe(
            results["shape_df"],
            use_container_width=True
        )

        st.metric(
            "Shape Regions Detected",
            len(results["shape_df"])
        )

        # ----------------------------------
        # 4. TEXTURE FEATURES
        # ----------------------------------

        st.divider()

        st.subheader("🧩 Texture Feature Analysis")

        st.dataframe(
            results["texture_df"],
            use_container_width=True
        )

        # ----------------------------------
        # 5. COLOUR FEATURES
        # ----------------------------------

        st.divider()

        st.subheader("🎨 Colour Feature Analysis")

        st.dataframe(
            results["colour_df"],
            use_container_width=True
        )

        # ----------------------------------
        # 6. PCA
        # ----------------------------------

        st.divider()

        st.subheader("📊 PCA Analysis")

        variance = results["pca_variance"]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "PC1 Variance",
            f"{variance[0] * 100:.2f}%"
        )

        col2.metric(
            "PC2 Variance",
            f"{variance[1] * 100:.2f}%"
        )

        col3.metric(
            "Total Variance",
            f"{sum(variance) * 100:.2f}%"
        )

        st.info(
            "PCA is performed on sampled RGB pixels "
            "from the currently uploaded image."
        )

        # ----------------------------------
        # 7. SUPER RESOLUTION COMPARISON
        # ----------------------------------

        st.divider()

        st.subheader("🚀 Super Resolution Analysis")

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                results["original"],
                caption="Original Image",
                use_container_width=True
            )

            st.image(
                results["bicubic"],
                caption="Bicubic",
                use_container_width=True
            )

        with col2:

            st.image(
                results["low_resolution"],
                caption="Low Resolution",
                use_container_width=True
            )

            st.image(
                results["lanczos"],
                caption="Lanczos",
                use_container_width=True
            )

        if results["edsr"] is not None:

            st.image(
                results["edsr"],
                caption="EDSR",
                use_container_width=True
            )

        else:

            st.warning(
                "EDSR result is unavailable. "
                "Bicubic and Lanczos results are displayed."
            )

        # ----------------------------------
        # 8. QUALITY METRICS
        # ----------------------------------

        st.divider()

        st.subheader("📈 Quality Metrics")

        st.dataframe(
            results["metrics_df"].round(4),
            use_container_width=True
        )

        st.info(
            "These metrics compare the upscaled image with "
            "the uploaded image used as the reference."
        )

    else:

        st.warning(
            "Please upload an image using the uploader above."
        )


# ==========================================
# 16. DOWNLOAD PROJECT RESULTS
# ==========================================

elif page == "Download Results":

    st.header("📥 Download Project Results")

    st.write(
        "Download CSV reports and images generated "
        "by the project modules."
    )

    # CSV DOWNLOADS

    st.subheader("CSV Reports")

    csv_files = sorted(
        OUTPUT_PATH.glob("*.csv")
    )

    if csv_files:

        for file in csv_files:

            with open(file, "rb") as f:

                file_data = f.read()

            st.download_button(
                label=f"⬇️ Download {file.name}",
                data=file_data,
                file_name=file.name,
                mime="text/csv",
                key=f"download_{file.name}"
            )

    else:

        st.info(
            "No CSV reports found in the outputs folder."
        )

    # IMAGE DOWNLOADS

    st.divider()

    st.subheader("Generated Image Results")

    image_files = sorted(

        list(OUTPUT_PATH.glob("*.png")) +
        list(OUTPUT_PATH.glob("*.jpg")) +
        list(OUTPUT_PATH.glob("*.jpeg"))

    )

    if image_files:

        for file in image_files:

            with open(file, "rb") as f:

                image_data = f.read()

            mime_type = (
                "image/png"
                if file.suffix.lower() == ".png"
                else "image/jpeg"
            )

            st.download_button(
                label=f"⬇️ Download {file.name}",
                data=image_data,
                file_name=file.name,
                mime=mime_type,
                key=f"image_download_{file.name}"
            )

    else:

        st.info(
            "No generated images found."
        )

    st.success(
        "Project results section is ready!"
    )


# ==========================================
# 17. FOOTER
# ==========================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "Intelligent Image Processing"
)

st.sidebar.caption(
    "DIV2K Dataset | 4× Super Resolution"
)
