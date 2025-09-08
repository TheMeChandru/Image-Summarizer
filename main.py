import streamlit as st
from pathlib import Path
import google.generativeai as genai

# ===============================
# Configuration
# ===============================
genai.configure(api_key="AIzaSyA3iMdkHMEjGq420mbMZD-zXzj_lZfWp18")

# Prompts
system_prompt = """
1. General Synthetic Data Generation with GANs

“Generate realistic synthetic images of handwritten text using GANs to augment low-resource OCR datasets.”

“Design a GAN framework for generating synthetic datasets in domains where real data is scarce, such as medical imaging, to improve training efficiency of AI models.”

“Develop GAN-based synthetic data augmentation strategies to handle class imbalance in machine learning datasets.”

2. Healthcare / Medical Imaging

“Use GANs to generate synthetic medical images (X-rays, MRI, CT scans) to expand datasets while maintaining patient privacy.”

“Develop a GAN model for diabetic retinopathy image generation to enable cross-population validation between Indian and Western datasets.”

“Leverage GANs for synthetic histopathology image generation to support rare disease classification.”

3. Ancient Scripts / Low-Resource OCR

“Apply GANs to generate synthetic palm leaf manuscript images to support OCR in low-resource ancient scripts.”

“Design a GAN-based synthetic dataset generator for degraded or fungus-attacked manuscript images to train restoration and OCR models.”

“Develop a conditional GAN that produces synthetic handwritten characters of underrepresented scripts for low-resource OCR tasks.”

4. Autonomous Driving & Smart Cities

“Use GANs to generate synthetic traffic images to train computer vision systems for traffic light optimization.”

“Develop GANs for augmenting rare-event data (accidents, unusual weather) in autonomous driving datasets.”

“Create synthetic aerial images of urban areas using GANs to enhance urbanization planning and satellite image segmentation.”

5. Industrial / Security Applications

“Apply GANs for synthetic logo generation to build robust fake logo detection systems.”

“Generate synthetic CCTV footage using GANs to train surveillance models for anomaly detection.”

“Develop GANs to produce synthetic defect images for industrial quality inspection datasets.”

6. General Medical Image Diagnosis

“Develop an AI system that analyzes medical images (X-rays, CT scans, MRI) to detect common abnormalities such as tumors, fractures, and infections.”

“Build deep learning pipelines for automated feature extraction and classification of medical images, reducing the workload of radiologists.”

“Apply GANs to generate high-quality synthetic diagnostic images that improve training datasets for rare disease detection.”

7. Oncology (Cancer Diagnosis)

“Use AI to detect lung cancer nodules in chest CT scans and classify them as benign or malignant.”

“Apply deep learning models for breast cancer detection from mammogram images, improving early screening accuracy.”

“Develop GAN-augmented datasets for histopathology images to improve tumor classification in low-resource settings.”

8. Ophthalmology

“Build AI systems to diagnose diabetic retinopathy, glaucoma, and macular degeneration using retinal fundus images.”

“Leverage GAN-based synthetic eye images to support cross-population validation of ophthalmology AI systems.”

“Develop diagnostic tools that enhance low-resolution or noisy retinal scans for better disease classification.”

9. Neurology (Brain Imaging)

“Use AI models to detect Alzheimer’s disease and Parkinson’s disease from MRI scans by identifying early biomarkers.”

“Develop deep learning systems for brain tumor segmentation and classification from MRI datasets.”

“Apply GANs to generate synthetic MRI brain scans for rare neurological conditions, enabling better diagnosis.”

10. Cardiology

“Develop AI algorithms to detect arrhythmias, heart enlargement, and structural abnormalities from echocardiograms.”

“Use deep learning to analyze cardiac MRI and CT scans for early diagnosis of coronary artery disease.”

“Leverage GANs to generate synthetic cardiac images to train AI systems for underrepresented heart conditions.”

11. Rare & Low-Resource Diseases

“Apply AI to diagnose rare genetic disorders from medical images where annotated datasets are scarce.”

“Develop GAN-based augmentation strategies to expand datasets of rare disease cases for better classification.”

“Design explainable AI tools that provide clear diagnostic reasoning for low-resource medical imaging scenarios.”
"""

# Generation config
generation_config = {
    "temperature": 1,
    "top_p": 0.95,
    "top_k": 40,
    "max_output_tokens": 8192,
    "response_mime_type": "text/plain",
}

# Correct safety settings (latest SDK supports these)
safety_settings = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
]

# Initialize Gemini model
model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    generation_config=generation_config,
    safety_settings=safety_settings,
)

# ===============================
# Streamlit UI
# ===============================
st.set_page_config(page_title="Diagnostic Analytics", page_icon=":robot:")

col1, col2, col3 = st.columns([1, 2, 1])  # center layout
with col2:
    st.image("genai.png", width=500)
    # st.image("img3.png", width=200)

# File upload
upload_file = st.file_uploader(
    "Please upload the image for Analysis", type=["png", "jpg", "jpeg"]
)
submit_button = st.button("Generate image analysis")

# ===============================
# Image Analysis
# ===============================
if submit_button and upload_file:
    with st.spinner("Analyzing image with Gemini... ⏳"):
        image_data = upload_file.getvalue()

        image_parts = [
            {
                "mime_type": "image/jpeg",  # works for jpg/jpeg/png
                "data": image_data,
            }
        ]

        prompt_parts = [image_parts[0], system_prompt]

        response = model.generate_content(prompt_parts)

    st.subheader("AI Analysis Result:")
    st.write(response.text)

elif submit_button and not upload_file:
    st.error("Please upload an image before clicking Generate.")
