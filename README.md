# TURBOVISION-AI
### AI-Based Steam Turbine Blade Inspection and Defect Detection System

## About the Project

TURBOVISION-AI is a project based on Python, Machine Learning, Deep Learning and Computer Vision. The main purpose of this project is to inspect steam turbine blade images and identify possible defects using AI-based techniques.

In this project, I have worked with Python and deep learning models to analyse images, detect defect regions and understand the health condition of turbine blades.

The project also aims to provide maintenance suggestions based on the inspection results.

## Problem Statement

Steam turbine blades work continuously under high temperature and pressure. Due to long-term operation, different types of defects can develop on their surfaces.

Manual inspection can take time and requires human effort. So, I wanted to explore how Python and AI techniques can be used to make turbine blade inspection easier and more efficient.

## Objectives

- To develop an AI-based turbine blade inspection system.
- To use Python for image processing and data handling.
- To train deep learning models for defect analysis.
- To identify and highlight possible defect regions.
- To analyse the health condition of turbine blades.
- To generate maintenance recommendations.

## Technologies and Tools Used

**Programming Language**
- Python

**Machine Learning and Deep Learning**
- Convolutional Neural Network (CNN)
- U-Net
- Grad-CAM
- PyTorch
- Torchvision

**Python Libraries**
- NumPy
- Pandas
- OpenCV
- Matplotlib
- Scikit-learn
- Pillow

**Other Tools**
- Kaggle Notebook
- GitHub
- HTML
- CSS
- JavaScript

## Work Done in the Project

### 1. Data Processing Using Python

Python was used to handle the dataset and prepare images for model development. Image processing and data handling were important parts of this project.

### 2. CNN Model Development

I used a Convolutional Neural Network (CNN) to analyse turbine blade images and classify possible defects.

### 3. U-Net Model Development

I used the U-Net architecture for image segmentation. It helps in identifying and highlighting the regions where defects may be present.

### 4. Grad-CAM Visualisation

Grad-CAM was used to understand which image regions influence the CNN model's predictions. It helps in visualising the model's decision-making process.

### 5. Blade Health Assessment

Based on the inspection results, the system provides blade health information and maintenance recommendations.

## Key Features

- Turbine blade image analysis.
- CNN-based defect classification.
- U-Net-based defect segmentation.
- Grad-CAM visualisation.
- Blade health assessment.
- Maintenance recommendations.
- CSV and JSON report generation.

## Project Structure

```text
TURBOVISION-AI/
│
├── app.py
├── README.md
├── requirements.txt
├── best_cnn.pth
├── best_unet.pth
├── latest_cnn.pth
├── latest_unet.pth
├── inspect_cnn.py
├── inspect_unet.py
├── index.html
├── style.css
├── script.js
├── train.csv
├── validation.csv
├── blade_health_report.csv
├── blade_health_report.json
├── maintenance_recommendations.csv
└── maintenance_recommendations.json
```

## How to Run the Project

**Step 1:** Clone or download this repository.

**Step 2:** Install the required Python libraries.

```bash
pip install -r requirements.txt
```

**Step 3:** Make sure the trained model files are available at the paths required by the application.

**Step 4:** Run the application using the configured backend setup.

## Future Scope

- Improving model performance and defect identification.
- Working with a larger turbine blade image dataset.
- Adding real-time inspection features.
- Improving blade health assessment.
- Developing better predictive maintenance solutions.

## Conclusion

Through this project, I explored how Python, Machine Learning and Deep Learning can be applied to a Mechanical Engineering problem.

Working on TURBOVISION-AI helped me understand image processing, model development and the use of AI in turbine blade inspection.

The project is an effort towards making turbine inspection easier and supporting better maintenance decisions.

---

**Project Domain:** Mechanical Engineering | Python | Machine Learning | Deep Learning | Computer Vision
