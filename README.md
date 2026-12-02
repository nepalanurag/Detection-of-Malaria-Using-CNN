# Detection of Malaria Using CNN

This project uses Convolutional Neural Networks (CNN) to automate the detection of malaria parasites in blood smear images. The goal is to assist healthcare professionals in rapid and accurate diagnosis, reducing manual workload and improving detection rates. The repository includes data preprocessing, model training, evaluation, prediction functionalities, visualizations, and a comprehensive project report.

## Results

`my_model` on the NIH malaria cell image set (Rajaraman et al., 2018), n = 27,558 (13,779 parasitized / 13,779 uninfected). Numbers from `web/metrics.json` and `dashboard-data/model_evaluation.json`; reproduce with `cd web && python analyze.py --full`.

| Model | n | Accuracy | F1 | AUC | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| **my_model** | 27,558 | 0.932 | 0.932 | 0.958 | 0.929 | 0.935 |
| malaria_cnn | 27,558 | 0.593 | 0.709 | 0.780 | 0.992 | 0.195 |

**Read these as an upper bound, not a test-set score.** The repo records no train/test split, so these are full-set metrics: both models were evaluated on the full 27,558 images, with no held-out test set. Held-out performance would be lower. The older `malaria_cnn` also shows why the full table matters: its 0.99 sensitivity comes with 0.20 specificity, so it is near chance overall.

**Citation.** Nalini, N., Nepal, A., Rijal, A., Dhakal, B., Kandel, S. (2024). Detection of Malaria in Blood Cells Using Convolution Neural Network. In: Shetty, N.R., Prasad, N.H., Nalini, N. (eds) Advances in Computing and Information. ERCICA 2023. Lecture Notes in Electrical Engineering, vol 1104. Springer, Singapore. DOI 10.1007/978-981-99-7622-5_19. Published 16 December 2023. Anurag Nepal is corresponding author.

## Live demo

Try it in your browser: https://malaria-cnn-web.vercel.app/

The full demo package (evaluation, model conversion, and the site source) lives in [`web/`](web/).

## Background

Malaria is a life-threatening disease caused by Plasmodium parasites, transmitted through the bites of infected mosquitoes. Early and accurate detection is crucial for effective treatment. Manual examination of blood smears is time-consuming and prone to human error. Deep learning, especially CNNs, has shown promise in automating image-based diagnosis tasks. The demo classifies single cropped cell images (one step of real malaria diagnosis), and it is a research demo, not a medical device.

## Project Structure

- `Welcome.py`: Main entry point or introduction script.
- `malaria_cnn.h5`, `my_model.h5`: Pre-trained CNN model files.
- `data.csv`, `incidence-of-malaria-sdgs.csv`: Datasets used for analysis and training.
- `archive/`: Contains additional datasets and CSV files.
- `pages/`: Contains scripts and notebooks for data cleaning, progression analysis, visualization, and exported data.
- `notebooka4911bf708.ipynb`: Jupyter notebook for experiments and analysis.
- `requirements.txt`, `Pipfile`: Python dependencies.
- `reports.pdf`: Project report and documentation.
- Image files: Sample images for testing and demonstration.

## Dataset

The primary dataset consists of cell images labeled as infected or uninfected. Additional CSV files provide malaria incidence statistics and related data. Data sources include the World Health Organization and open-access malaria datasets. The evaluation in `web/` uses the public NIH malaria cell image set (Rajaraman et al., 2018): 27,558 segmented thin-blood-smear cell images, half parasitized and half uninfected, from the NLM mirror.

## How to Run

1. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Run prediction or analysis:**

   - **Prediction on your own images:** use the live demo above. It runs `my_model` (accuracy 0.932 on the NIH set) in the browser with a per-prediction uncertainty interval. The old Streamlit prediction page is retired (see `_retired/README.md`): it loaded `malaria_cnn`, the model the `web/` analysis rejected at accuracy 0.593 (near chance), and fed it raw 0-255 BGR pixels.
   - **Legacy Streamlit app:** `streamlit run Welcome.py` (Progression and Visualization pages).
   - **Reproduce the evaluation** (model comparison, bootstrap CIs, calibration, TTA uncertainty, error analysis):
     ```bash
     cd web
     python h5_to_onnx.py      # .h5 weights -> ONNX
     python analyze.py --full  # full evaluation, figures, metrics.json
     ```

3. **Jupyter Notebook:**
   - Open `notebooka4911bf708.ipynb` or `pages/data_cleaning.ipynb` for step-by-step analysis and model training.

## Model Architecture

The CNN model is designed to classify cell images as malaria-infected or uninfected. The architecture typically includes:

- Convolutional layers for feature extraction
- Pooling layers for dimensionality reduction
- Dense (fully connected) layers for classification
- Dropout layers to prevent overfitting

The model is trained using Keras and TensorFlow, with performance evaluated on the full NIH set (see the caveat in Results: no train/test split is recorded). Pre-trained models (`malaria_cnn.h5`, `my_model.h5`) are provided for quick inference.

## Features

- Data cleaning and preprocessing
- CNN model training and evaluation
- Prediction on new images
- Visualization of results
- Comprehensive project report (`reports.pdf`)

## Screencapture

A screencapture of the project result in action is available in the [report_run.pdf](./report_run.pdf) file. You can view or download it directly:

- [View Screencapture PDF](./report_run.pdf)

If your Markdown viewer does not support inline PDF viewing, you can download and open the file locally for a detailed walkthrough of the project interface and results.

## Usage Examples

**Evaluate both shipped models on the 27,558 NIH cell images:**

```bash
cd web
python analyze.py --full   # figures, metrics.json, error_report.json
```

**Malaria incidence visualizations:**

```bash
streamlit run Welcome.py   # then open the Visualization page
```

## Requirements

- Python 3.7+
- TensorFlow, Keras, NumPy, Pandas, Matplotlib (see `requirements.txt`)

## Contributing

Contributions are welcome! To contribute:

- Fork the repository
- Create a new branch for your feature or bugfix
- Submit a pull request with a clear description of your changes

## References

- [World Health Organization Malaria Datasets](https://www.who.int/data/gho/data/themes/malaria)
- Project report: See `reports.pdf`

## Contact

For questions or feedback, please open an issue or contact the repository maintainer.

## License

This project was completed as a capstone project for educational and research purposes. Please cite appropriately if you use this work in your research.
