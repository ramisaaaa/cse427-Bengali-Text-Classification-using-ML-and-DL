# Bengali Text Classification using ML and DL

A CSE427 project at BRAC University comparing machine learning, deep learning and transformer-based models on Bengali text across three tasks: theme, sentiment and toxicity.

## Project Links
- 📄 [IEEE Report](IEEE_Report.pdf)
- 🎥 [YouTube Presentation](https://youtu.be/GYc9zU-P4gA?si=iUm3xMbRou8ecBjA)
- 💻 [Notebook](cse427_.ipynb)

## Dataset
[Bengali Text Classification Dataset](https://www.kaggle.com/datasets/raselmeya/bengali-text-classification-dataset) from Kaggle: 56,219 samples in 23 categories, with 53,890 left after removing duplicates and empty rows.

| Task | Classes | Samples |
|---|---|---|
| Theme | 13 | 14,845 |
| Sentiment | 5 | 31,767 |
| Toxicity | 5 | 7,278 |

## Method
1. **Preprocessing:** Unicode (NFKC) normalization and whitespace cleanup. Non-Bengali characters are removed for the ML and RNN models, and URLs and HTML tags for BanglaBERT.
2. **Features:** pre-trained Bengali FastText embeddings (300 dimensions) for the ML and RNN models, and the BanglaBERT tokenizer for the transformer.
3. **Split:** stratified 80/20 train/test.

## Models
- **Machine learning:** Gaussian Naive Bayes, Logistic Regression, Linear SVM
- **Deep learning:** Bi-RNN, Bi-GRU, Bi-LSTM
- **Transformer:** BanglaBERT

## Results (weighted F1-score)
| Model | Theme | Sentiment | Toxicity |
|---|---|---|---|
| Naive Bayes | 0.43 | 0.34 | 0.43 |
| Logistic Regression | 0.50 | 0.47 | 0.60 |
| Linear SVM | 0.55 | 0.48 | 0.63 |
| Bi-RNN | 0.50 | 0.46 | 0.55 |
| Bi-GRU | 0.63 | 0.52 | 0.67 |
| Bi-LSTM | 0.61 | 0.52 | 0.65 |
| **BanglaBERT** | **0.67** | **0.59** | **0.76** |

BanglaBERT performed best on all three tasks. Among the recurrent models, Bi-GRU matched or slightly outperformed Bi-LSTM.

## How to Run
1. Open `cse427_.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → GPU**.
3. Run all cells. The dataset and FastText vectors download automatically.

## Authors
- Ramisa Tasmiah
- Shoaib Hossain
- Mohammad Tahmid Chowdhury
