# Multilingual Essay Grading System

This system automatically grades essays written in multiple Indian languages by translating them to English and using a deep learning model to predict scores.

## Features

- Supports multiple Indian languages (Hindi, Tamil, Telugu, Bengali, Gujarati, Kannada, Malayalam, Marathi, Punjabi, Urdu)
- Automatic language detection
- Translation to English
- Deep learning-based essay grading
- Batch processing of essays
- Easy-to-use command-line interface

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd essay-grading-system
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

To train the model on your dataset:

```bash
python train.py --data_path path/to/your/dataset.csv --batch_size 16 --num_epochs 5 --learning_rate 2e-5
```

Arguments:
- `--data_path`: Path to your training data (CSV, TSV, or Excel file)
- `--batch_size`: Batch size for training (default: 16)
- `--num_epochs`: Number of training epochs (default: 5)
- `--learning_rate`: Learning rate for the optimizer (default: 2e-5)
- `--model_name`: Base model name (default: 'bert-base-uncased')

### Testing the Model

To grade a single essay:

```bash
python test.py --model_path path/to/trained/model.pth --essay "Your essay text here"
```

To grade multiple essays from a file:

```bash
python test.py --model_path path/to/trained/model.pth --file_path path/to/essays.csv
```

Arguments:
- `--model_path`: Path to the trained model
- `--essay`: Single essay text to grade
- `--file_path`: Path to file containing multiple essays
- `--model_name`: Base model name (default: 'bert-base-uncased')

## Data Format

The training data should be in CSV, TSV, or Excel format with at least two columns:
- `essay`: The essay text
- `score`: The corresponding score

## Supported Languages

The system supports the following Indian languages:
- Hindi (hi)
- Tamil (ta)
- Telugu (te)
- Bengali (bn)
- Gujarati (gu)
- Kannada (kn)
- Malayalam (ml)
- Marathi (mr)
- Punjabi (pa)
- Urdu (ur)

## Model Architecture

The system uses:
1. Language detection using langdetect
2. Translation using Google Translate API
3. BERT-based model for essay grading
4. Custom preprocessing pipeline for text cleaning

## License

This project is licensed under the MIT License - see the LICENSE file for details. 