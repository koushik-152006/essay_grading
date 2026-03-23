import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from langdetect import detect
from googletrans import Translator
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import logging
import chardet

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')

class DataPreprocessor:
    def __init__(self):
        self.translator = Translator()
        self.supported_languages = ['hi', 'ta', 'te', 'bn', 'gu', 'kn', 'ml', 'mr', 'pa', 'ur']
        
    def detect_encoding(self, file_path):
        """Detect the encoding of a file"""
        with open(file_path, 'rb') as f:
            result = chardet.detect(f.read())
        return result['encoding']
        
    def load_data(self, file_path):
        """Load essay data from file"""
        try:
            # Detect file encoding
            encoding = self.detect_encoding(file_path)
            logging.info(f"Detected encoding: {encoding}")
            
            if file_path.endswith('.tsv'):
                df = pd.read_csv(file_path, sep='\t', encoding=encoding)
            elif file_path.endswith('.csv'):
                df = pd.read_csv(file_path, encoding=encoding)
            elif file_path.endswith(('.xls', '.xlsx')):
                df = pd.read_excel(file_path)
            else:
                raise ValueError("Unsupported file format")
            
            # Log the column names for debugging
            logging.info(f"Dataset columns: {df.columns.tolist()}")
            
            # Create a new DataFrame with only the required columns
            if 'essay' in df.columns and 'domain1_score' in df.columns:
                new_df = pd.DataFrame()
                new_df['essay'] = df['essay']
                new_df['score'] = df['domain1_score']
                logging.info("Successfully extracted essay and score columns")
                return new_df
            else:
                raise ValueError("Required columns 'essay' and 'domain1_score' not found in dataset")
            
        except Exception as e:
            logging.error(f"Error loading data: {str(e)}")
            raise

    def detect_language(self, text):
        """Detect the language of the input text"""
        try:
            lang = detect(text)
            return lang if lang in self.supported_languages else 'en'
        except:
            return 'en'  # Default to English if detection fails

    def translate_to_english(self, text, src_lang):
        """Translate text to English"""
        try:
            if src_lang == 'en':
                return text
            translation = self.translator.translate(text, src=src_lang, dest='en')
            return translation.text
        except Exception as e:
            logging.error(f"Translation error: {str(e)}")
            return text

    def clean_text(self, text):
        """Clean and preprocess text"""
        # Convert to lowercase
        text = text.lower()
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def preprocess_essay(self, essay):
        """Full preprocessing pipeline for an essay"""
        # Detect language
        lang = self.detect_language(essay)
        # Translate to English if needed
        english_essay = self.translate_to_english(essay, lang)
        # Clean the text
        cleaned_essay = self.clean_text(english_essay)
        return cleaned_essay, lang

    def prepare_dataset(self, df, test_size=0.2, random_state=42):
        """Prepare the dataset for training"""
        # Assuming df has columns: 'essay', 'score'
        X = df['essay'].values
        y = df['score'].values
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        return X_train, X_test, y_train, y_test

    def process_batch(self, essays):
        """Process a batch of essays"""
        processed_essays = []
        detected_languages = []
        
        for essay in essays:
            processed_essay, lang = self.preprocess_essay(essay)
            processed_essays.append(processed_essay)
            detected_languages.append(lang)
            
        return processed_essays, detected_languages 