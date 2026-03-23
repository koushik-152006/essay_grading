import torch
from essay_grader.data_preprocessing import DataPreprocessor
from essay_grader.model import EssayGradingModel
import logging
import argparse
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
from tqdm import tqdm

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def main():
    parser = argparse.ArgumentParser(description='Test the essay grading model')
    parser.add_argument('--data_path', type=str, required=True, help='Path to the test data')
    parser.add_argument('--model_path', type=str, default='final_model.pth', help='Path to the trained model')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for testing')
    args = parser.parse_args()

    # Initialize data preprocessor
    preprocessor = DataPreprocessor()
    
    # Load and preprocess test data
    logging.info("Loading and preprocessing test data...")
    df = preprocessor.load_data(args.data_path)
    X_test, _, y_test, _ = preprocessor.prepare_dataset(df)
    
    # Process essays
    logging.info("Processing essays...")
    X_test_processed, _ = preprocessor.process_batch(X_test)
    
    # Initialize model
    model = EssayGradingModel()
    model.load_model(args.model_path)
    
    # Make predictions
    logging.info("Making predictions...")
    predictions = []
    actual_scores = []
    
    # Process in batches for efficiency
    for i in tqdm(range(0, len(X_test_processed), args.batch_size), desc="Predicting"):
        batch_essays = X_test_processed[i:i + args.batch_size]
        batch_scores = y_test[i:i + args.batch_size]
        
        # Tokenize essays
        encodings = model.tokenizer(
            batch_essays,
            add_special_tokens=True,
            max_length=model.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Move to device
        input_ids = encodings['input_ids'].to(model.device)
        attention_mask = encodings['attention_mask'].to(model.device)
        
        # Get predictions
        with torch.no_grad():
            batch_predictions = model.forward(input_ids, attention_mask)
            predictions.extend(batch_predictions.cpu().numpy())
            actual_scores.extend(batch_scores)
    
    # Convert to numpy arrays
    predictions = np.array(predictions)
    actual_scores = np.array(actual_scores)
    
    # Calculate metrics
    mse = mean_squared_error(actual_scores, predictions)
    mae = mean_absolute_error(actual_scores, predictions)
    r2 = r2_score(actual_scores, predictions)
    
    # Print results
    logging.info("\nTest Results:")
    logging.info(f"Mean Squared Error (MSE): {mse:.4f}")
    logging.info(f"Mean Absolute Error (MAE): {mae:.4f}")
    logging.info(f"R2 Score: {r2:.4f}")
    
    # Print some example predictions
    logging.info("\nExample Predictions:")
    for i in range(min(5, len(predictions))):
        logging.info(f"Essay {i+1}:")
        logging.info(f"  Actual Score: {actual_scores[i]:.2f}")
        logging.info(f"  Predicted Score: {predictions[i]:.2f}")
        logging.info(f"  Error: {abs(actual_scores[i] - predictions[i]):.2f}")

if __name__ == '__main__':
    main() 