import torch
from essay_grader.data_preprocessing import DataPreprocessor
from essay_grader.model import EssayGradingModel
import logging
import argparse

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def main():
    parser = argparse.ArgumentParser(description='Grade a single essay')
    parser.add_argument('--model_path', type=str, default='final_model.pth', help='Path to the trained model')
    parser.add_argument('--essay', type=str, help='Essay text to grade (optional)')
    args = parser.parse_args()

    # Initialize model and preprocessor
    model = EssayGradingModel()
    model.load_model(args.model_path)
    preprocessor = DataPreprocessor()

    if args.essay:
        # Use essay from command line
        essay = args.essay
    else:
        # Get essay from user input
        print("\nEnter your essay (press Enter twice to finish):")
        lines = []
        while True:
            line = input()
            if not line:
                break
            lines.append(line)
        essay = "\n".join(lines)

    # Process essay
    processed_essay, lang = preprocessor.preprocess_essay(essay)
    
    # Tokenize essay
    encoding = model.tokenizer(
        processed_essay,
        add_special_tokens=True,
        max_length=model.max_length,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    # Move to device
    input_ids = encoding['input_ids'].to(model.device)
    attention_mask = encoding['attention_mask'].to(model.device)
    
    # Get prediction
    with torch.no_grad():
        score = model.forward(input_ids, attention_mask)
        predicted_score = score.item()
    
    # Print results
    print("\nResults:")
    print("-" * 50)
    print(f"Essay Language: {lang}")
    print(f"Predicted Score: {predicted_score:.2f}")
    print("-" * 50)

if __name__ == '__main__':
    main() 