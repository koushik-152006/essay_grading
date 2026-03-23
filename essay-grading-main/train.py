import torch
import torch.optim as optim
from torch.utils.data import DataLoader, RandomSampler
from essay_grader.data_preprocessing import DataPreprocessor
from essay_grader.model import EssayDataset, EssayGradingModel
import logging
import argparse
from tqdm import tqdm
import time
import sys
import numpy as np
from torch.cuda.amp import autocast, GradScaler

# Set up logging with both file and console output
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

def format_progress(current, total):
    """Format progress as percentage and fraction"""
    percentage = (current / total) * 100
    return f"{current}/{total} ({percentage:.1f}%)"

def main():
    parser = argparse.ArgumentParser(description='Train the essay grading model')
    parser.add_argument('--data_path', type=str, required=True, help='Path to the training data')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=1, help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=2e-4, help='Learning rate')
    parser.add_argument('--model_name', type=str, default='prajjwal1/bert-tiny', help='Base model name')
    parser.add_argument('--max_length', type=int, default=128, help='Maximum sequence length')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=2, help='Number of steps for gradient accumulation')
    parser.add_argument('--subset_size', type=int, default=1000, help='Number of samples to use for training')
    args = parser.parse_args()

    # Initialize data preprocessor
    preprocessor = DataPreprocessor()
    
    # Load and preprocess data
    logging.info("Loading and preprocessing data...")
    df = preprocessor.load_data(args.data_path)
    
    # Take a subset of the data
    if len(df) > args.subset_size:
        df = df.sample(n=args.subset_size, random_state=42)
        logging.info(f"Using subset of {args.subset_size} samples for faster training")
    
    X_train, X_test, y_train, y_test = preprocessor.prepare_dataset(df)
    
    # Process essays
    logging.info("Processing essays...")
    X_train_processed, _ = preprocessor.process_batch(X_train)
    X_test_processed, _ = preprocessor.process_batch(X_test)
    
    # Initialize model with smaller max_length
    model = EssayGradingModel(model_name=args.model_name, max_length=args.max_length)
    
    # Create datasets
    train_dataset = EssayDataset(X_train_processed, y_train, model.tokenizer, max_length=args.max_length)
    test_dataset = EssayDataset(X_test_processed, y_test, model.tokenizer, max_length=args.max_length)
    
    # Create data loaders with RandomSampler for faster training
    train_sampler = RandomSampler(train_dataset)
    train_loader = DataLoader(train_dataset, 
                            sampler=train_sampler,
                            batch_size=args.batch_size,
                            num_workers=2)
    test_loader = DataLoader(test_dataset, 
                           batch_size=args.batch_size,
                           num_workers=2)
    
    # Initialize optimizer with higher learning rate
    optimizer = optim.AdamW(model.model.parameters(), lr=args.learning_rate)
    
    # Initialize gradient scaler for mixed precision
    scaler = GradScaler()
    
    # Training loop with gradient accumulation
    best_val_loss = float('inf')
    start_time = time.time()
    
    # Log dataset statistics
    total_samples = len(train_dataset) + len(test_dataset)
    logging.info("\nDataset Statistics:")
    logging.info(f"Total samples: {total_samples}")
    logging.info(f"Training samples: {len(train_dataset)} ({len(train_dataset)/total_samples*100:.1f}%)")
    logging.info(f"Validation samples: {len(test_dataset)} ({len(test_dataset)/total_samples*100:.1f}%)")
    logging.info(f"Batch size: {args.batch_size}")
    logging.info(f"Gradient accumulation steps: {args.gradient_accumulation_steps}")
    logging.info(f"Effective batch size: {args.batch_size * args.gradient_accumulation_steps}")
    
    for epoch in range(args.num_epochs):
        # Training phase
        model.model.train()
        train_loss = 0
        optimizer.zero_grad()
        
        train_bar = tqdm(train_loader, 
                        desc=f'Epoch {epoch+1}/{args.num_epochs} [Train]',
                        unit='batch',
                        leave=True)
        
        for step, batch in enumerate(train_bar):
            input_ids = batch['input_ids'].to(model.device)
            attention_mask = batch['attention_mask'].to(model.device)
            scores = batch['score'].to(model.device)
            
            # Get model outputs
            outputs = model.forward(input_ids, attention_mask)
            
            # Calculate loss
            loss = model.criterion(outputs, scores)
            loss = loss / args.gradient_accumulation_steps
            loss.backward()
            
            if (step + 1) % args.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
            
            train_loss += loss.item() * args.gradient_accumulation_steps
            train_bar.set_postfix({
                'loss': f'{loss.item() * args.gradient_accumulation_steps:.4f}',
                'avg_loss': f'{train_loss/(step+1):.4f}'
            })
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation phase
        model.model.eval()
        val_loss = 0
        val_bar = tqdm(test_loader, 
                      desc=f'Epoch {epoch+1}/{args.num_epochs} [Val]',
                      unit='batch',
                      leave=True)
        
        with torch.no_grad():
            for batch in val_bar:
                input_ids = batch['input_ids'].to(model.device)
                attention_mask = batch['attention_mask'].to(model.device)
                scores = batch['score'].to(model.device)
                
                # Get model outputs
                outputs = model.forward(input_ids, attention_mask)
                
                # Calculate loss
                loss = model.criterion(outputs, scores)
                val_loss += loss.item()
                val_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'avg_loss': f'{val_loss/(val_bar.n+1):.4f}'
                })
        
        avg_val_loss = val_loss / len(test_loader)
        
        # Log epoch results
        epoch_time = time.time() - start_time
        logging.info(f'\nEpoch {epoch+1}/{args.num_epochs} Summary:')
        logging.info(f'Training Loss: {avg_train_loss:.4f}')
        logging.info(f'Validation Loss: {avg_val_loss:.4f}')
        logging.info(f'Time Elapsed: {epoch_time/60:.1f} minutes')
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.model.state_dict(), 'best_model.pth')
            logging.info("Saved new best model")
    
    # Save the final model
    model.save_model('final_model.pth')
    total_time = time.time() - start_time
    logging.info(f"\nTraining completed in {total_time/60:.1f} minutes")
    logging.info(f"Final Training Loss: {avg_train_loss:.4f}")
    logging.info(f"Final Validation Loss: {avg_val_loss:.4f}")
    logging.info("Model saved as 'final_model.pth'")

if __name__ == '__main__':
    main()