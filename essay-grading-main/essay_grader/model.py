import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
import logging

class EssayDataset(torch.utils.data.Dataset):
    def __init__(self, essays, scores, tokenizer, max_length=128):
        self.essays = essays
        self.scores = scores
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.essays)

    def __getitem__(self, idx):
        essay = self.essays[idx]
        score = self.scores[idx]
        
        encoding = self.tokenizer(
            essay,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'score': torch.tensor(score, dtype=torch.float)
        }

class EssayGrader(nn.Module):
    def __init__(self, model_name='bert-base-uncased', dropout=0.1):
        super(EssayGrader, self).__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.regressor = nn.Linear(self.bert.config.hidden_size, 1)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0, :]
        pooled_output = self.dropout(pooled_output)
        score = self.regressor(pooled_output)
        return score

class EssayGradingModel:
    def __init__(self, model_name='prajjwal1/bert-tiny', max_length=128):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.max_length = max_length
        
        # Add a simple regression head
        self.regression_head = nn.Linear(self.model.config.hidden_size, 1).to(self.device)
        self.criterion = nn.MSELoss()
        
        logging.info(f"Using model: {model_name}")
        logging.info(f"Max sequence length: {max_length}")
        logging.info(f"Using device: {self.device}")

    def save_model(self, path):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'regression_head_state_dict': self.regression_head.state_dict()
        }, path)
        logging.info(f"Model saved to {path}")

    def load_model(self, path):
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.regression_head.load_state_dict(checkpoint['regression_head_state_dict'])
        logging.info(f"Model loaded from {path}")

    def forward(self, input_ids, attention_mask):
        # Get BERT outputs
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        
        # Get the [CLS] token representation (first token)
        cls_output = outputs.last_hidden_state[:, 0, :]
        
        # Pass through regression head and squeeze to match target shape
        score = self.regression_head(cls_output).squeeze(-1)
        
        return score

    def train(self, train_loader, val_loader, optimizer, num_epochs=5):
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            self.model.train()
            total_loss = 0
            
            for batch in train_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                scores = batch['score'].to(self.device)
                
                optimizer.zero_grad()
                outputs = self.forward(input_ids, attention_mask)
                loss = self.criterion(outputs, scores)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_train_loss = total_loss / len(train_loader)
            val_loss = self.evaluate(val_loader)
            
            logging.info(f'Epoch {epoch+1}/{num_epochs}')
            logging.info(f'Training Loss: {avg_train_loss:.4f}')
            logging.info(f'Validation Loss: {val_loss:.4f}')
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_model('best_model.pth')
    
    def evaluate(self, data_loader):
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                scores = batch['score'].to(self.device)
                
                outputs = self.forward(input_ids, attention_mask)
                loss = self.criterion(outputs, scores)
                total_loss += loss.item()
        
        return total_loss / len(data_loader)
    
    def predict(self, essays):
        self.model.eval()
        predictions = []
        
        with torch.no_grad():
            for essay in essays:
                encoding = self.tokenizer(
                    essay,
                    add_special_tokens=True,
                    max_length=self.max_length,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt'
                )
                
                input_ids = encoding['input_ids'].to(self.device)
                attention_mask = encoding['attention_mask'].to(self.device)
                
                output = self.forward(input_ids, attention_mask)
                predictions.append(output.item())
        
        return predictions 