import torch
from transformers import BertTokenizer, BertForSequenceClassification
import numpy as np
from typing import Dict, List

class BertEmotionAnalyzer:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = 'bert-base-uncased'

        # Emotion labels
        self.emotions = ['anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise', 'neutral']

        # Default to no transformer model; we'll try to load it, but if that
        # fails (e.g. no internet to reach Hugging Face), we fall back to a
        # simple keyword-based analyzer so the app still runs.
        self.tokenizer = None
        self.model = None

        try:
            self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
            
            # Initialize model for emotion classification
            self.model = BertForSequenceClassification.from_pretrained(
                self.model_name,
                num_labels=7  # 7 basic emotions
            )
            self.model.to(self.device)
            self.model.eval()
            
            # Load pre-trained weights if available
            self._load_model()
        except Exception as e:
            # If we cannot download/load the transformer model (e.g. no
            # internet or HF unreachable), log and continue with fallback.
            print(f"Warning: could not load BERT model from Hugging Face: {e}")
            print("Falling back to simple keyword-based emotion analysis.")
    
    def _load_model(self):
        """Load pre-trained emotion classification model"""
        try:
            # Try to load saved model weights
            self.model.load_state_dict(torch.load('models/emotion_bert.pth', map_location=self.device))
            print("Loaded pre-trained emotion model")
        except FileNotFoundError:
            print("No pre-trained model found, using base BERT")
            # Initialize with random weights for demonstration
            self._initialize_emotion_layers()
    
    def _initialize_emotion_layers(self):
        """Initialize the classification layer for emotion analysis"""
        # Reinitialize the classifier for 7 emotion classes
        self.model.classifier = torch.nn.Linear(self.model.config.hidden_size, 7)
        torch.nn.init.xavier_uniform_(self.model.classifier.weight)
        torch.nn.init.zeros_(self.model.classifier.bias)
    
    def analyze_emotion(self, text: str) -> Dict:
        """Analyze emotion in the given text.

        If the BERT model is available, use it. Otherwise, fall back to a
        simple keyword-based analyzer so the app can run offline.
        """
        # Fallback path: no transformer model loaded
        if self.tokenizer is None or self.model is None:
            t = text.lower()

            # Very simple keyword-based heuristic
            if any(w in t for w in ["angry", "mad", "furious", "rage"]):
                emotion = 'anger'
            elif any(w in t for w in ["disgust", "gross", "nasty", "revolting"]):
                emotion = 'disgust'
            elif any(w in t for w in ["scared", "afraid", "anxious", "worried", "nervous", "stressed", "stress"]):
                emotion = 'fear'
            elif any(w in t for w in ["happy", "joy", "joyful", "excited", "glad"]):
                emotion = 'happiness'
            elif any(w in t for w in ["sad", "down", "depressed", "lonely"]):
                emotion = 'sadness'
            elif any(w in t for w in ["surprised", "shocked", "amazed", "wow"]):
                emotion = 'surprise'
            else:
                emotion = 'neutral'

            # Build simple scores: 0.7 for chosen emotion, remainder spread
            scores = {e: 0.05 for e in self.emotions}
            scores[emotion] = 0.7

            return {
                'emotion': emotion,
                'confidence': 0.7,
                'all_scores': scores,
                'text': text
            }

        # Normal path: use BERT model
        try:
            # Tokenize input
            inputs = self.tokenizer(
                text,
                return_tensors='pt',
                truncation=True,
                padding=True,
                max_length=512
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=-1)
                
                # Get predicted emotion and confidence
                predicted_idx = torch.argmax(probabilities, dim=-1).item()
                confidence = probabilities[0][predicted_idx].item()
                predicted_emotion = self.emotions[predicted_idx]
                
                # Get all emotion probabilities
                emotion_scores = {
                    self.emotions[i]: prob.item()
                    for i, prob in enumerate(probabilities[0])
                }
                
                return {
                    'emotion': predicted_emotion,
                    'confidence': confidence,
                    'all_scores': emotion_scores,
                    'text': text
                }
                
        except Exception as e:
            print(f"Error in emotion analysis: {e}")
            return {
                'emotion': 'neutral',
                'confidence': 0.5,
                'all_scores': {emotion: 0.14 for emotion in self.emotions},
                'text': text
            }
    
    def train_model(self, texts: List[str], labels: List[str], epochs: int = 3):
        """Train the emotion classification model"""
        from torch.utils.data import DataLoader, Dataset
        from torch.optim import AdamW
        
        class EmotionDataset(Dataset):
            def __init__(self, texts, labels, tokenizer, emotions, max_length=128):
                self.texts = texts
                # Store the emotion label list explicitly on the dataset
                self.emotions = emotions
                self.labels = [self.emotions.index(label) for label in labels]
                self.tokenizer = tokenizer
                self.max_length = max_length
            
            def __len__(self):
                return len(self.texts)
            
            def __getitem__(self, idx):
                text = self.texts[idx]
                label = self.labels[idx]
                
                encoding = self.tokenizer(
                    text,
                    truncation=True,
                    padding='max_length',
                    max_length=self.max_length,
                    return_tensors='pt'
                )
                
                return {
                    'input_ids': encoding['input_ids'].flatten(),
                    'attention_mask': encoding['attention_mask'].flatten(),
                    'labels': torch.tensor(label, dtype=torch.long)
                }
        
        # Create dataset and dataloader
        dataset = EmotionDataset(texts, labels, self.tokenizer, self.emotions)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
        
        # Setup optimizer
        optimizer = AdamW(self.model.parameters(), lr=2e-5)
        
        # Training loop
        self.model.train()
        epoch_metrics = []

        for epoch in range(epochs):
            total_loss = 0.0
            correct_predictions = 0
            total_predictions = 0

            for batch in dataloader:
                optimizer.zero_grad()

                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                loss = outputs.loss
                total_loss += loss.item()

                # Compute accuracy for this batch
                logits = outputs.logits
                preds = torch.argmax(logits, dim=-1)
                correct_predictions += (preds == labels).sum().item()
                total_predictions += labels.size(0)

                loss.backward()
                optimizer.step()

            avg_loss = total_loss / len(dataloader)
            accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0

            epoch_metrics.append({
                'epoch': epoch + 1,
                'loss': avg_loss,
                'accuracy': accuracy,
            })

            print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")

        # Save the trained model
        torch.save(self.model.state_dict(), 'models/emotion_bert.pth')
        print("Model saved successfully")

        # Return metrics so they can be logged or inspected by the caller
        return {
            'epochs': epochs,
            'epoch_metrics': epoch_metrics,
            'final_loss': epoch_metrics[-1]['loss'] if epoch_metrics else None,
            'final_accuracy': epoch_metrics[-1]['accuracy'] if epoch_metrics else None,
        }
