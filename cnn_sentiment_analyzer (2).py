import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout
import numpy as np
from typing import Dict, List
import pickle
import re

class CNNSentimentAnalyzer:
    def __init__(self):
        self.max_words = 10000
        self.max_len = 200
        self.embedding_dim = 100
        self.num_classes = 3  # positive, negative, neutral
        
        # Sentiment labels
        self.sentiments = ['negative', 'neutral', 'positive']
        
        # Initialize tokenizer
        self.tokenizer = Tokenizer(num_words=self.max_words)
        
        # Build or load model
        self.model = self._build_model()
        self._load_model()
    
    def _build_model(self) -> tf.keras.Model:
        """Build CNN model for sentiment analysis"""
        model = Sequential([
            Embedding(self.max_words, self.embedding_dim, input_length=self.max_len),
            Conv1D(128, 5, activation='relu'),
            GlobalMaxPooling1D(),
            Dense(64, activation='relu'),
            Dropout(0.5),
            Dense(32, activation='relu'),
            Dropout(0.3),
            Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for analysis"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def _load_model(self):
        """Load pre-trained model and tokenizer if available"""
        try:
            self.model = load_model('models/sentiment_cnn.h5')
            with open('models/sentiment_tokenizer.pkl', 'rb') as f:
                self.tokenizer = pickle.load(f)
            print("Loaded pre-trained sentiment model")
        except FileNotFoundError:
            print("No pre-trained model found, using untrained CNN")
    
    def analyze_sentiment(self, text: str) -> Dict:
        """Analyze sentiment in the given text"""
        try:
            # Preprocess text
            processed_text = self._preprocess_text(text)
            
            # Tokenize and pad
            sequences = self.tokenizer.texts_to_sequences([processed_text])
            padded_sequences = pad_sequences(sequences, maxlen=self.max_len)
            
            # Get predictions
            predictions = self.model.predict(padded_sequences, verbose=0)
            predicted_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_idx])
            predicted_sentiment = self.sentiments[predicted_idx]
            
            # Get all sentiment probabilities
            sentiment_scores = {
                self.sentiments[i]: float(predictions[0][i]) 
                for i in range(len(self.sentiments))
            }
            
            return {
                'sentiment': predicted_sentiment,
                'confidence': confidence,
                'all_scores': sentiment_scores,
                'text': text
            }
            
        except Exception as e:
            print(f"Error in sentiment analysis: {e}")
            return {
                'sentiment': 'neutral',
                'confidence': 0.33,
                'all_scores': {sentiment: 0.33 for sentiment in self.sentiments},
                'text': text
            }
    
    def preprocess_texts(self, texts: List[str]) -> tuple:
        """Preprocess texts for training"""
        from tensorflow.keras.utils import to_categorical
        
        # Preprocess all texts
        processed_texts = [self._preprocess_text(text) for text in texts]
        
        # Fit tokenizer on texts
        self.tokenizer.fit_on_texts(processed_texts)
        
        # Convert to sequences and pad
        sequences = self.tokenizer.texts_to_sequences(processed_texts)
        padded_sequences = pad_sequences(sequences, maxlen=self.max_len)
        
        return padded_sequences, self.tokenizer.word_index
    
    def train_model(self, texts: List[str], labels: List[str], epochs: int = 10):
        """Train the CNN sentiment analysis model"""
        from tensorflow.keras.utils import to_categorical
        
        # Preprocess texts
        X, self.word_index = self.preprocess_texts(texts)
        y = to_categorical([self.sentiments.index(label) for label in labels])
        
        # Split data
        split_idx = int(0.8 * len(X))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        # Train model
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=16,
            verbose=1
        )
        
        # Save model
        self.model.save('models/sentiment_cnn.h5')
        self.save_word_index()
        print("Model saved successfully")
        return history
    
    def save_word_index(self):
        """Save word index to file"""
        with open('models/word_index.pkl', 'wb') as f:
            pickle.dump(self.tokenizer.word_index, f)
    
    def create_sample_training_data(self):
        """Create sample training data for demonstration"""
        texts = [
            "I love this product! It's amazing!",
            "This is terrible, I hate it.",
            "It's okay, nothing special.",
            "Absolutely fantastic! Great job!",
            "Really disappointed with this.",
            "Not bad, could be better.",
            "Wonderful experience!",
            "Awful service, never coming back.",
            "It's fine, average quality.",
            "Excellent! Highly recommended!",
            "Poor quality, waste of money.",
            "Decent product for the price."
        ]
        
        labels = [
            'positive', 'negative', 'neutral', 'positive', 'negative',
            'neutral', 'positive', 'negative', 'neutral', 'positive',
            'negative', 'neutral'
        ]
        
        return texts, labels
