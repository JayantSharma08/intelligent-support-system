"""
Multi-Model Ticket Categorization System
Implements both XGBoost and CNN models for predicting ticket category and subcategory.
"""

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from typing import Dict, Tuple, List
import logging

# Traditional ML
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, classification_report, confusion_matrix

# Deep Learning
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import (
    Input, Embedding, Conv1D, GlobalMaxPooling1D,
    Dense, Dropout, Concatenate
)
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TicketCategorizer:
    """
    Multi-model categorization system for support tickets.
    Supports both XGBoost and CNN approaches.
    """

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.processed_dir = self.data_dir / "processed"
        self.models_dir = self.data_dir / "models"
        self.models_dir.mkdir(exist_ok=True)

        # Feature engineering components
        self.tfidf_vectorizer = None
        self.tokenizer = None
        self.category_encoder = LabelEncoder()
        self.subcategory_encoder = LabelEncoder()

        # Models
        self.xgb_category_model = None
        self.xgb_subcategory_model = None
        self.cnn_model = None

        # Training history
        self.training_history = {}

    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load preprocessed train/val/test data"""
        logger.info("Loading preprocessed data from parquet files")

        train_df = pd.read_parquet(self.processed_dir / "train.parquet")
        val_df = pd.read_parquet(self.processed_dir / "validation.parquet")
        test_df = pd.read_parquet(self.processed_dir / "test.parquet")

        logger.info(f"Loaded: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
        return train_df, val_df, test_df

    def prepare_text_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Combine text fields for better feature extraction"""
        # Combine relevant text fields (convert categorical to string first)
        df['combined_text'] = (
            df['subject'].astype(str).fillna('') + ' ' +
            df['description'].astype(str).fillna('') + ' ' +
            df['error_logs'].astype(str).fillna('') + ' ' +
            df['product'].astype(str).fillna('') + ' ' +
            df['product_module'].astype(str).fillna('') + ' ' +
            df['resolution_code'].astype(str).fillna('') + ' ' +
            df['tags'].apply(lambda x: ' '.join(x) if isinstance(x, list) else '').fillna('')
        )
        return df

    def extract_xgboost_features(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
                                  test_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract features for XGBoost model using TF-IDF and engineered features
        """
        logger.info("Extracting features for XGBoost model")

        # Prepare text features
        train_df = self.prepare_text_features(train_df)
        val_df = self.prepare_text_features(val_df)
        test_df = self.prepare_text_features(test_df)

        # TF-IDF on combined text (limit to top features for efficiency)
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=500,
            ngram_range=(1, 2),
            min_df=2,
            stop_words='english'
        )

        train_tfidf = self.tfidf_vectorizer.fit_transform(train_df['combined_text']).toarray()
        val_tfidf = self.tfidf_vectorizer.transform(val_df['combined_text']).toarray()
        test_tfidf = self.tfidf_vectorizer.transform(test_df['combined_text']).toarray()

        # Numerical and categorical features
        feature_columns = [
            'priority', 'severity', 'channel', 'customer_sentiment',
            'previous_tickets', 'resolution_time_hours', 'escalated',
            'contains_error_code', 'contains_stack_trace', 'business_impact',
            'subject_length', 'description_length', 'high_value_customer', 'experienced_customer',
            'escalation_risk_score', 'affected_users'
        ]

        # Encode categorical features
        cat_features = ['priority', 'severity', 'channel', 'customer_sentiment', 'business_impact']

        for col in cat_features:
            if col in train_df.columns:
                # Convert to string type first to handle categorical dtype
                train_df[col] = train_df[col].astype(str)
                val_df[col] = val_df[col].astype(str)
                test_df[col] = test_df[col].astype(str)

                # Simple label encoding
                all_categories = list(set(train_df[col].unique()) |
                                    set(val_df[col].unique()) |
                                    set(test_df[col].unique()))
                cat_to_idx = {cat: idx for idx, cat in enumerate(all_categories)}

                train_df[col] = train_df[col].map(cat_to_idx).fillna(-1)
                val_df[col] = val_df[col].map(cat_to_idx).fillna(-1)
                test_df[col] = test_df[col].map(cat_to_idx).fillna(-1)

        # Extract numerical features
        available_features = [col for col in feature_columns if col in train_df.columns]
        train_numerical = train_df[available_features].fillna(0).values
        val_numerical = val_df[available_features].fillna(0).values
        test_numerical = test_df[available_features].fillna(0).values

        # Combine TF-IDF and numerical features
        X_train = np.hstack([train_tfidf, train_numerical])
        X_val = np.hstack([val_tfidf, val_numerical])
        X_test = np.hstack([test_tfidf, test_numerical])

        logger.info(f"XGBoost feature shape: {X_train.shape}")
        return X_train, X_val, X_test

    def train_xgboost_models(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
                             test_df: pd.DataFrame) -> Dict:
        """
        Train XGBoost models for both category and subcategory prediction
        """
        logger.info("Training XGBoost models")

        # Extract features
        X_train, X_val, X_test = self.extract_xgboost_features(train_df, val_df, test_df)

        # Encode labels
        y_category_train = self.category_encoder.fit_transform(train_df['category'])
        y_category_val = self.category_encoder.transform(val_df['category'])
        y_category_test = self.category_encoder.transform(test_df['category'])

        y_subcategory_train = self.subcategory_encoder.fit_transform(train_df['subcategory'])
        y_subcategory_val = self.subcategory_encoder.transform(val_df['subcategory'])
        y_subcategory_test = self.subcategory_encoder.transform(test_df['subcategory'])

        # Train category model
        logger.info("Training XGBoost category classifier...")
        self.xgb_category_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            objective='multi:softmax',
            num_class=len(self.category_encoder.classes_),
            eval_metric='mlogloss',
            random_state=42,
            early_stopping_rounds=10
        )

        self.xgb_category_model.fit(
            X_train, y_category_train,
            eval_set=[(X_val, y_category_val)],
            verbose=False
        )

        y_category_train_pred = self.xgb_category_model.predict(X_train)
        y_category_val_pred = self.xgb_category_model.predict(X_val)
        X_train_with_cat = np.hstack([X_train, y_category_train_pred.reshape(-1, 1)])
        X_val_with_cat = np.hstack([X_val, y_category_val_pred.reshape(-1, 1)])

        # Train subcategory model
        logger.info("Training XGBoost subcategory classifier...")
        self.xgb_subcategory_model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=10,
            learning_rate=0.1,
            objective='multi:softmax',
            num_class=len(self.subcategory_encoder.classes_),
            eval_metric='mlogloss',
            random_state=42,
            early_stopping_rounds=10
        )

        self.xgb_subcategory_model.fit(
            X_train_with_cat, y_subcategory_train,
            eval_set=[(X_val_with_cat, y_subcategory_val)],
            verbose=False
        )

        # Evaluate on test set
        y_category_pred = self.xgb_category_model.predict(X_test)
        X_test_with_cat = np.hstack([X_test, y_category_pred.reshape(-1, 1)])
        y_subcategory_pred = self.xgb_subcategory_model.predict(X_test_with_cat)

        # Calculate metrics
        category_f1 = f1_score(y_category_test, y_category_pred, average='weighted')
        subcategory_f1 = f1_score(y_subcategory_test, y_subcategory_pred, average='weighted', zero_division=0)

        logger.info(f"XGBoost Category F1 Score: {category_f1:.4f}")
        logger.info(f"XGBoost Subcategory F1 Score: {subcategory_f1:.4f}")

        results = {
            'model_type': 'XGBoost',
            'category_f1': float(category_f1),
            'subcategory_f1': float(subcategory_f1),
            'category_report': classification_report(
                y_category_test, y_category_pred,
                target_names=self.category_encoder.classes_,
                output_dict=True
            ),
            'subcategory_report': classification_report(
                y_subcategory_test, y_subcategory_pred,
                target_names=self.subcategory_encoder.classes_,
                output_dict=True, zero_division=0
            )
        }

        return results

    def prepare_cnn_features(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
                            test_df: pd.DataFrame, max_words: int = 5000,
                            max_len: int = 200) -> Tuple:
        """
        Prepare features for CNN model using tokenization and padding
        """
        logger.info("Preparing features for CNN model")

        # Prepare text features
        train_df = self.prepare_text_features(train_df)
        val_df = self.prepare_text_features(val_df)
        test_df = self.prepare_text_features(test_df)

        # Tokenize text
        self.tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
        self.tokenizer.fit_on_texts(train_df['combined_text'])

        # Convert to sequences and pad
        X_train_seq = self.tokenizer.texts_to_sequences(train_df['combined_text'])
        X_val_seq = self.tokenizer.texts_to_sequences(val_df['combined_text'])
        X_test_seq = self.tokenizer.texts_to_sequences(test_df['combined_text'])

        X_train = pad_sequences(X_train_seq, maxlen=max_len, padding='post', truncating='post')
        X_val = pad_sequences(X_val_seq, maxlen=max_len, padding='post', truncating='post')
        X_test = pad_sequences(X_test_seq, maxlen=max_len, padding='post', truncating='post')

        # Encode labels
        y_category_train = self.category_encoder.transform(train_df['category'])
        y_category_val = self.category_encoder.transform(val_df['category'])
        y_category_test = self.category_encoder.transform(test_df['category'])

        y_subcategory_train = self.subcategory_encoder.transform(train_df['subcategory'])
        y_subcategory_val = self.subcategory_encoder.transform(val_df['subcategory'])
        y_subcategory_test = self.subcategory_encoder.transform(test_df['subcategory'])

        logger.info(f"CNN input shape: {X_train.shape}")

        return (X_train, X_val, X_test,
                y_category_train, y_category_val, y_category_test,
                y_subcategory_train, y_subcategory_val, y_subcategory_test)

    def build_cnn_model(self, vocab_size: int = 5000, embedding_dim: int = 128,
                       max_len: int = 200, num_categories: int = 10,
                       num_subcategories: int = 30) -> Model:
        """
        Build a CNN model for multi-output classification (category + subcategory)
        """
        logger.info("Building CNN model architecture")

        # Input layer
        input_text = Input(shape=(max_len,), name='text_input')

        # Embedding layer
        embedding = Embedding(vocab_size, embedding_dim, input_length=max_len)(input_text)

        # Multiple CNN branches with different kernel sizes
        conv1 = Conv1D(filters=128, kernel_size=3, activation='relu')(embedding)
        pool1 = GlobalMaxPooling1D()(conv1)

        conv2 = Conv1D(filters=128, kernel_size=4, activation='relu')(embedding)
        pool2 = GlobalMaxPooling1D()(conv2)

        conv3 = Conv1D(filters=128, kernel_size=5, activation='relu')(embedding)
        pool3 = GlobalMaxPooling1D()(conv3)

        # Concatenate all pooled features
        concatenated = Concatenate()([pool1, pool2, pool3])

        # Dense layers
        dense = Dense(256, activation='relu')(concatenated)
        dropout = Dropout(0.5)(dense)

        # Output layers for category and subcategory
        category_output = Dense(num_categories, activation='softmax', name='category')(dropout)
        subcategory_output = Dense(num_subcategories, activation='softmax', name='subcategory')(dropout)

        # Build model
        model = Model(inputs=input_text, outputs=[category_output, subcategory_output])

        # Compile model
        model.compile(
            optimizer='adam',
            loss={
                'category': 'sparse_categorical_crossentropy',
                'subcategory': 'sparse_categorical_crossentropy'
            },
            metrics={
                'category': ['accuracy'],
                'subcategory': ['accuracy']
            },
            loss_weights={'category': 1.0, 'subcategory': 1.0}
        )

        logger.info("CNN model architecture built successfully")
        return model

    def train_cnn_model(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
                       test_df: pd.DataFrame, epochs: int = 10,
                       batch_size: int = 64) -> Dict:
        """
        Train CNN model for category and subcategory prediction
        """
        logger.info("Training CNN model")

        # Prepare features
        (X_train, X_val, X_test,
         y_category_train, y_category_val, y_category_test,
         y_subcategory_train, y_subcategory_val, y_subcategory_test) = \
            self.prepare_cnn_features(train_df, val_df, test_df)

        # Build model
        vocab_size = min(5000, len(self.tokenizer.word_index) + 1)
        num_categories = len(self.category_encoder.classes_)
        num_subcategories = len(self.subcategory_encoder.classes_)

        self.cnn_model = self.build_cnn_model(
            vocab_size=vocab_size,
            num_categories=num_categories,
            num_subcategories=num_subcategories
        )

        # Callbacks
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True
        )

        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-6
        )

        # Train model
        logger.info(f"Training CNN for {epochs} epochs...")
        history = self.cnn_model.fit(
            X_train,
            {'category': y_category_train, 'subcategory': y_subcategory_train},
            validation_data=(
                X_val,
                {'category': y_category_val, 'subcategory': y_subcategory_val}
            ),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )

        # Evaluate on test set
        predictions = self.cnn_model.predict(X_test)
        y_category_pred = np.argmax(predictions[0], axis=1)
        y_subcategory_pred = np.argmax(predictions[1], axis=1)

        # Calculate metrics
        category_f1 = f1_score(y_category_test, y_category_pred, average='weighted')
        subcategory_f1 = f1_score(y_subcategory_test, y_subcategory_pred, average='weighted', zero_division=0)

        logger.info(f"CNN Category F1 Score: {category_f1:.4f}")
        logger.info(f"CNN Subcategory F1 Score: {subcategory_f1:.4f}")

        results = {
            'model_type': 'CNN',
            'category_f1': float(category_f1),
            'subcategory_f1': float(subcategory_f1),
            'training_history': {k: [float(v) for v in vals] for k, vals in history.history.items()},
            'category_report': classification_report(
                y_category_test, y_category_pred,
                target_names=self.category_encoder.classes_,
                output_dict=True
            ),
            'subcategory_report': classification_report(
                y_subcategory_test, y_subcategory_pred,
                target_names=self.subcategory_encoder.classes_,
                output_dict=True, zero_division=0
            )
        }

        return results

    def compare_models(self, xgb_results: Dict, cnn_results: Dict) -> Dict:
        """
        Compare the performance of XGBoost and CNN models
        """
        logger.info("\n" + "="*60)
        logger.info("MODEL COMPARISON - F1 SCORES")
        logger.info("="*60)

        comparison = {
            'xgboost': {
                'category_f1': xgb_results['category_f1'],
                'subcategory_f1': xgb_results['subcategory_f1'],
                'average_f1': (xgb_results['category_f1'] + xgb_results['subcategory_f1']) / 2
            },
            'cnn': {
                'category_f1': cnn_results['category_f1'],
                'subcategory_f1': cnn_results['subcategory_f1'],
                'average_f1': (cnn_results['category_f1'] + cnn_results['subcategory_f1']) / 2
            }
        }

        logger.info(f"\nXGBoost:")
        logger.info(f"  Category F1:    {comparison['xgboost']['category_f1']:.4f}")
        logger.info(f"  Subcategory F1: {comparison['xgboost']['subcategory_f1']:.4f}")
        logger.info(f"  Average F1:     {comparison['xgboost']['average_f1']:.4f}")

        logger.info(f"\nCNN:")
        logger.info(f"  Category F1:    {comparison['cnn']['category_f1']:.4f}")
        logger.info(f"  Subcategory F1: {comparison['cnn']['subcategory_f1']:.4f}")
        logger.info(f"  Average F1:     {comparison['cnn']['average_f1']:.4f}")

        # Determine winner
        if comparison['xgboost']['average_f1'] > comparison['cnn']['average_f1']:
            winner = 'XGBoost'
            margin = comparison['xgboost']['average_f1'] - comparison['cnn']['average_f1']
        else:
            winner = 'CNN'
            margin = comparison['cnn']['average_f1'] - comparison['xgboost']['average_f1']

        logger.info(f"\nWinner: {winner} (by {margin:.4f} average F1)")
        logger.info("="*60)

        comparison['winner'] = winner
        comparison['margin'] = float(margin)

        return comparison

    def save_models(self):
        """Save trained models and encoders"""
        logger.info("Saving models and encoders")

        # Save XGBoost models
        if self.xgb_category_model:
            with open(self.models_dir / 'xgb_category_model.pkl', 'wb') as f:
                pickle.dump(self.xgb_category_model, f)

        if self.xgb_subcategory_model:
            with open(self.models_dir / 'xgb_subcategory_model.pkl', 'wb') as f:
                pickle.dump(self.xgb_subcategory_model, f)

        # Save CNN model
        if self.cnn_model:
            self.cnn_model.save(self.models_dir / 'cnn_model.h5')

        # Save encoders and vectorizers
        with open(self.models_dir / 'category_encoder.pkl', 'wb') as f:
            pickle.dump(self.category_encoder, f)

        with open(self.models_dir / 'subcategory_encoder.pkl', 'wb') as f:
            pickle.dump(self.subcategory_encoder, f)

        if self.tfidf_vectorizer:
            with open(self.models_dir / 'tfidf_vectorizer.pkl', 'wb') as f:
                pickle.dump(self.tfidf_vectorizer, f)

        if self.tokenizer:
            with open(self.models_dir / 'tokenizer.pkl', 'wb') as f:
                pickle.dump(self.tokenizer, f)

        logger.info("Models saved successfully")

    def train_and_compare(self) -> Dict:
        """
        Main method to train both models and compare their performance
        """
        logger.info("Starting multi-model training and comparison")

        # Load data
        train_df, val_df, test_df = self.load_data()

        # Train XGBoost models
        xgb_results = self.train_xgboost_models(train_df, val_df, test_df)

        # Train CNN model
        cnn_results = self.train_cnn_model(train_df, val_df, test_df)

        # Compare models
        comparison = self.compare_models(xgb_results, cnn_results)

        # Save models
        self.save_models()

        # Compile final results
        final_results = {
            'xgboost_results': xgb_results,
            'cnn_results': cnn_results,
            'comparison': comparison
        }

        # Save results
        with open(self.models_dir / 'model_comparison.json', 'w') as f:
            # Remove non-serializable objects
            results_to_save = {
                'xgboost': {
                    'category_f1': xgb_results['category_f1'],
                    'subcategory_f1': xgb_results['subcategory_f1']
                },
                'cnn': {
                    'category_f1': cnn_results['category_f1'],
                    'subcategory_f1': cnn_results['subcategory_f1']
                },
                'comparison': comparison
            }
            json.dump(results_to_save, f, indent=2)

        logger.info("Training and comparison completed successfully!")
        return final_results


def main():
    """Main execution function"""
    categorizer = TicketCategorizer(data_dir="data")
    results = categorizer.train_and_compare()

    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"Models saved to: {categorizer.models_dir}")
    print(f"Results saved to: {categorizer.models_dir / 'model_comparison.json'}")


if __name__ == "__main__":
    main()
