"""
Data ingestion and preprocessing module for support tickets.
Handles JSON data loading, feature engineering, and basic feature store functionality.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import logging
from dataclasses import dataclass

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DataSplit:
    """Container for train/validation/test splits"""
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


class TicketDataLoader:
    """
    Main data loader class for support ticket ingestion and preprocessing.
    Handles JSON loading, feature engineering, and simple feature store operations.
    """

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.models_dir = self.data_dir / "models"

        # Create directories if they don't exist
        self.processed_dir.mkdir(exist_ok=True)
        self.models_dir.mkdir(exist_ok=True)

        self._df = None
        self._feature_cache = {}

    def load_json_data(self, filename: str = "support_tickets.json") -> pd.DataFrame:
        """Load support tickets from JSON file"""
        file_path = self.raw_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")

        logger.info(f"Loading data from {file_path}")

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            df = pd.DataFrame(data)
            logger.info(f"Loaded {len(df)} tickets from JSON file")

            # Basic data type optimization
            df = self._optimize_datatypes(df)

            self._df = df
            return df

        except Exception as e:
            logger.error(f"Error loading JSON data: {e}")
            raise

    def _optimize_datatypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Optimize dataframe memory usage by converting to appropriate data types"""

        # Convert datetime columns
        datetime_cols = ['created_at', 'updated_at', 'resolved_at']
        for col in datetime_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')

        # Convert categorical columns to save memory
        categorical_cols = [
            'customer_tier', 'product', 'category', 'subcategory',
            'priority', 'severity', 'channel', 'customer_sentiment',
            'resolution_code', 'agent_specialization', 'environment',
            'business_impact', 'language', 'region'
        ]

        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].astype('category')

        # Convert boolean columns
        boolean_cols = [
            'escalated', 'resolution_helpful', 'known_issue',
            'bug_report_filed', 'auto_suggestion_accepted',
            'contains_error_code', 'contains_stack_trace',
            'weekend_ticket', 'after_hours'
        ]

        for col in boolean_cols:
            if col in df.columns:
                df[col] = df[col].astype('bool')

        logger.info("Data types optimized for memory efficiency")
        return df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create engineered features for analytical models"""

        logger.info("Starting feature engineering")
        logger.info(f"Before feature engineering, no. of features: {df.shape[1]}")


        # Time-based features
        df['resolution_time_days'] = df['resolution_time_hours'] / 24
        df['created_hour'] = df['created_at'].dt.hour
        df['created_day_of_week'] = df['created_at'].dt.dayofweek
        df['created_month'] = df['created_at'].dt.month

        # Text length features
        df['subject_length'] = df['subject'].str.len()
        df['description_length'] = df['description'].str.len()

        # Customer interaction features
        df['high_value_customer'] = (df['account_monthly_value'] > df['account_monthly_value'].quantile(0.8))
        df['experienced_customer'] = (df['account_age_days'] > 365)
        df['frequent_reporter'] = (df['previous_tickets'] > 3)

        # Agent performance features
        df['experienced_agent'] = (df['agent_experience_months'] > 12)
        df['complex_resolution'] = (df['resolution_attempts'] > 1) | (df['transferred_count'] > 0)

        # Product stability features
        df['new_product_version'] = (df['product_version_age_days'] < 30)
        df['high_impact_issue'] = df['business_impact'].isin(['high', 'critical'])

        # Escalation risk factors
        df['escalation_risk_score'] = (
            (df['priority'] == 'high').astype(int) * 2 +
            (df['severity'].isin(['P1', 'P2'])).astype(int) * 2 +
            (df['customer_sentiment'] == 'frustrated').astype(int) * 1 +
            (df['high_value_customer']).astype(int) * 1 +
            (df['similar_issues_last_30_days'] > 10).astype(int) * 1
        )

        logger.info(f"After feature engineering, no. of features: {df.shape[1]}")
        return df

    def create_analytical_features(self, df: pd.DataFrame) -> Dict:
        """Create analytical features for business metrics"""

        logger.info("Creating analytical features for business metrics")

        analytics = {}

        # Resolution time analytics
        analytics['avg_resolution_time_by_category'] = df.groupby('category')['resolution_time_hours'].mean().to_dict()
        analytics['avg_resolution_time_by_priority'] = df.groupby('priority')['resolution_time_hours'].mean().to_dict()
        analytics['avg_resolution_time_by_agent'] = df.groupby('agent_id')['resolution_time_hours'].mean().to_dict()

        # Satisfaction drivers
        analytics['satisfaction_by_category'] = df.groupby('category')['satisfaction_score'].mean().to_dict()

        # Fix for JSON serialization: convert Interval keys to strings
        resolution_time_bins = pd.cut(df['resolution_time_hours'], bins=5)
        satisfaction_by_time = df.groupby(resolution_time_bins)['satisfaction_score'].mean()
        analytics['satisfaction_by_resolution_time'] = {str(k): v for k, v in satisfaction_by_time.to_dict().items()}

        # Agent performance metrics
        agent_performance = df.groupby('agent_id').agg({
            'satisfaction_score': 'mean',
            'resolution_time_hours': 'mean',
            'escalated': 'mean',
            'resolution_helpful': 'mean',
            'ticket_id': 'count'
        }).rename(columns={'ticket_id': 'tickets_handled'})

        analytics['agent_performance'] = agent_performance.to_dict('index')

        # Product issue patterns
        analytics['issues_by_product'] = df.groupby(['product', 'category']).size().to_dict()
        analytics['error_frequency'] = df[df['contains_error_code']].groupby('category').size().to_dict()

        logger.info("Analytical features created successfully")
        return analytics

    def split_data(self, df: pd.DataFrame,
                   train_ratio: float = 0.7,
                   val_ratio: float = 0.15,
                   test_ratio: float = 0.15,
                   stratify_column: str = 'category') -> DataSplit:
        """Split data into train/validation/test sets with stratification"""

        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Split ratios must sum to 1.0")

        logger.info(f"Splitting data: {train_ratio:.1%} train, {val_ratio:.1%} val, {test_ratio:.1%} test")

        # Sort by created_at to simulate realistic train/test split
        df_sorted = df.sort_values('created_at').reset_index(drop=True)

        n = len(df_sorted)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_df = df_sorted[:train_end].copy()
        val_df = df_sorted[train_end:val_end].copy()
        test_df = df_sorted[val_end:].copy()

        logger.info(f"Split completed: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

        return DataSplit(train=train_df, validation=val_df, test=test_df)

    def save_processed_data(self, data_split: DataSplit, analytics: Dict) -> None:
        """Save processed data and analytics to files"""

        logger.info("Saving processed data to files")

        # Save data splits
        data_split.train.to_parquet(self.processed_dir / "train.parquet")
        data_split.validation.to_parquet(self.processed_dir / "validation.parquet")
        data_split.test.to_parquet(self.processed_dir / "test.parquet")

        # Save analytics
        with open(self.processed_dir / "analytics.json", 'w') as f:
            # Convert numpy types to native Python types for JSON serialization
            analytics_serializable = self._make_json_serializable(analytics)
            json.dump(analytics_serializable, f, indent=2)

        logger.info("Processed data saved successfully")

    def _make_json_serializable(self, obj):
        """Convert numpy types to native Python types for JSON serialization"""
        if isinstance(obj, dict):
            # Handle both keys and values that might not be JSON serializable
            return {str(key): self._make_json_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_json_serializable(item) for item in obj]
        elif isinstance(obj, tuple):
            return list(obj)  # Convert tuples to lists
        elif isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, (np.floating, float)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif pd.isna(obj):
            return None
        elif hasattr(obj, '__str__'):  # For Interval objects and other complex types
            return str(obj)
        else:
            return obj

    def load_processed_data(self) -> Optional[DataSplit]:
        """Load previously processed data splits"""

        try:
            train_df = pd.read_parquet(self.processed_dir / "train.parquet")
            val_df = pd.read_parquet(self.processed_dir / "validation.parquet")
            test_df = pd.read_parquet(self.processed_dir / "test.parquet")

            logger.info("Loaded processed data from files")
            return DataSplit(train=train_df, validation=val_df, test=test_df)

        except FileNotFoundError:
            logger.warning("No processed data found. Run process_data() first.")
            return None

    def load_analytics(self) -> Optional[Dict]:
        """Load previously computed analytics"""

        try:
            with open(self.processed_dir / "analytics.json", 'r') as f:
                analytics = json.load(f)

            logger.info("Loaded analytics from file")
            return analytics

        except FileNotFoundError:
            logger.warning("No analytics found. Run process_data() first.")
            return None

    def get_feature_summary(self, df: pd.DataFrame) -> Dict:
        """Get summary statistics and info about the dataset"""

        summary = {
            'total_records': len(df),
            'date_range': {
                'start': df['created_at'].min().isoformat() if not df['created_at'].isna().all() else None,
                'end': df['created_at'].max().isoformat() if not df['created_at'].isna().all() else None
            },
            'categories': df['category'].value_counts().to_dict(),
            'products': df['product'].value_counts().to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'numeric_features': df.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_features': df.select_dtypes(include=['category', 'object']).columns.tolist(),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / (1024 * 1024)
        }

        return summary

    def process_data(self, filename: str = "support_tickets.json") -> Tuple[DataSplit, Dict]:
        """Main method to process all data from raw JSON to feature-engineered splits"""

        logger.info("Starting full data processing pipeline")

        # Load raw data
        df = self.load_json_data(filename)

        # Engineer features
        df_features = self.engineer_features(df)

        # Create analytical features
        analytics = self.create_analytical_features(df_features)

        # Split data
        data_split = self.split_data(df_features)

        # Save processed data
        self.save_processed_data(data_split, analytics)

        # Log summary
        summary = self.get_feature_summary(df_features)
        logger.info(f"Processing complete. Dataset summary: {summary['total_records']} records, "
                   f"{len(summary['numeric_features'])} numeric features, "
                   f"{len(summary['categorical_features'])} categorical features")

        return data_split, analytics


# Convenience function for quick data loading
def load_support_tickets(data_dir: str = "data", force_reload: bool = False) -> Tuple[DataSplit, Dict]:
    """
    Convenience function to load support ticket data.

    Args:
        data_dir: Directory containing the data
        force_reload: If True, reprocess data even if processed files exist

    Returns:
        Tuple of (DataSplit, analytics_dict)
    """

    loader = TicketDataLoader(data_dir)

    if not force_reload:
        # Try to load existing processed data
        data_split = loader.load_processed_data()
        analytics = loader.load_analytics()

        if data_split is not None and analytics is not None:
            logger.info("Using existing processed data")
            return data_split, analytics

    # Process data from scratch
    logger.info("Processing data from scratch")
    return loader.process_data()


if __name__ == "__main__":
    # Example usage
    data_path = "data"
    data_split, analytics = load_support_tickets(data_dir=data_path,force_reload=True)

    print(f"Train set: {len(data_split.train)} records")
    print(f"Validation set: {len(data_split.validation)} records")
    print(f"Test set: {len(data_split.test)} records")
    print(f"Analytics keys: {list(analytics.keys())}")