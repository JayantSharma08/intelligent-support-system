"""
Basic data quality validation for support ticket data.
Implements simple checks for data integrity and quality.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


class DataValidator:
    """Simple data quality validator for support ticket data"""

    def __init__(self):
        self.validation_results = {}

    def validate_required_fields(self, df: pd.DataFrame) -> Dict:
        """Check for missing values in required fields"""

        required_fields = [
            'ticket_id', 'created_at', 'customer_id', 'product',
            'category', 'subcategory', 'subject', 'description'
        ]

        missing_data = {}
        for field in required_fields:
            if field in df.columns:
                missing_count = df[field].isnull().sum()
                missing_pct = (missing_count / len(df)) * 100
                missing_data[field] = {
                    'missing_count': int(missing_count),
                    'missing_percentage': round(missing_pct, 2)
                }

        return missing_data

    def validate_data_types(self, df: pd.DataFrame) -> Dict:
        """Validate expected data types"""

        type_issues = {}

        # Check datetime fields
        datetime_fields = ['created_at', 'updated_at', 'resolved_at']
        for field in datetime_fields:
            if field in df.columns:
                try:
                    pd.to_datetime(df[field], errors='coerce')
                except Exception as e:
                    type_issues[field] = f"Datetime conversion error: {str(e)}"

        # Check numeric fields - only count values that were originally non-null but became null after coercion
        numeric_fields = ['resolution_time_hours', 'satisfaction_score', 'account_monthly_value']
        for field in numeric_fields:
            if field in df.columns:
                original_not_null = df[field].notna()
                coerced = pd.to_numeric(df[field], errors='coerce')
                non_numeric = (original_not_null & coerced.isnull()).sum()
                if non_numeric > 0:
                    type_issues[field] = f"{non_numeric} non-numeric values found"

        return type_issues

    def validate_business_rules(self, df: pd.DataFrame) -> Dict:
        """Check business logic constraints"""

        rule_violations = {}

        # Resolution time should be positive (when present)
        if 'resolution_time_hours' in df.columns:
            negative_times = (df['resolution_time_hours'] < 0).sum()
            if negative_times > 0:
                rule_violations['negative_resolution_time'] = int(negative_times)

        # Satisfaction score should be 1-5 (when present)
        if 'satisfaction_score' in df.columns:
            # Only check non-null satisfaction scores
            valid_scores = df['satisfaction_score'].notna()
            invalid_scores = (valid_scores & ((df['satisfaction_score'] < 1) | (df['satisfaction_score'] > 5))).sum()
            if invalid_scores > 0:
                rule_violations['invalid_satisfaction_score'] = int(invalid_scores)

        # Created date should be before resolved date (only for resolved tickets)
        if 'created_at' in df.columns and 'resolved_at' in df.columns:
            # Only check tickets where both dates are present
            both_present = df['created_at'].notna() & df['resolved_at'].notna()
            invalid_dates = (both_present & (df['resolved_at'] < df['created_at'])).sum()
            if invalid_dates > 0:
                rule_violations['resolved_before_created'] = int(invalid_dates)

        return rule_violations

    def validate_data_distribution(self, df: pd.DataFrame) -> Dict:
        """Check for unusual data distributions that might indicate quality issues"""

        distribution_issues = {}

        # Check for extreme outliers in resolution time using IQR method
        if 'resolution_time_hours' in df.columns:
            valid_times = df['resolution_time_hours'].dropna()
            if len(valid_times) > 0:
                q75 = valid_times.quantile(0.75)
                q25 = valid_times.quantile(0.25)
                iqr = q75 - q25
                # Values beyond Q3 + 3*IQR are considered extreme outliers
                upper_bound = q75 + (3 * iqr)
                extreme_outliers = (valid_times > upper_bound).sum()
                if extreme_outliers > 0:
                    distribution_issues['extreme_resolution_time_outliers'] = int(extreme_outliers)

        # Check category distribution - identify very rare categories
        if 'category' in df.columns:
            category_counts = df['category'].value_counts()
            min_category_pct = (category_counts.min() / len(df)) * 100
            if min_category_pct < 0.1:  # Less than 0.1% of data
                rare_categories = category_counts[category_counts < len(df) * 0.001]
                if len(rare_categories) > 0:
                    distribution_issues['very_rare_categories'] = rare_categories.to_dict()

        return distribution_issues

    def validate_dataset(self, df: pd.DataFrame) -> Dict:
        """Run full validation suite on dataset"""

        logger.info("Starting data validation")

        validation_results = {
            'dataset_size': len(df),
            'validation_timestamp': pd.Timestamp.now().isoformat(),
            'missing_values': self.validate_required_fields(df),
            'data_types': self.validate_data_types(df),
            'business_rules': self.validate_business_rules(df),
            'distributions': self.validate_data_distribution(df)
        }

        # Calculate overall quality score
        issues_count = (
            len([v for v in validation_results['missing_values'].values() if v['missing_count'] > 0]) +
            len(validation_results['data_types']) +
            len(validation_results['business_rules']) +
            len(validation_results['distributions'])
        )

        validation_results['quality_score'] = max(0, 100 - (issues_count * 5))  # Rough quality scoring

        logger.info(f"Validation complete. Quality score: {validation_results['quality_score']}/100")

        self.validation_results = validation_results
        return validation_results

    def get_data_profile(self, df: pd.DataFrame) -> Dict:
        """Create a basic data profile"""

        # Try to check for duplicates, skip if data contains unhashable types
        try:
            duplicate_count = int(df.duplicated().sum())
        except TypeError:
            # Skip duplicate check if columns contain unhashable types (e.g., numpy arrays)
            duplicate_count = None
            logger.warning("Duplicate check skipped: DataFrame contains unhashable types")

        profile = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.astype(str).to_dict(),
            'memory_usage_mb': round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
            'duplicate_rows': duplicate_count,
            'numeric_summary': df.describe().to_dict() if len(df.select_dtypes(include=[np.number]).columns) > 0 else {},
            'categorical_summary': {
                col: df[col].value_counts().head().to_dict()
                for col in df.select_dtypes(include=['category', 'object']).columns[:5]
            }
        }

        return profile


def validate_support_tickets(df: pd.DataFrame) -> Tuple[Dict, Dict]:
    """
    Convenience function to validate support ticket data

    Returns:
        Tuple of (validation_results, data_profile)
    """

    validator = DataValidator()
    validation_results = validator.validate_dataset(df)
    data_profile = validator.get_data_profile(df)

    return validation_results, data_profile


if __name__ == "__main__":
    # Example usage
    from loader import load_support_tickets # type: ignore

    # Load data
    data_split, analytics = load_support_tickets()

    # Validate training data
    validation_results, profile = validate_support_tickets(data_split.train)

    print("Validation Results:")
    print(f"Quality Score: {validation_results['quality_score']}/100")
    print(f"Issues found: {len(validation_results['business_rules'])} business rule violations")
    print(f"Data profile: {profile['shape']} shape, {profile['memory_usage_mb']} MB")