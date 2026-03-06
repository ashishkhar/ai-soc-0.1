from mcp.server.fastmcp import FastMCP
import pandas as pd
import numpy as np
import json
import os
import pickle
from datetime import datetime
from typing import List, Dict, Any, Optional, Union
from dotenv import load_dotenv
import hashlib

# Machine Learning Libraries
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.cluster import DBSCAN, KMeans, AgglomerativeClustering, OPTICS, MeanShift
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    IsolationForest, AdaBoostClassifier
)
from sklearn.svm import SVC, SVR, OneClassSVM
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.decomposition import PCA, TruncatedSVD, FactorAnalysis
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, silhouette_score,
    davies_bouldin_score, calinski_harabasz_score,
    mean_squared_error, mean_absolute_error, r2_score
)

# Load environment variables
load_dotenv()

mcp = FastMCP("Machine Learning Analysis Server")

# Configuration
DEFAULT_DATA_PATH = os.getenv("DEFAULT_LOG_PATH", "dataset/siem_data.csv")
ALLOWED_DATA_DIRECTORY = os.getenv("ALLOWED_LOG_DIRECTORY", "dataset/")
MODEL_STORAGE_PATH = os.getenv("MODEL_STORAGE_PATH", "dataset/.ml_models/")
ML_RESULTS_PATH = os.getenv("ML_RESULTS_PATH", "dataset/.ml_results.json")

# Create model storage directory if it doesn't exist
os.makedirs(MODEL_STORAGE_PATH, exist_ok=True)

# Global caches
_data_cache = {}
_model_cache = {}


def validate_data_path(file_path: str) -> str:
    """Validate that data file path is within allowed directory"""
    if not file_path:
        return DEFAULT_DATA_PATH
    
    abs_path = os.path.abspath(file_path)
    allowed_dir = os.path.abspath(ALLOWED_DATA_DIRECTORY)
    
    if not abs_path.startswith(allowed_dir):
        raise ValueError(f"Access denied: File must be within {ALLOWED_DATA_DIRECTORY}")
    
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Data file not found: {abs_path}")
    
    return abs_path


def load_data(file_path: str = None) -> pd.DataFrame:
    """Load data with caching"""
    global _data_cache
    validated_path = validate_data_path(file_path)
    
    if validated_path not in _data_cache:
        _data_cache[validated_path] = pd.read_csv(validated_path, low_memory=False)
    
    return _data_cache[validated_path]


def save_ml_results(result_id: str, algorithm: str, results: Dict[str, Any], data_file: str = None) -> None:
    """Save ML results to storage"""
    try:
        if os.path.exists(ML_RESULTS_PATH):
            with open(ML_RESULTS_PATH, 'r') as f:
                all_results = json.load(f)
        else:
            all_results = {}
        
        all_results[result_id] = {
            "algorithm": algorithm,
            "timestamp": datetime.now().isoformat(),
            "data_file": data_file,
            "results": results
        }
        
        with open(ML_RESULTS_PATH, 'w') as f:
            json.dump(all_results, f, indent=2)
    except Exception as e:
        print(f"Warning: Failed to save ML results: {str(e)}")


def save_model(model, model_id: str, metadata: Dict[str, Any]) -> str:
    """Save trained model to disk"""
    try:
        model_path = os.path.join(MODEL_STORAGE_PATH, f"{model_id}.pkl")
        with open(model_path, 'wb') as f:
            pickle.dump({'model': model, 'metadata': metadata}, f)
        return model_path
    except Exception as e:
        raise Exception(f"Failed to save model: {str(e)}")


def load_model(model_id: str):
    """Load trained model from disk"""
    try:
        model_path = os.path.join(MODEL_STORAGE_PATH, f"{model_id}.pkl")
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
        return data['model'], data['metadata']
    except Exception as e:
        raise Exception(f"Failed to load model: {str(e)}")


def generate_id(prefix: str, params: str = "") -> str:
    """Generate unique ID for results/models"""
    timestamp = datetime.now().isoformat()
    hash_input = f"{prefix}_{params}_{timestamp}"
    return f"{prefix}_{hashlib.md5(hash_input.encode()).hexdigest()[:10]}"


def auto_detect_features(df: pd.DataFrame, exclude_columns: List[str] = None) -> List[str]:
    """Automatically detect suitable feature columns"""
    if exclude_columns is None:
        exclude_columns = []
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [col for col in numeric_cols if col not in exclude_columns and df[col].nunique() > 1]
    
    return feature_cols


def prepare_features(df: pd.DataFrame, feature_columns: List[str], 
                     text_columns: List[str] = None, 
                     categorical_columns: List[str] = None,
                     scale: bool = True) -> tuple:
    """Prepare features for ML with encoding and scaling"""
    X = df[feature_columns].copy()
    
    # Handle text columns with TF-IDF
    tfidf_features = None
    if text_columns:
        text_data = df[text_columns[0]].fillna('').astype(str)
        vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
        tfidf_features = vectorizer.fit_transform(text_data).toarray()
    
    # Encode categorical columns
    if categorical_columns:
        for col in categorical_columns:
            if col in X.columns:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
    
    # Fill missing values
    X = X.fillna(X.mean() if len(X.select_dtypes(include=[np.number]).columns) > 0 else 0)
    
    # Scale features
    scaler = None
    if scale and len(X.columns) > 0:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    
    # Combine with TF-IDF features if present
    if tfidf_features is not None:
        tfidf_df = pd.DataFrame(tfidf_features, index=X.index, 
                                columns=[f'tfidf_{i}' for i in range(tfidf_features.shape[1])])
        X = pd.concat([X, tfidf_df], axis=1)
    
    return X.values, scaler


@mcp.tool()
def discover_ml_features(
    data_file: str = None,
    min_unique_values: int = 2
) -> str:
    """
    Discover and analyze features suitable for machine learning in any dataset.
    
    Args:
        data_file: Path to data file (optional)
        min_unique_values: Minimum unique values for a feature (default: 2)
    
    Returns:
        JSON with feature analysis and recommendations
    """
    df = load_data(data_file)
    
    # Analyze numeric features
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_features = []
    for col in numeric_cols:
        if df[col].nunique() >= min_unique_values:
            numeric_features.append({
                'column': col,
                'type': 'numeric',
                'unique_values': int(df[col].nunique()),
                'missing_pct': round(df[col].isnull().sum() / len(df) * 100, 2),
                'mean': float(df[col].mean()),
                'std': float(df[col].std()),
                'min': float(df[col].min()),
                'max': float(df[col].max())
            })
    
    # Analyze categorical features
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    categorical_features = []
    text_features = []
    
    for col in categorical_cols:
        unique_count = df[col].nunique()
        avg_length = df[col].dropna().astype(str).str.len().mean()
        
        if avg_length > 50:  # Likely text
            text_features.append({
                'column': col,
                'type': 'text',
                'unique_values': int(unique_count),
                'avg_length': round(avg_length, 2),
                'suitable_for_tfidf': True
            })
        elif unique_count >= min_unique_values:
            categorical_features.append({
                'column': col,
                'type': 'categorical',
                'unique_values': int(unique_count),
                'top_values': df[col].value_counts().head(5).to_dict(),
                'suitable_for_encoding': unique_count < 100
            })
    
    # Potential target variables
    target_candidates = []
    for col in df.columns:
        unique_count = df[col].nunique()
        if 2 <= unique_count <= 20:  # Good for classification
            target_candidates.append({
                'column': col,
                'unique_values': int(unique_count),
                'distribution': df[col].value_counts().head(10).to_dict(),
                'suitable_for': 'classification'
            })
    
    results = {
        'summary': {
            'total_columns': len(df.columns),
            'total_rows': len(df),
            'numeric_features': len(numeric_features),
            'categorical_features': len(categorical_features),
            'text_features': len(text_features),
            'target_candidates': len(target_candidates)
        },
        'numeric_features': numeric_features,
        'categorical_features': categorical_features,
        'text_features': text_features,
        'target_candidates': target_candidates,
        'recommendations': {
            'clustering': len(numeric_features) >= 2,
            'classification': len(target_candidates) > 0 and len(numeric_features) >= 1,
            'text_analysis': len(text_features) > 0,
            'anomaly_detection': len(numeric_features) >= 2
        }
    }
    
    return json.dumps(results, indent=2)


@mcp.tool()
def tfidf_analysis(
    data_file: str = None,
    text_column: str = None,
    max_features: int = 100,
    ngram_range: tuple = (1, 1),
    min_df: int = 1,
    max_df: float = 1.0,
    save_results: bool = True
) -> str:
    """
    Perform TF-IDF (Term Frequency-Inverse Document Frequency) analysis on text data.
    Extract important terms and create feature vectors from text.
    
    Args:
        data_file: Path to data file (optional)
        text_column: Column containing text (auto-detects if None)
        max_features: Maximum number of features to extract (default: 100)
        ngram_range: N-gram range as tuple (default: (1,1) for unigrams)
        min_df: Minimum document frequency (default: 1)
        max_df: Maximum document frequency (default: 1.0)
        save_results: Save results (default: True)
    
    Returns:
        JSON with TF-IDF analysis results
    """
    df = load_data(data_file)
    
    # Auto-detect text column
    if not text_column:
        for col in df.columns:
            if df[col].dtype == 'object' and df[col].dropna().astype(str).str.len().mean() > 20:
                text_column = col
                break
    
    if not text_column or text_column not in df.columns:
        return json.dumps({"error": "No suitable text column found"})
    
    # Prepare text data
    texts = df[text_column].fillna('').astype(str).tolist()
    
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        stop_words='english'
    )
    
    # Fit and transform
    tfidf_matrix = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()
    
    # Get top terms by average TF-IDF score
    avg_tfidf = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
    top_indices = avg_tfidf.argsort()[-50:][::-1]
    
    top_terms = []
    for idx in top_indices:
        top_terms.append({
            'term': feature_names[idx],
            'avg_tfidf_score': float(avg_tfidf[idx])
        })
    
    # Document statistics
    doc_lengths = [len(text.split()) for text in texts]
    
    results = {
        'summary': {
            'text_column': text_column,
            'total_documents': len(texts),
            'vocabulary_size': len(feature_names),
            'max_features': max_features,
            'ngram_range': ngram_range,
            'avg_doc_length': round(np.mean(doc_lengths), 2),
            'matrix_shape': tfidf_matrix.shape
        },
        'top_terms': top_terms[:20],
        'feature_names': feature_names.tolist()[:50]
    }
    
    if save_results:
        result_id = generate_id("tfidf", text_column)
        save_ml_results(result_id, "tfidf", results, data_file)
        results['result_id'] = result_id
        
        # Save vectorizer
        model_path = save_model(vectorizer, result_id, {
            'type': 'tfidf_vectorizer',
            'text_column': text_column,
            'max_features': max_features
        })
        results['model_saved'] = model_path
    
    return json.dumps(results, indent=2)


@mcp.tool()
def dbscan_clustering(
    data_file: str = None,
    feature_columns: List[str] = None,
    eps: float = 0.5,
    min_samples: int = 5,
    metric: str = 'euclidean',
    save_results: bool = True
) -> str:
    """
    Perform DBSCAN (Density-Based Spatial Clustering) on data.
    Great for finding clusters of arbitrary shape and identifying outliers.
    
    Args:
        data_file: Path to data file (optional)
        feature_columns: Columns to use as features (auto-detects if None)
        eps: Maximum distance between samples (default: 0.5)
        min_samples: Minimum samples in neighborhood (default: 5)
        metric: Distance metric (default: 'euclidean')
        save_results: Save results (default: True)
    
    Returns:
        JSON with clustering results
    """
    df = load_data(data_file)
    
    # Auto-detect features
    if not feature_columns:
        feature_columns = auto_detect_features(df)
    
    if not feature_columns:
        return json.dumps({"error": "No suitable numeric features found"})
    
    # Prepare features
    X, scaler = prepare_features(df, feature_columns, scale=True)
    
    # Run DBSCAN
    dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
    labels = dbscan.fit_predict(X)
    
    # Analyze clusters
    unique_labels = set(labels)
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    n_noise = list(labels).count(-1)
    
    cluster_info = []
    for label in sorted(unique_labels):
        if label == -1:
            cluster_info.append({
                'cluster': 'noise',
                'size': n_noise,
                'percentage': round(n_noise / len(labels) * 100, 2)
            })
        else:
            cluster_size = list(labels).count(label)
            cluster_info.append({
                'cluster': int(label),
                'size': int(cluster_size),
                'percentage': round(cluster_size / len(labels) * 100, 2)
            })
    
    results = {
        'summary': {
            'algorithm': 'DBSCAN',
            'total_samples': len(labels),
            'n_clusters': int(n_clusters),
            'n_noise_points': int(n_noise),
            'noise_percentage': round(n_noise / len(labels) * 100, 2),
            'parameters': {
                'eps': eps,
                'min_samples': min_samples,
                'metric': metric
            },
            'features_used': feature_columns
        },
        'cluster_distribution': cluster_info,
        'cluster_labels': labels.tolist()[:100]  # First 100 for preview
    }
    
    # Calculate silhouette score if we have clusters
    if n_clusters > 1:
        # Filter out noise points for silhouette score
        mask = labels != -1
        if mask.sum() > 1:
            silhouette = silhouette_score(X[mask], labels[mask])
            results['metrics'] = {
                'silhouette_score': round(float(silhouette), 4)
            }
    
    if save_results:
        result_id = generate_id("dbscan", f"eps{eps}")
        save_ml_results(result_id, "dbscan", results, data_file)
        results['result_id'] = result_id
        
        # Save model and scaler
        model_path = save_model({'model': dbscan, 'scaler': scaler, 'labels': labels}, 
                               result_id, {
            'algorithm': 'DBSCAN',
            'feature_columns': feature_columns,
            'eps': eps,
            'min_samples': min_samples
        })
        results['model_saved'] = model_path
    
    return json.dumps(results, indent=2)


@mcp.tool()
def kmeans_clustering(
    data_file: str = None,
    feature_columns: List[str] = None,
    n_clusters: int = 3,
    max_iter: int = 300,
    n_init: int = 10,
    save_results: bool = True
) -> str:
    """
    Perform K-Means clustering on data.
    Partition data into K distinct clusters based on feature similarity.
    
    Args:
        data_file: Path to data file (optional)
        feature_columns: Columns to use as features (auto-detects if None)
        n_clusters: Number of clusters (default: 3)
        max_iter: Maximum iterations (default: 300)
        n_init: Number of initializations (default: 10)
        save_results: Save results (default: True)
    
    Returns:
        JSON with clustering results
    """
    df = load_data(data_file)
    
    if not feature_columns:
        feature_columns = auto_detect_features(df)
    
    if not feature_columns:
        return json.dumps({"error": "No suitable numeric features found"})
    
    X, scaler = prepare_features(df, feature_columns, scale=True)
    
    # Run K-Means
    kmeans = KMeans(n_clusters=n_clusters, max_iter=max_iter, n_init=n_init, random_state=42)
    labels = kmeans.fit_predict(X)
    
    # Analyze clusters
    cluster_info = []
    for i in range(n_clusters):
        cluster_size = list(labels).count(i)
        cluster_center = kmeans.cluster_centers_[i]
        
        cluster_info.append({
            'cluster': int(i),
            'size': int(cluster_size),
            'percentage': round(cluster_size / len(labels) * 100, 2),
            'center': cluster_center.tolist()[:10]  # First 10 dimensions
        })
    
    # Calculate metrics
    silhouette = silhouette_score(X, labels)
    davies_bouldin = davies_bouldin_score(X, labels)
    calinski_harabasz = calinski_harabasz_score(X, labels)
    
    results = {
        'summary': {
            'algorithm': 'K-Means',
            'total_samples': len(labels),
            'n_clusters': n_clusters,
            'parameters': {
                'n_clusters': n_clusters,
                'max_iter': max_iter,
                'n_init': n_init
            },
            'features_used': feature_columns,
            'inertia': float(kmeans.inertia_)
        },
        'cluster_distribution': cluster_info,
        'metrics': {
            'silhouette_score': round(float(silhouette), 4),
            'davies_bouldin_index': round(float(davies_bouldin), 4),
            'calinski_harabasz_score': round(float(calinski_harabasz), 4)
        },
        'cluster_labels': labels.tolist()[:100]
    }
    
    if save_results:
        result_id = generate_id("kmeans", f"k{n_clusters}")
        save_ml_results(result_id, "kmeans", results, data_file)
        results['result_id'] = result_id
        
        model_path = save_model({'model': kmeans, 'scaler': scaler, 'labels': labels}, 
                               result_id, {
            'algorithm': 'K-Means',
            'feature_columns': feature_columns,
            'n_clusters': n_clusters
        })
        results['model_saved'] = model_path
    
    return json.dumps(results, indent=2)


@mcp.tool()
def isolation_forest_anomaly_detection(
    data_file: str = None,
    feature_columns: List[str] = None,
    contamination: float = 0.1,
    n_estimators: int = 100,
    max_samples: Union[int, str] = 'auto',
    save_results: bool = True
) -> str:
    """
    Detect anomalies using Isolation Forest algorithm.
    Isolates anomalies by randomly selecting features and split values.
    
    Args:
        data_file: Path to data file (optional)
        feature_columns: Columns to use as features (auto-detects if None)
        contamination: Expected proportion of outliers (default: 0.1)
        n_estimators: Number of trees (default: 100)
        max_samples: Samples to train each tree (default: 'auto')
        save_results: Save results (default: True)
    
    Returns:
        JSON with anomaly detection results
    """
    df = load_data(data_file)
    
    if not feature_columns:
        feature_columns = auto_detect_features(df)
    
    if not feature_columns:
        return json.dumps({"error": "No suitable numeric features found"})
    
    X, scaler = prepare_features(df, feature_columns, scale=True)
    
    # Run Isolation Forest
    iso_forest = IsolationForest(
        contamination=contamination,
        n_estimators=n_estimators,
        max_samples=max_samples,
        random_state=42
    )
    predictions = iso_forest.fit_predict(X)
    anomaly_scores = iso_forest.score_samples(X)
    
    # Analyze results
    n_anomalies = list(predictions).count(-1)
    n_normal = list(predictions).count(1)
    
    # Get top anomalies
    anomaly_indices = np.where(predictions == -1)[0]
    anomaly_scores_for_anomalies = anomaly_scores[anomaly_indices]
    top_anomaly_indices = anomaly_indices[np.argsort(anomaly_scores_for_anomalies)[:20]]
    
    results = {
        'summary': {
            'algorithm': 'Isolation Forest',
            'total_samples': len(predictions),
            'n_anomalies': int(n_anomalies),
            'n_normal': int(n_normal),
            'anomaly_percentage': round(n_anomalies / len(predictions) * 100, 2),
            'parameters': {
                'contamination': contamination,
                'n_estimators': n_estimators,
                'max_samples': max_samples
            },
            'features_used': feature_columns
        },
        'top_anomalies': {
            'indices': top_anomaly_indices.tolist(),
            'scores': anomaly_scores[top_anomaly_indices].tolist()
        },
        'predictions': predictions.tolist()[:100],
        'anomaly_scores_stats': {
            'min': float(anomaly_scores.min()),
            'max': float(anomaly_scores.max()),
            'mean': float(anomaly_scores.mean()),
            'std': float(anomaly_scores.std())
        }
    }
    
    if save_results:
        result_id = generate_id("isolation_forest", f"cont{contamination}")
        save_ml_results(result_id, "isolation_forest", results, data_file)
        results['result_id'] = result_id
        
        model_path = save_model({'model': iso_forest, 'scaler': scaler, 'predictions': predictions}, 
                               result_id, {
            'algorithm': 'Isolation Forest',
            'feature_columns': feature_columns,
            'contamination': contamination
        })
        results['model_saved'] = model_path
    
    return json.dumps(results, indent=2)


@mcp.tool()
def random_forest_classification(
    data_file: str = None,
    feature_columns: List[str] = None,
    target_column: str = None,
    n_estimators: int = 100,
    max_depth: Optional[int] = None,
    test_size: float = 0.2,
    save_results: bool = True
) -> str:
    """
    Train Random Forest classifier for supervised learning.
    Ensemble of decision trees for robust classification.
    
    Args:
        data_file: Path to data file (optional)
        feature_columns: Feature columns (auto-detects if None)
        target_column: Target/label column (required)
        n_estimators: Number of trees (default: 100)
        max_depth: Maximum tree depth (default: None)
        test_size: Test set proportion (default: 0.2)
        save_results: Save results (default: True)
    
    Returns:
        JSON with classification results
    """
    df = load_data(data_file)
    
    if not target_column or target_column not in df.columns:
        return json.dumps({"error": "target_column is required and must exist in data"})
    
    if not feature_columns:
        feature_columns = auto_detect_features(df, exclude_columns=[target_column])
    
    if not feature_columns:
        return json.dumps({"error": "No suitable feature columns found"})
    
    # Prepare features and target
    X, scaler = prepare_features(df, feature_columns, scale=True)
    
    # Encode target if categorical
    le = LabelEncoder()
    y = le.fit_transform(df[target_column])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    
    # Train Random Forest
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    
    # Predictions
    y_pred = rf.predict(X_test)
    y_pred_proba = rf.predict_proba(X_test)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    # Feature importance
    feature_importance = sorted(
        zip(feature_columns, rf.feature_importances_),
        key=lambda x: x[1],
        reverse=True
    )[:20]
    
    results = {
        'summary': {
            'algorithm': 'Random Forest Classifier',
            'n_samples': len(df),
            'n_train': len(X_train),
            'n_test': len(X_test),
            'n_features': len(feature_columns),
            'n_classes': len(le.classes_),
            'class_names': le.classes_.tolist(),
            'parameters': {
                'n_estimators': n_estimators,
                'max_depth': max_depth,
                'test_size': test_size
            }
        },
        'metrics': {
            'accuracy': round(float(accuracy), 4),
            'precision': round(float(precision_score(y_test, y_pred, average='weighted', zero_division=0)), 4),
            'recall': round(float(recall_score(y_test, y_pred, average='weighted', zero_division=0)), 4),
            'f1_score': round(float(f1_score(y_test, y_pred, average='weighted', zero_division=0)), 4)
        },
        'feature_importance': [{'feature': f, 'importance': round(float(imp), 4)} 
                               for f, imp in feature_importance],
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
    }
    
    # Cross-validation
    cv_scores = cross_val_score(rf, X, y, cv=5)
    results['cross_validation'] = {
        'scores': cv_scores.tolist(),
        'mean': round(float(cv_scores.mean()), 4),
        'std': round(float(cv_scores.std()), 4)
    }
    
    if save_results:
        result_id = generate_id("rf_clf", target_column)
        save_ml_results(result_id, "random_forest_classifier", results, data_file)
        results['result_id'] = result_id
        
        model_path = save_model({
            'model': rf,
            'scaler': scaler,
            'label_encoder': le,
            'feature_columns': feature_columns
        }, result_id, {
            'algorithm': 'Random Forest Classifier',
            'target_column': target_column,
            'feature_columns': feature_columns
        })
        results['model_saved'] = model_path
    
    return json.dumps(results, indent=2)


@mcp.tool()
def pca_dimensionality_reduction(
    data_file: str = None,
    feature_columns: List[str] = None,
    n_components: Union[int, float] = 2,
    save_results: bool = True
) -> str:
    """
    Perform PCA (Principal Component Analysis) for dimensionality reduction.
    Reduce feature space while preserving variance.
    
    Args:
        data_file: Path to data file (optional)
        feature_columns: Feature columns (auto-detects if None)
        n_components: Number of components or variance to preserve (default: 2)
        save_results: Save results (default: True)
    
    Returns:
        JSON with PCA results
    """
    df = load_data(data_file)
    
    if not feature_columns:
        feature_columns = auto_detect_features(df)
    
    if not feature_columns:
        return json.dumps({"error": "No suitable feature columns found"})
    
    X, scaler = prepare_features(df, feature_columns, scale=True)
    
    # Run PCA
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X)
    
    # Analyze results
    explained_variance_ratio = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance_ratio)
    
    results = {
        'summary': {
            'algorithm': 'PCA',
            'original_features': len(feature_columns),
            'n_components': pca.n_components_,
            'total_variance_explained': round(float(sum(explained_variance_ratio)), 4),
            'parameters': {
                'n_components': n_components
            }
        },
        'variance_explained': {
            'per_component': explained_variance_ratio.tolist(),
            'cumulative': cumulative_variance.tolist()
        },
        'principal_components': X_pca[:100].tolist(),  # First 100 samples
        'component_shapes': X_pca.shape
    }
    
    if save_results:
        result_id = generate_id("pca", f"comp{n_components}")
        save_ml_results(result_id, "pca", results, data_file)
        results['result_id'] = result_id
        
        model_path = save_model({
            'model': pca,
            'scaler': scaler,
            'transformed_data': X_pca
        }, result_id, {
            'algorithm': 'PCA',
            'feature_columns': feature_columns,
            'n_components': n_components
        })
        results['model_saved'] = model_path
    
    return json.dumps(results, indent=2)


@mcp.tool()
def list_saved_models() -> str:
    """
    List all saved ML models and their metadata.
    
    Returns:
        JSON with list of saved models
    """
    try:
        model_files = [f for f in os.listdir(MODEL_STORAGE_PATH) if f.endswith('.pkl')]
        
        models = []
        for model_file in model_files:
            model_id = model_file.replace('.pkl', '')
            try:
                _, metadata = load_model(model_id)
                models.append({
                    'model_id': model_id,
                    'metadata': metadata
                })
            except:
                pass
        
        return json.dumps({
            'total_models': len(models),
            'models': sorted(models, key=lambda x: x.get('metadata', {}).get('algorithm', ''))
        }, indent=2)
    except Exception as e:
        return json.dumps({'error': str(e)})


@mcp.tool()
def retrieve_ml_results(
    result_id: str = None
) -> str:
    """
    Retrieve previously saved ML results.
    
    Args:
        result_id: Specific result ID (if None, returns list of all results)
    
    Returns:
        JSON with ML results
    """
    try:
        if not os.path.exists(ML_RESULTS_PATH):
            return json.dumps({"message": "No saved ML results found"})
        
        with open(ML_RESULTS_PATH, 'r') as f:
            all_results = json.load(f)
        
        if result_id:
            return json.dumps(all_results.get(result_id, {"error": "Result ID not found"}), indent=2)
        else:
            summary = []
            for rid, data in all_results.items():
                summary.append({
                    'result_id': rid,
                    'algorithm': data.get('algorithm'),
                    'timestamp': data.get('timestamp'),
                    'data_file': data.get('data_file')
                })
            return json.dumps({
                'total_results': len(summary),
                'results': sorted(summary, key=lambda x: x.get('timestamp', ''), reverse=True)
            }, indent=2)
    except Exception as e:
        return json.dumps({'error': str(e)})


@mcp.tool()
def svm_classification(
    data_file: str = None,
    feature_columns: List[str] = None,
    target_column: str = None,
    kernel: str = 'rbf',
    C: float = 1.0,
    test_size: float = 0.2,
    save_results: bool = True
) -> str:
    """
    Train Support Vector Machine (SVM) classifier.
    Powerful for both linear and non-linear classification.
    
    Args:
        data_file: Path to data file (optional)
        feature_columns: Feature columns (auto-detects if None)
        target_column: Target/label column (required)
        kernel: Kernel type ('linear', 'poly', 'rbf', 'sigmoid') (default: 'rbf')
        C: Regularization parameter (default: 1.0)
        test_size: Test set proportion (default: 0.2)
        save_results: Save results (default: True)
    
    Returns:
        JSON with classification results
    """
    df = load_data(data_file)
    
    if not target_column or target_column not in df.columns:
        return json.dumps({"error": "target_column is required"})
    
    if not feature_columns:
        feature_columns = auto_detect_features(df, exclude_columns=[target_column])
    
    if not feature_columns:
        return json.dumps({"error": "No suitable features found"})
    
    X, scaler = prepare_features(df, feature_columns, scale=True)
    le = LabelEncoder()
    y = le.fit_transform(df[target_column])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    
    svm = SVC(kernel=kernel, C=C, probability=True, random_state=42)
    svm.fit(X_train, y_train)
    
    y_pred = svm.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    results = {
        'summary': {
            'algorithm': 'SVM Classifier',
            'n_samples': len(df),
            'n_train': len(X_train),
            'n_test': len(X_test),
            'n_features': len(feature_columns),
            'n_classes': len(le.classes_),
            'class_names': le.classes_.tolist(),
            'parameters': {
                'kernel': kernel,
                'C': C,
                'test_size': test_size
            }
        },
        'metrics': {
            'accuracy': round(float(accuracy), 4),
            'precision': round(float(precision_score(y_test, y_pred, average='weighted', zero_division=0)), 4),
            'recall': round(float(recall_score(y_test, y_pred, average='weighted', zero_division=0)), 4),
            'f1_score': round(float(f1_score(y_test, y_pred, average='weighted', zero_division=0)), 4)
        },
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'support_vectors': int(svm.n_support_.sum())
    }
    
    if save_results:
        result_id = generate_id("svm_clf", target_column)
        save_ml_results(result_id, "svm_classifier", results, data_file)
        results['result_id'] = result_id
        
        model_path = save_model({
            'model': svm, 'scaler': scaler, 'label_encoder': le,
            'feature_columns': feature_columns
        }, result_id, {
            'algorithm': 'SVM Classifier',
            'target_column': target_column,
            'kernel': kernel
        })
        results['model_saved'] = model_path
    
    return json.dumps(results, indent=2)


@mcp.tool()
def logistic_regression_classification(
    data_file: str = None,
    feature_columns: List[str] = None,
    target_column: str = None,
    C: float = 1.0,
    max_iter: int = 100,
    test_size: float = 0.2,
    save_results: bool = True
) -> str:
    """
    Train Logistic Regression classifier.
    Linear model for binary and multiclass classification.
    
    Args:
        data_file: Path to data file (optional)
        feature_columns: Feature columns (auto-detects if None)
        target_column: Target/label column (required)
        C: Inverse of regularization strength (default: 1.0)
        max_iter: Maximum iterations (default: 100)
        test_size: Test set proportion (default: 0.2)
        save_results: Save results (default: True)
    
    Returns:
        JSON with classification results
    """
    df = load_data(data_file)
    
    if not target_column or target_column not in df.columns:
        return json.dumps({"error": "target_column is required"})
    
    if not feature_columns:
        feature_columns = auto_detect_features(df, exclude_columns=[target_column])
    
    if not feature_columns:
        return json.dumps({"error": "No suitable features found"})
    
    X, scaler = prepare_features(df, feature_columns, scale=True)
    le = LabelEncoder()
    y = le.fit_transform(df[target_column])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    
    lr = LogisticRegression(C=C, max_iter=max_iter, random_state=42)
    lr.fit(X_train, y_train)
    
    y_pred = lr.predict(X_test)
    
    results = {
        'summary': {
            'algorithm': 'Logistic Regression',
            'n_samples': len(df),
            'n_train': len(X_train),
            'n_test': len(X_test),
            'n_features': len(feature_columns),
            'n_classes': len(le.classes_),
            'class_names': le.classes_.tolist(),
            'parameters': {
                'C': C,
                'max_iter': max_iter
            }
        },
        'metrics': {
            'accuracy': round(float(accuracy_score(y_test, y_pred)), 4),
            'precision': round(float(precision_score(y_test, y_pred, average='weighted', zero_division=0)), 4),
            'recall': round(float(recall_score(y_test, y_pred, average='weighted', zero_division=0)), 4),
            'f1_score': round(float(f1_score(y_test, y_pred, average='weighted', zero_division=0)), 4)
        },
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'coefficients': lr.coef_.tolist() if len(lr.coef_) <= 10 else lr.coef_[:10].tolist()
    }
    
    if save_results:
        result_id = generate_id("lr_clf", target_column)
        save_ml_results(result_id, "logistic_regression", results, data_file)
        results['result_id'] = result_id
        
        model_path = save_model({
            'model': lr, 'scaler': scaler, 'label_encoder': le,
            'feature_columns': feature_columns
        }, result_id, {
            'algorithm': 'Logistic Regression',
            'target_column': target_column
        })
        results['model_saved'] = model_path
    
    return json.dumps(results, indent=2)


@mcp.tool()
def hierarchical_clustering(
    data_file: str = None,
    feature_columns: List[str] = None,
    n_clusters: int = 3,
    linkage: str = 'ward',
    save_results: bool = True
) -> str:
    """
    Perform Hierarchical/Agglomerative clustering.
    Builds a hierarchy of clusters using bottom-up approach.
    
    Args:
        data_file: Path to data file (optional)
        feature_columns: Feature columns (auto-detects if None)
        n_clusters: Number of clusters (default: 3)
        linkage: Linkage criterion ('ward', 'complete', 'average', 'single') (default: 'ward')
        save_results: Save results (default: True)
    
    Returns:
        JSON with clustering results
    """
    df = load_data(data_file)
    
    if not feature_columns:
        feature_columns = auto_detect_features(df)
    
    if not feature_columns:
        return json.dumps({"error": "No suitable features found"})
    
    X, scaler = prepare_features(df, feature_columns, scale=True)
    
    hierarchical = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = hierarchical.fit_predict(X)
    
    cluster_info = []
    for i in range(n_clusters):
        cluster_size = list(labels).count(i)
        cluster_info.append({
            'cluster': int(i),
            'size': int(cluster_size),
            'percentage': round(cluster_size / len(labels) * 100, 2)
        })
    
    silhouette = silhouette_score(X, labels)
    davies_bouldin = davies_bouldin_score(X, labels)
    
    results = {
        'summary': {
            'algorithm': 'Hierarchical Clustering',
            'total_samples': len(labels),
            'n_clusters': n_clusters,
            'parameters': {
                'n_clusters': n_clusters,
                'linkage': linkage
            },
            'features_used': feature_columns
        },
        'cluster_distribution': cluster_info,
        'metrics': {
            'silhouette_score': round(float(silhouette), 4),
            'davies_bouldin_index': round(float(davies_bouldin), 4)
        },
        'cluster_labels': labels.tolist()[:100]
    }
    
    if save_results:
        result_id = generate_id("hierarchical", f"k{n_clusters}")
        save_ml_results(result_id, "hierarchical_clustering", results, data_file)
        results['result_id'] = result_id
        
        model_path = save_model({
            'model': hierarchical, 'scaler': scaler, 'labels': labels
        }, result_id, {
            'algorithm': 'Hierarchical Clustering',
            'feature_columns': feature_columns,
            'n_clusters': n_clusters
        })
        results['model_saved'] = model_path
    
    return json.dumps(results, indent=2)


@mcp.tool()
def one_class_svm_anomaly_detection(
    data_file: str = None,
    feature_columns: List[str] = None,
    nu: float = 0.1,
    kernel: str = 'rbf',
    gamma: str = 'auto',
    save_results: bool = True
) -> str:
    """
    Detect anomalies using One-Class SVM.
    Learns decision boundary around normal data to identify outliers.
    
    Args:
        data_file: Path to data file (optional)
        feature_columns: Feature columns (auto-detects if None)
        nu: Upper bound on fraction of outliers (default: 0.1)
        kernel: Kernel type ('linear', 'poly', 'rbf', 'sigmoid') (default: 'rbf')
        gamma: Kernel coefficient (default: 'auto')
        save_results: Save results (default: True)
    
    Returns:
        JSON with anomaly detection results
    """
    df = load_data(data_file)
    
    if not feature_columns:
        feature_columns = auto_detect_features(df)
    
    if not feature_columns:
        return json.dumps({"error": "No suitable features found"})
    
    X, scaler = prepare_features(df, feature_columns, scale=True)
    
    ocsvm = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)
    predictions = ocsvm.fit_predict(X)
    decision_scores = ocsvm.decision_function(X)
    
    n_anomalies = list(predictions).count(-1)
    n_normal = list(predictions).count(1)
    
    anomaly_indices = np.where(predictions == -1)[0]
    top_anomaly_indices = anomaly_indices[np.argsort(decision_scores[anomaly_indices])[:20]]
    
    results = {
        'summary': {
            'algorithm': 'One-Class SVM',
            'total_samples': len(predictions),
            'n_anomalies': int(n_anomalies),
            'n_normal': int(n_normal),
            'anomaly_percentage': round(n_anomalies / len(predictions) * 100, 2),
            'parameters': {
                'nu': nu,
                'kernel': kernel,
                'gamma': gamma
            },
            'features_used': feature_columns
        },
        'top_anomalies': {
            'indices': top_anomaly_indices.tolist(),
            'scores': decision_scores[top_anomaly_indices].tolist()
        },
        'predictions': predictions.tolist()[:100]
    }
    
    if save_results:
        result_id = generate_id("ocsvm", f"nu{nu}")
        save_ml_results(result_id, "one_class_svm", results, data_file)
        results['result_id'] = result_id
        
        model_path = save_model({
            'model': ocsvm, 'scaler': scaler, 'predictions': predictions
        }, result_id, {
            'algorithm': 'One-Class SVM',
            'feature_columns': feature_columns
        })
        results['model_saved'] = model_path
    
    return json.dumps(results, indent=2)


@mcp.tool()
def local_outlier_factor_detection(
    data_file: str = None,
    feature_columns: List[str] = None,
    n_neighbors: int = 20,
    contamination: float = 0.1,
    save_results: bool = True
) -> str:
    """
    Detect anomalies using Local Outlier Factor (LOF).
    Identifies outliers based on local density deviation.
    
    Args:
        data_file: Path to data file (optional)
        feature_columns: Feature columns (auto-detects if None)
        n_neighbors: Number of neighbors for density estimation (default: 20)
        contamination: Expected proportion of outliers (default: 0.1)
        save_results: Save results (default: True)
    
    Returns:
        JSON with anomaly detection results
    """
    df = load_data(data_file)
    
    if not feature_columns:
        feature_columns = auto_detect_features(df)
    
    if not feature_columns:
        return json.dumps({"error": "No suitable features found"})
    
    X, scaler = prepare_features(df, feature_columns, scale=True)
    
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
    predictions = lof.fit_predict(X)
    negative_outlier_factor = lof.negative_outlier_factor_
    
    n_anomalies = list(predictions).count(-1)
    n_normal = list(predictions).count(1)
    
    anomaly_indices = np.where(predictions == -1)[0]
    top_anomaly_indices = anomaly_indices[np.argsort(negative_outlier_factor[anomaly_indices])[:20]]
    
    results = {
        'summary': {
            'algorithm': 'Local Outlier Factor',
            'total_samples': len(predictions),
            'n_anomalies': int(n_anomalies),
            'n_normal': int(n_normal),
            'anomaly_percentage': round(n_anomalies / len(predictions) * 100, 2),
            'parameters': {
                'n_neighbors': n_neighbors,
                'contamination': contamination
            },
            'features_used': feature_columns
        },
        'top_anomalies': {
            'indices': top_anomaly_indices.tolist(),
            'outlier_factors': negative_outlier_factor[top_anomaly_indices].tolist()
        },
        'predictions': predictions.tolist()[:100]
    }
    
    if save_results:
        result_id = generate_id("lof", f"n{n_neighbors}")
        save_ml_results(result_id, "local_outlier_factor", results, data_file)
        results['result_id'] = result_id
        results['note'] = "LOF does not support predict on new data - use for batch analysis only"
    
    return json.dumps(results, indent=2)


@mcp.tool()
def gradient_boosting_classification(
    data_file: str = None,
    feature_columns: List[str] = None,
    target_column: str = None,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 3,
    test_size: float = 0.2,
    save_results: bool = True
) -> str:
    """
    Train Gradient Boosting classifier.
    Sequential ensemble method building trees to correct previous errors.
    
    Args:
        data_file: Path to data file (optional)
        feature_columns: Feature columns (auto-detects if None)
        target_column: Target/label column (required)
        n_estimators: Number of boosting stages (default: 100)
        learning_rate: Learning rate (default: 0.1)
        max_depth: Maximum tree depth (default: 3)
        test_size: Test set proportion (default: 0.2)
        save_results: Save results (default: True)
    
    Returns:
        JSON with classification results
    """
    df = load_data(data_file)
    
    if not target_column or target_column not in df.columns:
        return json.dumps({"error": "target_column is required"})
    
    if not feature_columns:
        feature_columns = auto_detect_features(df, exclude_columns=[target_column])
    
    if not feature_columns:
        return json.dumps({"error": "No suitable features found"})
    
    X, scaler = prepare_features(df, feature_columns, scale=True)
    le = LabelEncoder()
    y = le.fit_transform(df[target_column])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    
    gb = GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=42
    )
    gb.fit(X_train, y_train)
    
    y_pred = gb.predict(X_test)
    
    feature_importance = sorted(
        zip(feature_columns, gb.feature_importances_),
        key=lambda x: x[1],
        reverse=True
    )[:20]
    
    results = {
        'summary': {
            'algorithm': 'Gradient Boosting Classifier',
            'n_samples': len(df),
            'n_train': len(X_train),
            'n_test': len(X_test),
            'n_features': len(feature_columns),
            'n_classes': len(le.classes_),
            'class_names': le.classes_.tolist(),
            'parameters': {
                'n_estimators': n_estimators,
                'learning_rate': learning_rate,
                'max_depth': max_depth
            }
        },
        'metrics': {
            'accuracy': round(float(accuracy_score(y_test, y_pred)), 4),
            'precision': round(float(precision_score(y_test, y_pred, average='weighted', zero_division=0)), 4),
            'recall': round(float(recall_score(y_test, y_pred, average='weighted', zero_division=0)), 4),
            'f1_score': round(float(f1_score(y_test, y_pred, average='weighted', zero_division=0)), 4)
        },
        'feature_importance': [{'feature': f, 'importance': round(float(imp), 4)} 
                               for f, imp in feature_importance],
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
    }
    
    if save_results:
        result_id = generate_id("gb_clf", target_column)
        save_ml_results(result_id, "gradient_boosting", results, data_file)
        results['result_id'] = result_id
        
        model_path = save_model({
            'model': gb, 'scaler': scaler, 'label_encoder': le,
            'feature_columns': feature_columns
        }, result_id, {
            'algorithm': 'Gradient Boosting',
            'target_column': target_column
        })
        results['model_saved'] = model_path
    
    return json.dumps(results, indent=2)


if __name__ == "__main__":
    mcp.settings.host = "0.0.0.0"
    mcp.settings.port = 8003
    mcp.run(transport="streamable-http")

