from mcp.server.fastmcp import FastMCP
import pandas as pd
import numpy as np
import re
import html
import json
import os
from datetime import datetime, timedelta
from typing import List, Union, Optional, Dict, Any
from collections import Counter, defaultdict
from dotenv import load_dotenv
import hashlib

# Load environment variables
load_dotenv()

mcp = FastMCP("SIEM Log Analysis Agent")

# Get secure paths from environment
DEFAULT_LOG_PATH = os.getenv("DEFAULT_LOG_PATH", "dataset/siem_data.csv")
ANALYSIS_STORAGE_PATH = os.getenv("ANALYSIS_STORAGE_PATH", "dataset/.analysis_results.json")
ALLOWED_LOG_DIRECTORY = os.getenv("ALLOWED_LOG_DIRECTORY", "dataset/")

# Global cache for loaded data - keyed by file path
_data_cache = {}
_analysis_cache = {}


def validate_log_path(file_path: str) -> str:
    """Validate that log file path is within allowed directory for security"""
    if not file_path:
        return DEFAULT_LOG_PATH
    
    # Resolve to absolute path
    abs_path = os.path.abspath(file_path)
    allowed_dir = os.path.abspath(ALLOWED_LOG_DIRECTORY)
    
    # Security check: ensure file is within allowed directory
    if not abs_path.startswith(allowed_dir):
        raise ValueError(f"Access denied: File must be within {ALLOWED_LOG_DIRECTORY}")
    
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Log file not found: {abs_path}")
    
    return abs_path


def load_log_data(file_path: str = None) -> pd.DataFrame:
    """Load log data from CSV with caching and auto-detection"""
    global _data_cache
    
    validated_path = validate_log_path(file_path)
    
    if validated_path not in _data_cache:
        try:
            # Try to load with pandas auto-detection
            _data_cache[validated_path] = pd.read_csv(validated_path, low_memory=False)
        except Exception as e:
            raise Exception(f"Failed to load log file: {str(e)}")
    
    return _data_cache[validated_path]


def get_column_type(df: pd.DataFrame, col_name: str) -> str:
    """Intelligently detect column purpose based on name and content"""
    col_lower = col_name.lower()
    
    # IP address columns
    if any(x in col_lower for x in ['ip', 'addr', 'host']):
        if any(x in col_lower for x in ['src', 'source', 'origin']):
            return 'source_ip'
        elif any(x in col_lower for x in ['dst', 'dest', 'destination', 'target']):
            return 'destination_ip'
        return 'ip_address'
    
    # Action/Event type columns
    if any(x in col_lower for x in ['action', 'event', 'status', 'result', 'disposition']):
        return 'action'
    
    # User columns
    if any(x in col_lower for x in ['user', 'account', 'username']):
        if any(x in col_lower for x in ['src', 'source']):
            return 'source_user'
        elif any(x in col_lower for x in ['dst', 'dest', 'destination']):
            return 'destination_user'
        return 'user'
    
    # Category/Classification columns
    if any(x in col_lower for x in ['category', 'class', 'type', 'severity', 'priority']):
        return 'category'
    
    # Protocol columns
    if 'protocol' in col_lower or col_lower in ['proto', 'protocol_type']:
        return 'protocol'
    
    # Port columns
    if 'port' in col_lower:
        if any(x in col_lower for x in ['src', 'source']):
            return 'source_port'
        elif any(x in col_lower for x in ['dst', 'dest', 'destination']):
            return 'destination_port'
        return 'port'
    
    # Byte/Size columns
    if any(x in col_lower for x in ['byte', 'size', 'length', 'data']):
        return 'bytes'
    
    # Packet columns
    if 'packet' in col_lower or col_lower == 'pkts':
        return 'packets'
    
    # Application columns
    if any(x in col_lower for x in ['app', 'application', 'service', 'program']):
        return 'application'
    
    # Timestamp columns
    if any(x in col_lower for x in ['time', 'date', 'timestamp', 'when']):
        return 'timestamp'
    
    # Zone columns
    if 'zone' in col_lower:
        if any(x in col_lower for x in ['src', 'source']):
            return 'source_zone'
        elif any(x in col_lower for x in ['dst', 'dest', 'destination']):
            return 'destination_zone'
        return 'zone'
    
    return 'other'


def analyze_schema(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze the schema of the log file"""
    schema = {
        'total_columns': len(df.columns),
        'total_rows': len(df),
        'columns': []
    }
    
    column_map = {}
    
    for col in df.columns:
        col_info = {
            'name': col,
            'detected_type': get_column_type(df, col),
            'dtype': str(df[col].dtype),
            'null_count': int(df[col].isnull().sum()),
            'unique_values': int(df[col].nunique()),
            'sample_values': df[col].dropna().head(5).tolist()
        }
        schema['columns'].append(col_info)
        
        # Build column mapping
        detected_type = col_info['detected_type']
        if detected_type not in column_map:
            column_map[detected_type] = []
        column_map[detected_type].append(col)
    
    schema['column_mapping'] = column_map
    return schema


def find_columns_by_type(df: pd.DataFrame, column_type: str) -> List[str]:
    """Find all columns matching a specific type"""
    matching_columns = []
    for col in df.columns:
        if get_column_type(df, col) == column_type:
            matching_columns.append(col)
    return matching_columns


@mcp.tool()
def discover_log_schema(
    log_file_path: str = None
) -> str:
    """
    Discover and analyze the schema of any log file.
    Use this first to understand the structure of a log file before running other analyses.
    
    Args:
        log_file_path: Path to the log file (relative to dataset/ directory). If None, uses default.
    
    Returns:
        JSON string with schema information including columns, types, and sample data
    """
    df = load_log_data(log_file_path)
    schema = analyze_schema(df)
    
    return json.dumps(schema, indent=2)


@mcp.tool()
def list_available_logs() -> str:
    """
    List all available log files in the dataset directory.
    
    Returns:
        JSON string with list of available log files
    """
    try:
        allowed_dir = os.path.abspath(ALLOWED_LOG_DIRECTORY)
        log_files = []
        
        for root, dirs, files in os.walk(allowed_dir):
            for file in files:
                if file.endswith(('.csv', '.log', '.json', '.txt')):
                    rel_path = os.path.relpath(os.path.join(root, file), allowed_dir)
                    full_path = os.path.join(root, file)
                    size = os.path.getsize(full_path)
                    modified = datetime.fromtimestamp(os.path.getmtime(full_path)).isoformat()
                    
                    log_files.append({
                        'filename': file,
                        'relative_path': rel_path,
                        'size_bytes': size,
                        'last_modified': modified
                    })
        
        return json.dumps({
            'total_files': len(log_files),
            'directory': ALLOWED_LOG_DIRECTORY,
            'files': sorted(log_files, key=lambda x: x['last_modified'], reverse=True)
        }, indent=2)
    except Exception as e:
        return json.dumps({'error': str(e)})


def save_analysis(analysis_id: str, analysis_type: str, results: Dict[str, Any], log_file: str = None) -> None:
    """Save analysis results to secure storage"""
    try:
        # Load existing analyses
        if os.path.exists(ANALYSIS_STORAGE_PATH):
            with open(ANALYSIS_STORAGE_PATH, 'r') as f:
                all_analyses = json.load(f)
        else:
            all_analyses = {}
        
        # Add new analysis
        all_analyses[analysis_id] = {
            "type": analysis_type,
            "timestamp": datetime.now().isoformat(),
            "log_file": log_file,
            "results": results
        }
        
        # Save back to file
        with open(ANALYSIS_STORAGE_PATH, 'w') as f:
            json.dump(all_analyses, f, indent=2)
        
        # Update cache
        _analysis_cache[analysis_id] = all_analyses[analysis_id]
    except Exception as e:
        raise Exception(f"Failed to save analysis: {str(e)}")


def load_analysis(analysis_id: str = None) -> Dict[str, Any]:
    """Load saved analysis results"""
    try:
        if not os.path.exists(ANALYSIS_STORAGE_PATH):
            return {}
        
        with open(ANALYSIS_STORAGE_PATH, 'r') as f:
            all_analyses = json.load(f)
        
        if analysis_id:
            return all_analyses.get(analysis_id, {})
        return all_analyses
    except Exception as e:
        raise Exception(f"Failed to load analysis: {str(e)}")


def generate_analysis_id(analysis_type: str, params: str = "") -> str:
    """Generate unique analysis ID"""
    timestamp = datetime.now().isoformat()
    hash_input = f"{analysis_type}_{params}_{timestamp}"
    return hashlib.md5(hash_input.encode()).hexdigest()[:12]


@mcp.tool()
def threat_detection_analysis(
    log_file_path: str = None,
    min_events: int = 5,
    alert_keywords: List[str] = None,
    save_results: bool = True
) -> str:
    """
    Detect potential security threats based on patterns and frequency in any log file.
    Automatically detects source IPs, actions, and threat indicators.
    
    Args:
        log_file_path: Path to log file (if None, uses default)
        min_events: Minimum number of suspicious events to flag as threat (default: 5)
        alert_keywords: Keywords indicating threats (default: ['alert', 'deny', 'drop', 'block', 'reject', 'fail'])
        save_results: Whether to save results (default: True)
    
    Returns:
        JSON string with threat analysis results
    """
    df = load_log_data(log_file_path)
    
    if alert_keywords is None:
        alert_keywords = ['alert', 'deny', 'drop', 'block', 'reject', 'fail', 'error', 'attack']
    
    # Find action and IP columns dynamically
    action_cols = find_columns_by_type(df, 'action')
    source_ip_cols = find_columns_by_type(df, 'source_ip')
    dest_ip_cols = find_columns_by_type(df, 'destination_ip')
    category_cols = find_columns_by_type(df, 'category')
    
    if not action_cols:
        return json.dumps({"error": "No action/event column found in log file. Cannot perform threat detection."})
    
    action_col = action_cols[0]
    
    # Filter suspicious events
    suspicious_events = df[df[action_col].astype(str).str.lower().str.contains('|'.join(alert_keywords), case=False, na=False)].copy()
    
    results = {
        "summary": {
            "total_events": len(df),
            "suspicious_events": len(suspicious_events),
            "log_file": log_file_path or "default",
            "action_column_used": action_col
        },
        "threat_sources": [],
        "threat_targets": [],
        "top_threat_types": {}
    }
    
    # Analyze by source IP if available
    if source_ip_cols and len(suspicious_events) > 0:
        source_ip_col = source_ip_cols[0]
        threat_sources = suspicious_events.groupby(source_ip_col).size().reset_index(name='event_count')
        threat_sources = threat_sources[threat_sources['event_count'] >= min_events]
        threat_sources = threat_sources.sort_values('event_count', ascending=False)
        results["threat_sources"] = threat_sources.head(20).to_dict('records')
        results["summary"]["unique_threat_sources"] = len(threat_sources)
    
    # Analyze by destination IP if available
    if dest_ip_cols and len(suspicious_events) > 0:
        dest_ip_col = dest_ip_cols[0]
        threat_targets = suspicious_events.groupby(dest_ip_col).size().reset_index(name='event_count')
        threat_targets = threat_targets[threat_targets['event_count'] >= min_events]
        threat_targets = threat_targets.sort_values('event_count', ascending=False)
        results["threat_targets"] = threat_targets.head(20).to_dict('records')
        results["summary"]["unique_threat_targets"] = len(threat_targets)
    
    # Analyze threat types/categories
    if len(suspicious_events) > 0:
        results["top_threat_types"] = suspicious_events[action_col].value_counts().head(10).to_dict()
        
        if category_cols:
            results["top_threat_categories"] = suspicious_events[category_cols[0]].value_counts().head(10).to_dict()
    
    if save_results:
        analysis_id = generate_analysis_id("threat_detection", f"events_{min_events}")
        save_analysis(analysis_id, "threat_detection", results, log_file_path)
        results["analysis_id"] = analysis_id
    
    return json.dumps(results, indent=2)


@mcp.tool()
def aggregate_by_field(
    log_file_path: str = None,
    group_by_column: str = None,
    metric_column: str = None,
    top_n: int = 20,
    save_results: bool = True
) -> str:
    """
    Aggregate and analyze log data by any field (IPs, users, applications, etc.).
    If columns not specified, automatically detects appropriate fields.
    
    Args:
        log_file_path: Path to log file (if None, uses default)
        group_by_column: Column name to group by (auto-detects if None)
        metric_column: Column to aggregate (auto-detects numeric columns if None)
        top_n: Number of top results to return (default: 20)
        save_results: Whether to save results (default: True)
    
    Returns:
        JSON string with aggregated analysis
    """
    df = load_log_data(log_file_path)
    
    # Auto-detect group_by column if not specified
    if not group_by_column:
        # Prefer source IP, then any IP, then first categorical column
        source_ips = find_columns_by_type(df, 'source_ip')
        if source_ips:
            group_by_column = source_ips[0]
        else:
            ip_cols = [col for col in df.columns if 'ip' in col.lower() or 'addr' in col.lower()]
            if ip_cols:
                group_by_column = ip_cols[0]
            else:
                # Find first categorical column with reasonable cardinality
                for col in df.columns:
                    if df[col].nunique() < len(df) * 0.5 and df[col].nunique() > 1:
                        group_by_column = col
                        break
    
    if not group_by_column or group_by_column not in df.columns:
        return json.dumps({"error": "Could not determine appropriate column to group by"})
    
    # Auto-detect metric column if not specified
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if metric_column and metric_column in df.columns:
        df[metric_column] = pd.to_numeric(df[metric_column], errors='coerce').fillna(0)
    elif numeric_cols:
        metric_column = numeric_cols[0]
    else:
        # No numeric column, just count occurrences
        metric_column = None
    
    # Perform aggregation
    if metric_column:
        aggregated = df.groupby(group_by_column).agg({
            metric_column: ['sum', 'mean', 'count']
        }).reset_index()
        aggregated.columns = [group_by_column, f'{metric_column}_Total', f'{metric_column}_Average', 'Event_Count']
        aggregated = aggregated.sort_values(f'{metric_column}_Total', ascending=False).head(top_n)
        total_metric = aggregated[f'{metric_column}_Total'].sum()
        if total_metric > 0:
            aggregated['Percentage'] = (aggregated[f'{metric_column}_Total'] / total_metric * 100).round(2)
    else:
        aggregated = df.groupby(group_by_column).size().reset_index(name='Event_Count')
        aggregated = aggregated.sort_values('Event_Count', ascending=False).head(top_n)
        total_events = aggregated['Event_Count'].sum()
        aggregated['Percentage'] = (aggregated['Event_Count'] / total_events * 100).round(2)
    
    results = {
        "summary": {
            "log_file": log_file_path or "default",
            "group_by_column": group_by_column,
            "metric_column": metric_column or "count",
            "unique_entities": len(df[group_by_column].unique()),
            "top_n": top_n
        },
        "aggregated_data": aggregated.to_dict('records')
    }
    
    if save_results:
        analysis_id = generate_analysis_id("aggregation", f"{group_by_column}_{metric_column or 'count'}")
        save_analysis(analysis_id, "aggregation", results, log_file_path)
        results["analysis_id"] = analysis_id
    
    return json.dumps(results, indent=2)


@mcp.tool()
def correlation_analysis(
    log_file_path: str = None,
    field1: str = None,
    field2: str = None,
    min_occurrences: int = 3,
    save_results: bool = True
) -> str:
    """
    Analyze correlations between any two fields in log data.
    Useful for finding patterns like: which IPs access which applications, which users trigger which events, etc.
    
    Args:
        log_file_path: Path to log file (if None, uses default)
        field1: First field to correlate (auto-detects if None)
        field2: Second field to correlate (auto-detects if None)
        min_occurrences: Minimum occurrences to include (default: 3)
        save_results: Whether to save results (default: True)
    
    Returns:
        JSON string with correlation analysis results
    """
    df = load_log_data(log_file_path)
    
    # Auto-detect fields if not specified
    if not field1:
        source_ips = find_columns_by_type(df, 'source_ip')
        field1 = source_ips[0] if source_ips else df.columns[0]
    
    if not field2:
        # Try to find a different type of field for meaningful correlation
        categories = find_columns_by_type(df, 'category')
        apps = find_columns_by_type(df, 'application')
        actions = find_columns_by_type(df, 'action')
        
        if categories and categories[0] != field1:
            field2 = categories[0]
        elif apps and apps[0] != field1:
            field2 = apps[0]
        elif actions and actions[0] != field1:
            field2 = actions[0]
        else:
            # Find any column different from field1
            for col in df.columns:
                if col != field1 and df[col].nunique() < len(df):
                    field2 = col
                    break
    
    if not field1 or not field2 or field1 not in df.columns or field2 not in df.columns:
        return json.dumps({"error": "Could not determine appropriate fields for correlation"})
    
    # Create correlation matrix
    correlations = df.groupby([field1, field2]).size().reset_index(name='count')
    correlations = correlations[correlations['count'] >= min_occurrences]
    correlations = correlations.sort_values('count', ascending=False)
    
    # Find entities with multiple correlations
    multi_corr = correlations.groupby(field1).agg({
        field2: lambda x: list(x),
        'count': 'sum'
    }).reset_index()
    multi_corr.columns = [field1, f'{field2}_List', 'Total_Count']
    multi_corr['Correlation_Count'] = multi_corr[f'{field2}_List'].apply(len)
    multi_corr = multi_corr[multi_corr['Correlation_Count'] > 1]
    multi_corr = multi_corr.sort_values('Correlation_Count', ascending=False)
    
    results = {
        "summary": {
            "log_file": log_file_path or "default",
            "field1": field1,
            "field2": field2,
            "total_correlations": len(correlations),
            "entities_with_multiple_correlations": len(multi_corr)
        },
        "top_correlations": correlations.head(30).to_dict('records'),
        "multi_correlation_entities": multi_corr.head(20).to_dict('records')
    }
    
    if save_results:
        analysis_id = generate_analysis_id("correlation", f"{field1}_{field2}")
        save_analysis(analysis_id, "correlation", results, log_file_path)
        results["analysis_id"] = analysis_id
    
    return json.dumps(results, indent=2)


@mcp.tool()
def entity_behavior_analysis(
    log_file_path: str = None,
    entity_column: str = None,
    entity_value: str = None,
    top_entities: int = 10,
    save_results: bool = True
) -> str:
    """
    Analyze behavior patterns of specific entities (IPs, users, applications, etc.).
    Provides comprehensive profile of what the entity does in the logs.
    
    Args:
        log_file_path: Path to log file (if None, uses default)
        entity_column: Column containing entity to analyze (auto-detects if None)
        entity_value: Specific entity value to analyze (if None, analyzes top entities)
        top_entities: Number of top entities to profile if entity_value not specified (default: 10)
        save_results: Whether to save results (default: True)
    
    Returns:
        JSON string with entity behavior analysis
    """
    df = load_log_data(log_file_path)
    
    # Auto-detect entity column if not specified
    if not entity_column:
        source_ips = find_columns_by_type(df, 'source_ip')
        entity_column = source_ips[0] if source_ips else df.columns[0]
    
    if entity_column not in df.columns:
        return json.dumps({"error": f"Column '{entity_column}' not found in log file"})
    
    # Determine entities to analyze
    if entity_value:
        entity_data = df[df[entity_column] == entity_value].copy()
        if len(entity_data) == 0:
            return json.dumps({"error": f"No data found for entity '{entity_value}'"})
        entities_to_analyze = [(entity_value, entity_data)]
    else:
        # Analyze top N entities
        top = df[entity_column].value_counts().head(top_entities)
        entities_to_analyze = [(entity, df[df[entity_column] == entity]) for entity in top.index]
    
    entity_profiles = []
    for entity, entity_df in entities_to_analyze:
        profile = {
            "entity": str(entity),
            "entity_column": entity_column,
            "total_events": len(entity_df),
            "field_distributions": {}
        }
        
        # Analyze all categorical fields
        for col in entity_df.columns:
            if entity_df[col].nunique() < 50 and entity_df[col].nunique() > 1:  # Reasonable cardinality
                profile["field_distributions"][col] = entity_df[col].value_counts().head(10).to_dict()
        
        # Analyze numeric fields if present
        numeric_cols = entity_df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            profile["numeric_summary"] = {}
            for col in numeric_cols:
                profile["numeric_summary"][col] = {
                    "total": float(entity_df[col].sum()),
                    "average": float(entity_df[col].mean()),
                    "max": float(entity_df[col].max())
                }
        
        entity_profiles.append(profile)
    
    results = {
        "summary": {
            "log_file": log_file_path or "default",
            "entity_column": entity_column,
            "analyzed_entities": len(entity_profiles),
            "specified_entity": entity_value
        },
        "entity_profiles": entity_profiles
    }
    
    if save_results:
        analysis_id = generate_analysis_id("entity_behavior", f"{entity_column}_{entity_value or 'top'}")
        save_analysis(analysis_id, "entity_behavior", results, log_file_path)
        results["analysis_id"] = analysis_id
    
    return json.dumps(results, indent=2)


@mcp.tool()
def anomaly_detection(
    log_file_path: str = None,
    threshold_percentile: float = 95.0,
    min_occurrences: int = 10,
    save_results: bool = True
) -> str:
    """
    Detect anomalies and outliers in log data based on statistical analysis.
    Finds entities with unusually high activity, failed events, or unusual patterns.
    
    Args:
        log_file_path: Path to log file (if None, uses default)
        threshold_percentile: Percentile threshold for anomaly detection (default: 95.0)
        min_occurrences: Minimum occurrences to consider (default: 10)
        save_results: Whether to save results (default: True)
    
    Returns:
        JSON string with detected anomalies
    """
    df = load_log_data(log_file_path)
    
    anomalies = []
    
    # Find source IP column
    source_ip_cols = find_columns_by_type(df, 'source_ip')
    action_cols = find_columns_by_type(df, 'action')
    
    # Anomaly 1: Entities with high event frequency
    for col in df.columns:
        if df[col].nunique() > 1 and df[col].nunique() < len(df) * 0.5:
            event_counts = df[col].value_counts()
            if len(event_counts) > 5:
                threshold = event_counts.quantile(threshold_percentile / 100)
                high_volume = event_counts[event_counts > threshold]
                if len(high_volume) > 0:
                    anomalies.append({
                        "anomaly_type": "High Volume Entity",
                        "field": col,
                        "threshold": int(threshold),
                        "entities_detected": len(high_volume),
                        "top_entities": high_volume.head(10).to_dict()
                    })
    
    # Anomaly 2: Failed/blocked events per entity
    if action_cols and source_ip_cols:
        action_col = action_cols[0]
        source_col = source_ip_cols[0]
        
        failed_keywords = ['fail', 'error', 'deny', 'drop', 'block', 'reject']
        failed_events = df[df[action_col].astype(str).str.lower().str.contains('|'.join(failed_keywords), case=False, na=False)]
        
        if len(failed_events) > 0:
            failed_by_source = failed_events.groupby(source_col).size()
            failed_by_source = failed_by_source[failed_by_source >= min_occurrences]
            
            anomalies.append({
                "anomaly_type": "High Failure Rate",
                "field": source_col,
                "minimum_failures": min_occurrences,
                "entities_detected": len(failed_by_source),
                "top_entities": failed_by_source.sort_values(ascending=False).head(15).to_dict()
            })
    
    # Anomaly 3: Numeric field outliers
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].sum() > 0:
            # Group by entity and find outliers
            if source_ip_cols:
                entity_col = source_ip_cols[0]
                entity_metrics = df.groupby(entity_col)[col].sum()
                if len(entity_metrics) > 5:
                    threshold = entity_metrics.quantile(threshold_percentile / 100)
                    outliers = entity_metrics[entity_metrics > threshold]
                    
                    if len(outliers) > 0:
                        anomalies.append({
                            "anomaly_type": "Numeric Outlier",
                            "metric_field": col,
                            "entity_field": entity_col,
                            "threshold": float(threshold),
                            "outliers_detected": len(outliers),
                            "top_outliers": outliers.sort_values(ascending=False).head(10).to_dict()
                        })
    
    results = {
        "summary": {
            "log_file": log_file_path or "default",
            "threshold_percentile": threshold_percentile,
            "total_anomaly_types": len(anomalies),
            "total_entities_flagged": sum(a.get('entities_detected', 0) for a in anomalies)
        },
        "anomalies": anomalies
    }
    
    if save_results:
        analysis_id = generate_analysis_id("anomaly_detection", f"p{threshold_percentile}")
        save_analysis(analysis_id, "anomaly_detection", results, log_file_path)
        results["analysis_id"] = analysis_id
    
    return json.dumps(results, indent=2)


@mcp.tool()
def field_value_distribution(
    log_file_path: str = None,
    field_name: str = None,
    top_n: int = 20,
    save_results: bool = True
) -> str:
    """
    Analyze the distribution of values in any field (protocols, applications, categories, etc.).
    Shows frequency and percentage of each value.
    
    Args:
        log_file_path: Path to log file (if None, uses default)
        field_name: Field to analyze (auto-detects if None)
        top_n: Number of top values to return (default: 20)
        save_results: Whether to save results (default: True)
    
    Returns:
        JSON string with field value distribution
    """
    df = load_log_data(log_file_path)
    
    # Auto-detect field if not specified
    if not field_name:
        # Look for protocol, then action, then first categorical field
        protocol_cols = find_columns_by_type(df, 'protocol')
        action_cols = find_columns_by_type(df, 'action')
        
        if protocol_cols:
            field_name = protocol_cols[0]
        elif action_cols:
            field_name = action_cols[0]
        else:
            # Find first categorical field with reasonable cardinality
            for col in df.columns:
                if 2 < df[col].nunique() < 100:
                    field_name = col
                    break
    
    if not field_name or field_name not in df.columns:
        return json.dumps({"error": "Could not determine appropriate field for distribution analysis"})
    
    # Calculate distribution
    value_counts = df[field_name].value_counts().head(top_n)
    total_count = len(df)
    
    distribution = []
    for value, count in value_counts.items():
        distribution.append({
            "value": str(value),
            "count": int(count),
            "percentage": round(count / total_count * 100, 2)
        })
    
    # Additional stats
    unique_values = df[field_name].nunique()
    null_count = df[field_name].isnull().sum()
    
    results = {
        "summary": {
            "log_file": log_file_path or "default",
            "field_name": field_name,
            "total_events": total_count,
            "unique_values": int(unique_values),
            "null_values": int(null_count),
            "top_n_shown": len(distribution)
        },
        "distribution": distribution
    }
    
    if save_results:
        analysis_id = generate_analysis_id("field_distribution", field_name)
        save_analysis(analysis_id, "field_distribution", results, log_file_path)
        results["analysis_id"] = analysis_id
    
    return json.dumps(results, indent=2)


@mcp.tool()
def network_flow_analysis(
    log_file_path: str = None,
    source_field: str = None,
    destination_field: str = None,
    top_n: int = 30,
    save_results: bool = True
) -> str:
    """
    Analyze network flows between entities (zones, IPs, networks, etc.).
    Shows who communicates with whom and traffic patterns.
    
    Args:
        log_file_path: Path to log file (if None, uses default)
        source_field: Source field (auto-detects if None)
        destination_field: Destination field (auto-detects if None)
        top_n: Number of top flows to return (default: 30)
        save_results: Whether to save results (default: True)
    
    Returns:
        JSON string with network flow analysis
    """
    df = load_log_data(log_file_path)
    
    # Auto-detect source and destination fields
    if not source_field:
        source_zone_cols = find_columns_by_type(df, 'source_zone')
        source_ip_cols = find_columns_by_type(df, 'source_ip')
        source_field = source_zone_cols[0] if source_zone_cols else (source_ip_cols[0] if source_ip_cols else None)
    
    if not destination_field:
        dest_zone_cols = find_columns_by_type(df, 'destination_zone')
        dest_ip_cols = find_columns_by_type(df, 'destination_ip')
        destination_field = dest_zone_cols[0] if dest_zone_cols else (dest_ip_cols[0] if dest_ip_cols else None)
    
    if not source_field or not destination_field:
        return json.dumps({"error": "Could not detect source and destination fields for flow analysis"})
    
    if source_field not in df.columns or destination_field not in df.columns:
        return json.dumps({"error": f"Fields '{source_field}' or '{destination_field}' not found in log"})
    
    # Analyze flows
    flows = df.groupby([source_field, destination_field]).size().reset_index(name='event_count')
    flows = flows.sort_values('event_count', ascending=False).head(top_n)
    
    # Source statistics
    source_stats = df.groupby(source_field).agg({
        destination_field: lambda x: len(x.unique())
    }).reset_index()
    source_stats.columns = [source_field, 'unique_destinations']
    source_stats = source_stats.sort_values('unique_destinations', ascending=False).head(20)
    
    # Destination statistics
    dest_stats = df.groupby(destination_field).agg({
        source_field: lambda x: len(x.unique())
    }).reset_index()
    dest_stats.columns = [destination_field, 'unique_sources']
    dest_stats = dest_stats.sort_values('unique_sources', ascending=False).head(20)
    
    results = {
        "summary": {
            "log_file": log_file_path or "default",
            "source_field": source_field,
            "destination_field": destination_field,
            "unique_sources": int(df[source_field].nunique()),
            "unique_destinations": int(df[destination_field].nunique()),
            "total_flows": len(flows)
        },
        "top_flows": flows.to_dict('records'),
        "top_sources_by_reach": source_stats.to_dict('records'),
        "top_destinations_by_sources": dest_stats.to_dict('records')
    }
    
    if save_results:
        analysis_id = generate_analysis_id("network_flow", f"{source_field}_{destination_field}")
        save_analysis(analysis_id, "network_flow", results, log_file_path)
        results["analysis_id"] = analysis_id
    
    return json.dumps(results, indent=2)


@mcp.tool()
def retrieve_saved_analysis(
    analysis_id: str = None
) -> str:
    """
    Retrieve previously saved analysis results.
    
    Args:
        analysis_id: Specific analysis ID to retrieve (if None, returns list of all analyses)
    
    Returns:
        JSON string with saved analysis results
    """
    analyses = load_analysis(analysis_id)
    
    if not analyses:
        return json.dumps({"message": "No saved analyses found", "analyses": []})
    
    if analysis_id:
        return json.dumps(analyses, indent=2)
    else:
        # Return summary of all analyses
        summary = []
        for aid, data in analyses.items():
            summary.append({
                "analysis_id": aid,
                "type": data.get("type"),
                "timestamp": data.get("timestamp"),
                "has_results": bool(data.get("results"))
            })
        return json.dumps({"total_analyses": len(summary), "analyses": summary}, indent=2)


@mcp.tool()
def comprehensive_log_summary(
    log_file_path: str = None,
    save_results: bool = True
) -> str:
    """
    Generate a comprehensive summary report of log data.
    Provides overview of all key metrics, top entities, and patterns discovered automatically.
    
    Args:
        log_file_path: Path to log file (if None, uses default)
        save_results: Whether to save results (default: True)
    
    Returns:
        JSON string with comprehensive log summary
    """
    df = load_log_data(log_file_path)
    
    # Get schema info
    schema = analyze_schema(df)
    
    # Overall statistics
    total_events = len(df)
    
    # Find key columns
    source_ip_cols = find_columns_by_type(df, 'source_ip')
    dest_ip_cols = find_columns_by_type(df, 'destination_ip')
    action_cols = find_columns_by_type(df, 'action')
    category_cols = find_columns_by_type(df, 'category')
    app_cols = find_columns_by_type(df, 'application')
    user_cols = find_columns_by_type(df, 'user') + find_columns_by_type(df, 'source_user')
    
    results = {
        "report_metadata": {
            "generated_at": datetime.now().isoformat(),
            "log_file": log_file_path or "default",
            "total_events": total_events,
            "total_columns": len(df.columns),
            "date_range": "N/A"
        },
        "schema_summary": {
            "detected_source_ips": source_ip_cols,
            "detected_dest_ips": dest_ip_cols,
            "detected_actions": action_cols,
            "detected_categories": category_cols,
            "detected_applications": app_cols,
            "detected_users": user_cols
        },
        "field_summaries": {}
    }
    
    # Analyze each important field type
    for col in df.columns:
        if df[col].nunique() > 1 and df[col].nunique() < 100:
            top_values = df[col].value_counts().head(10).to_dict()
            results["field_summaries"][col] = {
                "unique_values": int(df[col].nunique()),
                "top_10_values": top_values
            }
    
    # Security insights if action column exists
    if action_cols:
        action_col = action_cols[0]
        results["security_summary"] = {
            "action_distribution": df[action_col].value_counts().to_dict()
        }
        
        # Count suspicious actions
        suspicious_keywords = ['alert', 'deny', 'drop', 'block', 'reject', 'fail', 'error']
        suspicious_events = df[df[action_col].astype(str).str.lower().str.contains('|'.join(suspicious_keywords), case=False, na=False)]
        results["security_summary"]["suspicious_events"] = len(suspicious_events)
        results["security_summary"]["suspicious_percentage"] = round(len(suspicious_events) / total_events * 100, 2)
    
    # Top entities
    results["top_entities"] = {}
    if source_ip_cols:
        results["top_entities"]["top_source_ips"] = df[source_ip_cols[0]].value_counts().head(10).to_dict()
    if dest_ip_cols:
        results["top_entities"]["top_dest_ips"] = df[dest_ip_cols[0]].value_counts().head(10).to_dict()
    if user_cols:
        results["top_entities"]["top_users"] = df[user_cols[0]].value_counts().head(10).to_dict()
    if app_cols:
        results["top_entities"]["top_applications"] = df[app_cols[0]].value_counts().head(10).to_dict()
    
    # Numeric summaries
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        results["numeric_summary"] = {}
        for col in numeric_cols:
            results["numeric_summary"][col] = {
                "total": float(df[col].sum()),
                "average": float(df[col].mean()),
                "max": float(df[col].max()),
                "min": float(df[col].min())
            }
    
    if save_results:
        analysis_id = generate_analysis_id("comprehensive_summary", datetime.now().strftime("%Y%m%d_%H%M"))
        save_analysis(analysis_id, "comprehensive_summary", results, log_file_path)
        results["analysis_id"] = analysis_id
    
    return json.dumps(results, indent=2)


if __name__ == "__main__":
    mcp.settings.host = "0.0.0.0"
    mcp.settings.port = 8000
    mcp.run(transport="streamable-http")