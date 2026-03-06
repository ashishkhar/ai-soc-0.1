# SIEM MCP Agent Changelog

## v1.2 - Enhanced Aggregation, Filtering & Documentation

**Key Features:**
- **Few-Shot Prompting**: Added workflow guidance in docstrings for LLM understanding of multi-step analysis patterns
- **Enhanced Validation**: Added validation to prevent aggregating by the same column used for grouping
- **Multi-Chain Analysis Support**: Seamless workflow for complex SIEM queries using `use_existing` parameter

**Enhancements:**
- **CSV Server** (`csv_server.py`): Enhanced `group_by`, `distinct_values`, and `filter_rows` functions with comprehensive capabilities
  - **filter_rows function:**
    - Added multi-filter support for complex SIEM queries (e.g., "denied traffic from external sources")
    - Added `filters` parameter - list of dicts for multiple conditions with AND logic
    - Added `limit` parameter to control display (default 10, max 50 for LLM context safety)
    - Added `save_to_csv` parameter to export complete filtered results to 'dataset/siem_data_edit.csv'
    - Added `!=` (not equals) operator support
    - Added `use_existing` parameter to apply filters to existing edited CSV file
    - **CSV export saves ALL filtered rows regardless of limit** - limit only affects displayed output
    - Backward compatible with single-filter format (column, operator, value)
    - Added workflow guidance for complex multi-step analysis patterns
    - Perfect for modular SIEM analysis without hardcoding query patterns
  - **group_by function:**
    - Added `sort_by` parameter to sort results by aggregated values or group keys
    - Added `ascending` parameter for flexible sort order (default: descending)
    - Added `limit` parameter with safety cap (max 40 results for LLM context safety) - affects display only
    - Added `save_to_csv` parameter to export complete results to 'dataset/siem_data_edit.csv'
    - Added `use_existing` parameter to apply grouping to existing edited CSV file
    - Added validation to prevent aggregating by the same column used for grouping
    - Added workflow guidance for complex multi-step analysis patterns
    - **CSV export now saves ALL results regardless of limit** - limit only affects displayed output
    - Improved docstring for better AI understanding - more concise but comprehensive
    - **LLM Context Safety**: Added 40-result cap to prevent overwhelming LLM responses
  - **distinct_values function:**
    - Added `sort_by` parameter - 'frequency' (most common first) or 'alphabetical' (A-Z)
    - Added `limit` parameter to control display (default 20, max 30 for LLM context safety) - affects display only
    - Added `save_to_csv` parameter to export complete results to 'dataset/siem_data_edit.csv'
    - Added `use_existing` parameter to apply distinct values analysis to existing edited CSV file
    - Added workflow guidance for complex multi-step analysis patterns
    - **CSV export saves ALL distinct values regardless of limit** - shows counts for frequency sort
    - Enhanced output formatting with value counts when using frequency sort
    - **LLM Context Safety**: Added 30-value cap to prevent overwhelming LLM responses
  - **Core Infrastructure**:
    - Enhanced `load_dataframe()` function to support `use_existing` parameter for seamless integration with edited CSV files
    - Added separate caching for original and edited CSV files to prevent conflicts
    - Updated `clear_cache()` function to clear both original and edited CSV caches

## v1.1 - Initial Release
**Core Components:**
- **CSV Server** (`csv_server.py`): Data filtering, aggregation, search, type conversion, time bucketing
- **Log Analysis** (`analyze_csv.py`): Threat detection, anomaly detection, correlation analysis, entity behavior profiling, schema discovery
- **CSV Editor** (`edit_csv.py`): Sort, group, aggregate with result storage
- **ML Server** (`ml_server.py`): Clustering (DBSCAN, K-Means, Hierarchical), classification (RF, SVM, Logistic, Gradient Boosting), anomaly detection (Isolation Forest, LOF, One-Class SVM), dimensionality reduction (PCA, TF-IDF)
- **Web Interface** (`app.py`): Streamlit dashboard with async API integration
- **Agent API** (`agent_api.py`): Core MCP server with tool orchestration

**Key Features:**
- Auto-detection of column types, features, and threat patterns
- Caching and security validation for file access
- Persistent result storage and model management
- Multi-server architecture for specialized analysis
- Real-time log processing and threat detection
