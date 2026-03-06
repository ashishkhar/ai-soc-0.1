from mcp.server.fastmcp import FastMCP
import pandas as pd
import numpy as np
import re
import html
from datetime import datetime, timedelta
from typing import List, Union, Optional


mcp = FastMCP("CSV read agent")

csv_file_path = "dataset/siem_data.csv"
csv_file_path_edit = "dataset/siem_data_edit.csv"



# Simple caching to avoid reloading CSV multiple times
_cached_df = None
_cached_file_path = None
_cached_edit_df = None
_cached_edit_file_path = None

def clear_cache():
    """Clear the cached dataframes to force reload"""
    global _cached_df, _cached_file_path, _cached_edit_df, _cached_edit_file_path
    _cached_df = None
    _cached_file_path = None
    _cached_edit_df = None
    _cached_edit_file_path = None

def decode_html_entities(text: str) -> str:
    """Decode HTML entities like &gt; to >"""
    return html.unescape(text)

def load_dataframe(use_existing: bool = False) -> pd.DataFrame:
    """Helper function to load the CSV data with intelligent type conversion and caching"""
    global _cached_df, _cached_file_path, _cached_edit_df, _cached_edit_file_path

    # Determine which file to load
    source_path = csv_file_path_edit if use_existing else csv_file_path

    # Use appropriate cache variables
    cached_df = _cached_edit_df if use_existing else _cached_df
    cached_path = _cached_edit_file_path if use_existing else _cached_file_path

    # Return cached dataframe if available and file hasn't changed
    if cached_df is not None and cached_path == source_path:
        return cached_df

    df = pd.read_csv(source_path)

    # Clean column names by stripping whitespace
    df.columns = df.columns.str.strip()

    # Intelligent type conversion for each column
    for col in df.columns:
        # Skip if already properly typed
        if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_datetime64_any_dtype(df[col]):
            continue

        # Try to convert to numeric first
        numeric_converted = pd.to_numeric(df[col], errors='coerce')

        # If more than 50% of values converted successfully, use numeric
        if numeric_converted.notna().sum() > len(df) * 0.5:
            df[col] = numeric_converted
            continue

        # Only try datetime conversion for columns that look like dates
        # Check if column name suggests it's a date/time field
        col_lower = col.lower()
        is_likely_date = any(keyword in col_lower for keyword in
                           ['date', 'time', 'timestamp', 'created', 'updated', 'modified'])

        if is_likely_date:
            # Suppress warnings for datetime parsing
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                datetime_converted = pd.to_datetime(df[col], errors='coerce')

            # If more than 50% of values converted successfully, use datetime
            if datetime_converted.notna().sum() > len(df) * 0.5:
                df[col] = datetime_converted
                continue

        # Keep as string/object if conversion fails

    # Cache the processed dataframe
    if use_existing:
        _cached_edit_df = df
        _cached_edit_file_path = source_path
    else:
        _cached_df = df
        _cached_file_path = source_path

    return df

# =============================================================================
# EXISTING TOOLS
# =============================================================================

@mcp.tool()
def top_5_rows() -> str:
    df = load_dataframe()
    return df.head(5).to_string()

@mcp.tool()
def bottom_5_rows() -> str:
    df = load_dataframe()
    return df.tail(5).to_string()

@mcp.tool()
def get_csv_info() -> str:
    """Get basic info about the CSV file without loading all data"""
    try:
        df = load_dataframe()
        info = f"CSV File: {csv_file_path}\n"
        info += f"Shape: {df.shape[0]} rows, {df.shape[1]} columns\n"
        info += f"Columns: {', '.join(df.columns.tolist())}\n"
        return info
    except Exception as e:
        return f"Error reading CSV info: {str(e)}"

@mcp.tool()
def get_column_types() -> str:
    """Get data types for all columns in the dataset"""
    try:
        df = load_dataframe()
        type_info = "Column Data Types:\n"
        type_info += "=" * 50 + "\n"
        
        for col in df.columns:
            dtype = df[col].dtype
            null_count = df[col].isnull().sum()
            non_null_count = df[col].count()
            
            # Determine type category
            if pd.api.types.is_numeric_dtype(df[col]):
                type_category = "Numeric"
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                type_category = "DateTime"
            elif pd.api.types.is_bool_dtype(df[col]):
                type_category = "Boolean"
            else:
                type_category = "Text/Object"
            
            type_info += f"{col:<25} | {str(dtype):<12} | {type_category:<10} | {non_null_count:>6} non-null, {null_count:>4} null\n"
        
        return type_info
    except Exception as e:
        return f"Error getting column types: {str(e)}"

@mcp.tool()
def get_csv_data(rows: int = 10) -> str:
    """Get the data from the CSV file"""
    if rows > 20:
        rows = 20
    df = load_dataframe()
    return df.head(rows).to_string()

@mcp.tool()
def clear_dataframe_cache() -> str:
    """Clear the cached dataframe to force reload with fresh data"""
    clear_cache()
    return "Dataframe cache cleared. Next operation will reload the CSV file."


# =============================================================================
# SELECTION & FILTERING TOOLS
# =============================================================================

@mcp.tool()
def select_columns(columns: List[str]) -> str:
    """Choose specific columns from the dataframe"""
    try:
        df = load_dataframe()
        available_columns = df.columns.tolist()
        
        # Check if all requested columns exist
        missing_columns = [col for col in columns if col not in available_columns]
        if missing_columns:
            return f"Error: Columns not found: {missing_columns}. Available columns: {available_columns}"
        
        selected_df = df[columns]
        return f"Selected columns: {columns}\nShape: {selected_df.shape}\n\n{selected_df.head(10).to_string()}"
    except Exception as e:
        return f"Error selecting columns: {str(e)}"

@mcp.tool()
def filter_rows(column: str = None, operator: str = None, value: str = None, filters: List[dict] = None, limit: int = 10, save_to_csv: bool = False, use_existing: bool = False) -> str:
    """Filter rows by single or multiple conditions with optional CSV export.

    Args:
        column: Column name for single filter (backward compatible)
        operator: Filter operator (=, >, <, contains, regex, !=)
        value: Filter value
        filters: List of filter dicts for multi-condition filtering
        limit: Max rows to display (default 10, max 50)
        save_to_csv: Save complete results to CSV (default False)
        use_existing: Use existing edited CSV instead of original (default False)

    Returns: Formatted string with filter summary and results."""
    try:
        df = load_dataframe(use_existing=use_existing)

        # Safety cap for LLM context window
        if limit > 50:
            limit = 50

        # Handle backward compatibility - single filter
        if column is not None and operator is not None and value is not None:
            if filters is not None:
                return "Error: Cannot specify both single filter parameters (column/operator/value) and filters list"
            filters = [{"column": column, "operator": operator, "value": value}]

        # Handle multi-filter format
        elif filters is not None:
            if not isinstance(filters, list) or len(filters) == 0:
                return "Error: filters must be a non-empty list of dicts with 'column', 'operator', 'value' keys"
        else:
            return "Error: Must specify either single filter (column, operator, value) or filters list"

        # Validate all filter conditions
        for idx, filter_dict in enumerate(filters):
            if not isinstance(filter_dict, dict):
                return f"Error: Filter {idx+1} must be a dict with 'column', 'operator', 'value' keys. Got: {type(filter_dict)}"

            if not all(k in filter_dict for k in ['column', 'operator', 'value']):
                return f"Error: Filter {idx+1} must have 'column', 'operator', 'value' keys. Got: {filter_dict.keys()}"

            col = decode_html_entities(str(filter_dict['column']))
            op = decode_html_entities(str(filter_dict['operator']))

            if col not in df.columns:
                return f"Error: Column '{col}' not found. Available columns: {df.columns.tolist()}"

            # Validate operator
            supported_operators = ["=", ">", "<", "contains", "regex", "!="]
            if op not in supported_operators:
                return f"Error: Unsupported operator '{op}'. Supported: {', '.join(supported_operators)}"

        # Apply all filters sequentially (AND logic)
        filtered_df = df.copy()

        for filter_dict in filters:
            col = decode_html_entities(str(filter_dict['column']))
            op = decode_html_entities(str(filter_dict['operator']))
            val = decode_html_entities(str(filter_dict['value']))

            # Convert value to appropriate type based on column data type
            numeric_value = None
            is_numeric_column = pd.api.types.is_numeric_dtype(filtered_df[col])

            if is_numeric_column and op in [">", "<", "=", "!="]:
                try:
                    numeric_value = float(val)
                except ValueError:
                    return f"Error: Cannot convert '{val}' to numeric for {op} comparison with numeric column '{col}'"

            # Apply filter based on operator
            if op == "=":
                if numeric_value is not None:
                    filtered_df = filtered_df[filtered_df[col] == numeric_value]
                else:
                    filtered_df = filtered_df[filtered_df[col].astype(str) == str(val)]
            elif op == "!=":
                if numeric_value is not None:
                    filtered_df = filtered_df[filtered_df[col] != numeric_value]
                else:
                    filtered_df = filtered_df[filtered_df[col].astype(str) != str(val)]
            elif op == ">":
                if is_numeric_column:
                    filtered_df = filtered_df[filtered_df[col] > numeric_value]
                else:
                    return f"Error: '>' operator requires numeric column. Column '{col}' is {filtered_df[col].dtype}"
            elif op == "<":
                if is_numeric_column:
                    filtered_df = filtered_df[filtered_df[col] < numeric_value]
                else:
                    return f"Error: '<' operator requires numeric column. Column '{col}' is {filtered_df[col].dtype}"
            elif op == "contains":
                filtered_df = filtered_df[filtered_df[col].astype(str).str.contains(str(val), case=False, na=False)]
            elif op == "regex":
                filtered_df = filtered_df[filtered_df[col].astype(str).str.contains(str(val), regex=True, case=False, na=False)]

        # Save to CSV if requested (save all filtered results, not just limited display)
        save_message = ""
        if save_to_csv:
            try:
                import os
                os.makedirs(os.path.dirname(csv_file_path_edit), exist_ok=True)
                filtered_df.to_csv(csv_file_path_edit, index=False)
                total_saved = len(filtered_df)
                save_message = f"\n✅ Complete filtered results ({total_saved} rows) saved to: {csv_file_path_edit}"
            except Exception as save_error:
                save_message = f"\n❌ Error saving to CSV: {str(save_error)}"

        # Apply limit for display results only
        display_df = filtered_df
        if limit > 0:
            display_df = filtered_df.head(limit)

        # Format filter summary
        filter_summary = "\n".join([f"  {f['column']} {f['operator']} '{f['value']}'" for f in filters])

        return f"Applied {len(filters)} filter(s):\n{filter_summary}\nFiltered rows: {len(filtered_df)}/{len(df)}\nDisplay limit: {limit}{save_message}\n\n{display_df.to_string()}"
    except Exception as e:
        return f"Error filtering rows: {str(e)}"

@mcp.tool()
def search_string(pattern: str) -> str:
    """Free-text/regex search across all columns"""
    try:
        df = load_dataframe()
        
        # Decode HTML entities in pattern
        pattern = decode_html_entities(pattern)
        
        # Create a mask for rows that contain the pattern in any column
        mask = pd.Series([False] * len(df))
        
        for column in df.columns:
            column_mask = df[column].astype(str).str.contains(pattern, case=False, na=False, regex=True)
            mask = mask | column_mask
        
        filtered_df = df[mask]
        
        return f"Search pattern: '{pattern}'\nMatching rows: {len(filtered_df)}/{len(df)}\n\n{filtered_df.head(10).to_string()}"
    except Exception as e:
        return f"Error searching string: {str(e)}"

# =============================================================================
# SORTING & LIMITING TOOLS
# =============================================================================

@mcp.tool()
def sort_rows(columns: List[str], ascending: bool = True) -> str:
    """Order rows by one or more columns"""
    try:
        df = load_dataframe()
        
        # Check if all columns exist
        missing_columns = [col for col in columns if col not in df.columns]
        if missing_columns:
            return f"Error: Columns not found: {missing_columns}. Available columns: {df.columns.tolist()}"
        
        sorted_df = df.sort_values(by=columns, ascending=ascending)
        direction = "ascending" if ascending else "descending"
        
        return f"Sorted by: {columns} ({direction})\n\n{sorted_df.head(10).to_string()}"
    except Exception as e:
        return f"Error sorting rows: {str(e)}"

@mcp.tool()
def limit_rows(n: int) -> str:
    """Return first N rows of a query result"""
    try:
        df = load_dataframe()
        
        if n <= 0:
            return "Error: n must be a positive integer"
        
        limited_df = df.head(n)
        return f"First {n} rows:\n\n{limited_df.to_string()}"
    except Exception as e:
        return f"Error limiting rows: {str(e)}"

@mcp.tool()
def filter_and_limit(column: str, operator: str, value: str, limit: int = 10) -> str:
    """Filter rows by condition and return limited results"""
    try:
        df = load_dataframe()
        
        # Decode HTML entities in parameters
        column = decode_html_entities(column)
        operator = decode_html_entities(operator)
        value = decode_html_entities(value)
        
        if column not in df.columns:
            return f"Error: Column '{column}' not found. Available columns: {df.columns.tolist()}"
        
        # Convert value to appropriate type based on column data type
        numeric_value = None
        is_numeric_column = pd.api.types.is_numeric_dtype(df[column])
        
        if is_numeric_column:
            try:
                numeric_value = float(value)
            except ValueError:
                return f"Error: Cannot convert '{value}' to numeric for comparison with numeric column '{column}'"
        
        # Apply filter based on operator
        if operator == "=":
            if numeric_value is not None:
                filtered_df = df[df[column] == numeric_value]
            else:
                filtered_df = df[df[column].astype(str) == str(value)]
        elif operator == ">":
            if is_numeric_column:
                filtered_df = df[df[column] > numeric_value]
            else:
                return f"Error: '>' operator requires numeric column. Column '{column}' is {df[column].dtype}"
        elif operator == "<":
            if is_numeric_column:
                filtered_df = df[df[column] < numeric_value]
            else:
                return f"Error: '<' operator requires numeric column. Column '{column}' is {df[column].dtype}"
        elif operator == "contains":
            filtered_df = df[df[column].astype(str).str.contains(str(value), case=False, na=False)]
        elif operator == "regex":
            filtered_df = df[df[column].astype(str).str.contains(str(value), regex=True, case=False, na=False)]
        else:
            return f"Error: Unsupported operator '{operator}'. Supported: =, >, <, contains, regex"
        
        # Limit the results
        limited_df = filtered_df.head(limit)
        
        return f"Filter: {column} {operator} '{value}'\nFiltered rows: {len(filtered_df)}/{len(df)}\nTop {limit} results:\n\n{limited_df.to_string()}"
    except Exception as e:
        return f"Error filtering and limiting: {str(e)}"

@mcp.tool()
def quick_stats() -> str:
    """Get quick statistics overview of the dataset"""
    try:
        df = load_dataframe()
        
        stats = {
            "Total Rows": len(df),
            "Total Columns": len(df.columns),
            "Memory Usage": f"{df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB",
            "Numeric Columns": len(df.select_dtypes(include=[np.number]).columns),
            "Text Columns": len(df.select_dtypes(include=['object']).columns),
            "Date Columns": len(df.select_dtypes(include=['datetime64']).columns),
            "Total Null Values": df.isnull().sum().sum()
        }
        
        result = "Dataset Quick Stats:\n"
        result += "=" * 30 + "\n"
        for key, value in stats.items():
            result += f"{key:<20}: {value}\n"
        
        return result
    except Exception as e:
        return f"Error getting quick stats: {str(e)}"

# =============================================================================
# AGGREGATION & STATS TOOLS
# =============================================================================

@mcp.tool()
def aggregate(column: str, operation: str) -> str:
    """Compute count, sum, avg, min, max on a column"""
    try:
        df = load_dataframe()
        
        if column not in df.columns:
            return f"Error: Column '{column}' not found. Available columns: {df.columns.tolist()}"
        
        # Check if column is numeric for certain operations
        is_numeric = pd.api.types.is_numeric_dtype(df[column])
        
        if operation == "count":
            result = len(df[column].dropna())
        elif operation == "sum":
            if not is_numeric:
                return f"Error: Sum operation requires numeric column. Column '{column}' is {df[column].dtype}"
            result = df[column].sum()
        elif operation == "avg":
            if not is_numeric:
                return f"Error: Average operation requires numeric column. Column '{column}' is {df[column].dtype}"
            result = df[column].mean()
        elif operation == "min":
            result = df[column].min()
        elif operation == "max":
            result = df[column].max()
        else:
            return f"Error: Unsupported operation '{operation}'. Supported: count, sum, avg, min, max"
        
        return f"Aggregation on column '{column}':\nOperation: {operation}\nResult: {result}"
    except Exception as e:
        return f"Error aggregating: {str(e)}"

@mcp.tool()
def group_by(group_columns: List[str], agg_column: str, operation: str, sort_by: str = "value", ascending: bool = False, limit: int = 20, save_to_csv: bool = False, use_existing: bool = False) -> str:
    """Group by column(s) with aggregation, sorting, limiting, and optional CSV export.

    Args:
        group_columns: List of column names to group by
        agg_column: Column to aggregate
        operation: Aggregation type (count, sum, avg, min, max)
        sort_by: Sort by 'value' or 'index'
        ascending: Sort ascending (True) or descending (False)
        limit: Max results to display (default 20, max 40)
        save_to_csv: Save complete results to CSV (default False)
        use_existing: Use existing edited CSV instead of original (default False)

    Returns: Formatted string with group keys and aggregated values."""
    try:
        df = load_dataframe(use_existing=use_existing)

        if limit > 40:
            limit = 40

        # Validate that aggregation column is not the same as any group column
        if agg_column in group_columns:
            return f"Error: Cannot aggregate by '{agg_column}' since it's also used for grouping. Choose a different aggregation column."

        # Check if all columns exist
        all_columns = group_columns + [agg_column]
        missing_columns = [col for col in all_columns if col not in df.columns]
        if missing_columns:
            return f"Error: Columns not found: {missing_columns}. Available columns: {df.columns.tolist()}"

        # Check if aggregation column is numeric for certain operations
        is_numeric = pd.api.types.is_numeric_dtype(df[agg_column])

        # Perform grouping and aggregation
        grouped = df.groupby(group_columns)

        if operation == "count":
            result = grouped[agg_column].count()
        elif operation == "sum":
            if not is_numeric:
                return f"Error: Sum operation requires numeric column. Column '{agg_column}' is {df[agg_column].dtype}"
            result = grouped[agg_column].sum()
        elif operation == "avg":
            if not is_numeric:
                return f"Error: Average operation requires numeric column. Column '{agg_column}' is {df[agg_column].dtype}"
            result = grouped[agg_column].mean()
        elif operation == "min":
            result = grouped[agg_column].min()
        elif operation == "max":
            result = grouped[agg_column].max()
        else:
            return f"Error: Unsupported operation '{operation}'. Supported: count, sum, avg, min, max"

        # Sort results if requested
        if sort_by == "value" or sort_by == "index":
            result = result.sort_values(ascending=ascending)

        # Convert Series to DataFrame for CSV (before applying limit)
        full_result_df = result.reset_index()

        # Save complete results to CSV if requested (before applying limit)
        save_message = ""
        if save_to_csv:
            try:
                # Ensure dataset directory exists
                import os
                os.makedirs(os.path.dirname(csv_file_path_edit), exist_ok=True)

                # Save complete results to edit CSV file (no limit applied)
                full_result_df.to_csv(csv_file_path_edit, index=False)
                total_saved = len(full_result_df)
                save_message = f"\n✅ Complete results ({total_saved} rows) saved to: {csv_file_path_edit}"
            except Exception as save_error:
                save_message = f"\n❌ Error saving to CSV: {str(save_error)}"

        # Apply limit for display results - enforce LLM context safety
        display_df = full_result_df
        if limit > 0 and limit <= 40:  # Double-check the safety limit
            display_df = full_result_df.head(limit)
        elif limit > 40:
            # Override to safety limit if somehow exceeded
            display_df = full_result_df.head(40)
            limit = 40

        return f"Grouped by: {group_columns}\nAggregation: {operation} on '{agg_column}'\nSort: {sort_by} ({'ascending' if ascending else 'descending'})\nLimit: {limit}{save_message}\n\n{display_df.to_string()}"
    except Exception as e:
        return f"Error in group_by: {str(e)}"

@mcp.tool()
def top_values(column: str, n: int = 10) -> str:
    """Top N most frequent values in a column"""
    try:
        df = load_dataframe()
        
        if column not in df.columns:
            return f"Error: Column '{column}' not found. Available columns: {df.columns.tolist()}"
        
        if n <= 0:
            return "Error: n must be a positive integer"
        
        value_counts = df[column].value_counts().head(n)
        
        return f"Top {n} most frequent values in '{column}':\n\n{value_counts.to_string()}"
    except Exception as e:
        return f"Error getting top values: {str(e)}"

@mcp.tool()
def distinct_values(column: str, sort_by: str = "frequency", limit: int = 10, save_to_csv: bool = False, use_existing: bool = False) -> str:
    """Get distinct values from a column with sorting, limiting, and optional CSV export.

    Args:
        column: Name of column to get distinct values from
        sort_by: Sort by 'frequency' or 'alphabetical'
        limit: Max distinct values to display (default 10, HARD MAX 10 - values above 10 will be capped)
        save_to_csv: Save complete results to CSV (default False)
        use_existing: Use existing edited CSV instead of original (default False)

    Returns: Formatted string with distinct values and their counts. ONLY the values in the output are available - do not invent or list additional values."""
    try:
        df = load_dataframe(use_existing=use_existing)

        # Safety cap for LLM context window - max 30 distinct values displayed
        if limit > 10:
            limit = 10

        if column not in df.columns:
            return f"Error: Column '{column}' not found. Available columns: {df.columns.tolist()}"

        # Get unique values and their counts
        value_counts = df[column].value_counts()
        unique_count = len(value_counts)

        # Sort based on sort_by parameter
        if sort_by == "frequency":
            # Already sorted by frequency (most common first)
            sorted_values = value_counts
        elif sort_by == "alphabetical":
            # Sort alphabetically by index (the actual values)
            sorted_values = value_counts.sort_index()
        else:
            return f"Error: Unsupported sort_by '{sort_by}'. Supported: 'frequency', 'alphabetical'"

        # Convert to DataFrame for CSV export (before applying limit)
        if sort_by == "frequency":
            # Include counts for frequency sort
            full_result_df = pd.DataFrame({
                'value': sorted_values.index,
                'count': sorted_values.values
            })
        else:
            # Just values for alphabetical sort
            full_result_df = pd.DataFrame({
                'value': sorted_values.index
            })

        # Save complete results to CSV if requested (before applying limit)
        save_message = ""
        if save_to_csv:
            try:
                # Ensure dataset directory exists
                import os
                os.makedirs(os.path.dirname(csv_file_path_edit), exist_ok=True)

                # Save complete results to edit CSV file (no limit applied)
                full_result_df.to_csv(csv_file_path_edit, index=False)
                total_saved = len(full_result_df)
                save_message = f"\n✅ Complete results ({total_saved} values) saved to: {csv_file_path_edit}"
            except Exception as save_error:
                save_message = f"\n❌ Error saving to CSV: {str(save_error)}"

        # Apply limit for display results - enforce LLM context safety
        display_df = full_result_df
        if limit > 0 and limit <= 30:  # Double-check the safety limit
            display_df = full_result_df.head(limit)
        elif limit > 30:
            # Override to safety limit if somehow exceeded
            display_df = full_result_df.head(10)
            limit = 10

        # Format display results
        result = f"Distinct values in '{column}': {unique_count} unique values (sorted by {sort_by})\nLimit: {limit}{save_message}\n\n"

        if sort_by == "frequency":
            # Show values with their counts
            result += display_df.to_string(index=False)
        else:
            # Show just the values
            result += display_df['value'].to_string(index=False)

        if limit > 0 and unique_count > limit:
            result += f"\n\n... and {unique_count - limit} more values (use save_to_csv=true to export all)"
            result += f"\n\n⚠️ IMPORTANT: Only the {limit} values shown above are available. Do NOT list or mention any other values."

        return result
    except Exception as e:
        return f"Error getting distinct values: {str(e)}"

@mcp.tool()
def describe_column(column: str) -> str:
    """Stats summary (mean, median, stdev, min, max, count, nulls)"""
    try:
        df = load_dataframe()
        
        if column not in df.columns:
            return f"Error: Column '{column}' not found. Available columns: {df.columns.tolist()}"
        
        col_data = df[column]
        is_numeric = pd.api.types.is_numeric_dtype(col_data)
        
        stats = {
            "Column": column,
            "Data Type": str(col_data.dtype),
            "Total Count": len(col_data),
            "Non-null Count": col_data.count(),
            "Null Count": col_data.isnull().sum(),
            "Unique Values": col_data.nunique()
        }
        
        if is_numeric:
            stats.update({
                "Mean": col_data.mean(),
                "Median": col_data.median(),
                "Standard Deviation": col_data.std(),
                "Min": col_data.min(),
                "Max": col_data.max(),
                "25th Percentile": col_data.quantile(0.25),
                "75th Percentile": col_data.quantile(0.75)
            })
        
        return f"Column Statistics for '{column}':\n\n{pd.Series(stats).to_string()}"
    except Exception as e:
        return f"Error describing column: {str(e)}"

# =============================================================================
# TIME & INDEXING TOOLS
# =============================================================================

@mcp.tool()
def time_bucket(time_column: str, interval: str) -> str:
    """Bucket rows by time interval"""
    try:
        df = load_dataframe()
        
        if time_column not in df.columns:
            return f"Error: Column '{time_column}' not found. Available columns: {df.columns.tolist()}"
        
        # Convert time column to datetime
        df[time_column] = pd.to_datetime(df[time_column], errors='coerce')
        
        # Check for invalid dates
        invalid_dates = df[time_column].isnull().sum()
        if invalid_dates > 0:
            return f"Error: {invalid_dates} rows have invalid dates in '{time_column}'"
        
        # Parse interval
        interval_map = {
            '1m': '1T', '1min': '1T', '1minute': '1T',
            '5m': '5T', '5min': '5T', '5minutes': '5T',
            '15m': '15T', '15min': '15T', '15minutes': '15T',
            '30m': '30T', '30min': '30T', '30minutes': '30T',
            '1h': '1H', '1hour': '1H', '1hr': '1H',
            '6h': '6H', '6hours': '6H', '6hrs': '6H',
            '12h': '12H', '12hours': '12H', '12hrs': '12H',
            '1d': '1D', '1day': '1D', '1day': '1D',
            '7d': '7D', '7days': '7D', '1w': '7D', '1week': '7D',
            '30d': '30D', '30days': '30D', '1M': '1M', '1month': '1M'
        }
        
        pandas_interval = interval_map.get(interval.lower())
        if not pandas_interval:
            return f"Error: Unsupported interval '{interval}'. Supported: 1m, 5m, 15m, 30m, 1h, 6h, 12h, 1d, 7d, 30d, 1M"
        
        # Create time buckets
        df['time_bucket'] = df[time_column].dt.floor(pandas_interval)
        bucket_counts = df['time_bucket'].value_counts().sort_index()
        
        return f"Time buckets for '{time_column}' with interval '{interval}':\n\n{bucket_counts.head(20).to_string()}"
    except Exception as e:
        return f"Error creating time buckets: {str(e)}"

@mcp.tool()
def filter_by_date(time_column: str, start_time: str, end_time: str) -> str:
    """Filter rows by date range"""
    try:
        df = load_dataframe()
        
        if time_column not in df.columns:
            return f"Error: Column '{time_column}' not found. Available columns: {df.columns.tolist()}"
        
        # Convert time column to datetime
        df[time_column] = pd.to_datetime(df[time_column], errors='coerce')
        
        # Check for invalid dates
        invalid_dates = df[time_column].isnull().sum()
        if invalid_dates > 0:
            return f"Error: {invalid_dates} rows have invalid dates in '{time_column}'"
        
        # Parse start and end times
        start_dt = pd.to_datetime(start_time)
        end_dt = pd.to_datetime(end_time)
        
        if start_dt > end_dt:
            return "Error: start_time must be before end_time"
        
        # Filter by date range
        mask = (df[time_column] >= start_dt) & (df[time_column] <= end_dt)
        filtered_df = df[mask]
        
        return f"Date filter: {time_column} between '{start_time}' and '{end_time}'\nFiltered rows: {len(filtered_df)}/{len(df)}\n\n{filtered_df.head(10).to_string()}"
    except Exception as e:
        return f"Error filtering by date: {str(e)}"


if __name__ == "__main__":
    mcp.settings.host = "0.0.0.0"
    mcp.settings.port = 8001
    mcp.run(transport="streamable-http")