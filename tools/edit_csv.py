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

def decode_html_entities(text: str) -> str:
    """Decode HTML entities like &gt; to >"""
    return html.unescape(text)

def get_source_file_path(use_existing: bool = False) -> str:
    """Get the source file path based on use_existing flag"""
    return csv_file_path_edit if use_existing else csv_file_path

def load_dataframe(use_existing: bool = False) -> pd.DataFrame:
    """Helper function to load the CSV data with intelligent type conversion and caching"""
    global _cached_df, _cached_file_path, _cached_edit_df

    source_path = get_source_file_path(use_existing)
    cached_df = _cached_edit_df if use_existing else _cached_df
    cached_path_ref = _cached_file_path

    # Return cached dataframe if available and file hasn't changed
    if cached_df is not None and cached_path_ref == source_path:
        return cached_df

    df = pd.read_csv(source_path)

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
    else:
        _cached_df = df
    _cached_file_path = source_path

    return df


@mcp.tool()
def sort_and_store_csv(
    sort_column: str,
    ascending: bool = False,
    use_existing: bool = True
):
    """
    Sort CSV by a column and store to a new CSV.

    Args:
        sort_column: Column to sort by.
        ascending: Sort order (default: False, descending).
        use_existing: Whether to use the previously edited CSV file as input (default: True).
    """
    # Read CSV
    df = load_dataframe(use_existing)

    # Sort
    df_sorted = df.sort_values(by=sort_column, ascending=ascending)

    # Save to new CSV
    df_sorted.to_csv(csv_file_path_edit, index=False)

    return {
        "status": "success",
        "rows": len(df_sorted),
        "output_file": csv_file_path_edit,
        "source_file": get_source_file_path(use_existing)
    }


# @mcp.tool()
# def group_by_and_store_csv(
#     group_columns: List[str],
#     agg_functions: dict,
#     use_existing: bool = False,
#     sort_by: Optional[str] = None,
#     sort_ascending: bool = False
# ):
#     """
#     Group CSV by columns and apply aggregation functions, then store to a new CSV.
#     Optionally sort the grouped results.

#     Args:
#         group_columns: List of columns to group by.
#         agg_functions: Dictionary mapping column names to aggregation functions.
#                       Example: {"column1": "sum", "column2": "mean", "column3": "count"}
#                       Supported functions: sum, mean, min, max, count, std, var, first, last, mode
#         use_existing: Whether to use the previously edited CSV file as input (default: False).
#         sort_by: Column to sort the grouped results by (optional).
#         sort_ascending: Sort order for grouped results (default: False, descending).
#     """
#     # Read CSV
#     df = load_dataframe(use_existing)

#     # Validate aggregation functions
#     supported_functions = ['sum', 'mean', 'min', 'max', 'count', 'std', 'var', 'first', 'last', 'mode']
#     invalid_functions = [func for func in agg_functions.values() if func not in supported_functions]
#     if invalid_functions:
#         return {
#             "status": "error",
#             "message": f"Unsupported aggregation functions: {invalid_functions}. Supported: {supported_functions}"
#         }

#     # Group and aggregate
#     df_grouped = df.groupby(group_columns).agg(agg_functions).reset_index()

#     # Handle mode (most common value) separately since it's not directly supported by pandas agg
#     for col, func in agg_functions.items():
#         if func == 'mode':
#             mode_series = df.groupby(group_columns)[col].agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else None)
#             df_grouped[f'{col}_mode'] = df_grouped.set_index(group_columns).index.map(mode_series)

#     # Flatten column names if they have multiple levels (from aggregation)
#     if isinstance(df_grouped.columns, pd.MultiIndex):
#         df_grouped.columns = ['_'.join(col).strip('_') for col in df_grouped.columns]

#     # Sort if requested
#     if sort_by:
#         if sort_by not in df_grouped.columns:
#             available_cols = list(df_grouped.columns)
#             return {
#                 "status": "error",
#                 "message": f"Sort column '{sort_by}' not found in grouped data. Available columns: {available_cols}",
#                 "available_columns": available_cols
#             }
#         df_grouped = df_grouped.sort_values(by=sort_by, ascending=sort_ascending)

#     # Save to new CSV
#     df_grouped.to_csv(csv_file_path_edit, index=False)

#     result = {
#         "status": "success",
#         "rows": len(df_grouped),
#         "output_file": csv_file_path_edit,
#         "source_file": get_source_file_path(use_existing),
#         "group_columns": group_columns,
#         "agg_functions": agg_functions
#     }

#     if sort_by:
#         result["sorted_by"] = sort_by
#         result["sort_ascending"] = sort_ascending

#     return result


@mcp.tool()
def group_by_column_store_csv(
    group_columns: List[str],
    agg_column: str,
    operation: str,
    use_existing: bool = False,
    sort_by: Optional[str] = None,
    sort_ascending: bool = False
):
    """
    Group by columns and apply a single aggregation operation to a specific column, then store to CSV.

    Args:
        group_columns: List of columns to group by.
        agg_column: Column to apply the aggregation operation to.
        operation: Aggregation operation to apply. Supported: count, sum, mean, min, max, std, var, first, last, list, unique_list
        use_existing: Whether to use the previously edited CSV file as input (default: False).
        sort_by: Column to sort the grouped results by (optional).
        sort_ascending: Sort order for grouped results (default: False, descending).
    """
    # Read CSV
    df = load_dataframe(use_existing)

    # Validate inputs
    if agg_column not in df.columns:
        return {
            "status": "error",
            "message": f"Aggregation column '{agg_column}' not found. Available columns: {df.columns.tolist()}"
        }

    missing_columns = [col for col in group_columns if col not in df.columns]
    if missing_columns:
        return {
            "status": "error",
            "message": f"Group columns not found: {missing_columns}. Available columns: {df.columns.tolist()}"
        }

    supported_operations = ['count', 'sum', 'mean', 'min', 'max', 'std', 'var', 'first', 'last', 'list', 'unique_list']
    if operation not in supported_operations:
        return {
            "status": "error",
            "message": f"Unsupported operation '{operation}'. Supported: {supported_operations}"
        }

    # Check if aggregation column is numeric for certain operations
    is_numeric = pd.api.types.is_numeric_dtype(df[agg_column])
    if operation in ['sum', 'mean', 'std', 'var'] and not is_numeric:
        return {
            "status": "error",
            "message": f"Operation '{operation}' requires numeric column. Column '{agg_column}' is {df[agg_column].dtype}"
        }

    # Perform grouping and aggregation
    grouped = df.groupby(group_columns)

    if operation == "count":
        result = grouped[agg_column].count()
    elif operation == "sum":
        result = grouped[agg_column].sum()
    elif operation == "mean":
        result = grouped[agg_column].mean()
    elif operation == "min":
        result = grouped[agg_column].min()
    elif operation == "max":
        result = grouped[agg_column].max()
    elif operation == "std":
        result = grouped[agg_column].std()
    elif operation == "var":
        result = grouped[agg_column].var()
    elif operation == "first":
        result = grouped[agg_column].first()
    elif operation == "last":
        result = grouped[agg_column].last()
    elif operation == "list":
        # Create comma-separated list of all values
        result = grouped[agg_column].agg(lambda x: ', '.join(x.astype(str).tolist()))
    elif operation == "unique_list":
        # Create comma-separated list of unique values
        result = grouped[agg_column].agg(lambda x: ', '.join(sorted(x.astype(str).unique().tolist())))

    # Convert to DataFrame and reset index
    result_df = result.reset_index()

    # Sort if requested
    if sort_by:
        if sort_by not in result_df.columns:
            available_cols = list(result_df.columns)
            return {
                "status": "error",
                "message": f"Sort column '{sort_by}' not found in grouped data. Available columns: {available_cols}",
                "available_columns": available_cols
            }
        result_df = result_df.sort_values(by=sort_by, ascending=sort_ascending)

    # Save to new CSV
    result_df.to_csv(csv_file_path_edit, index=False)

    result_dict = {
        "status": "success",
        "rows": len(result_df),
        "output_file": csv_file_path_edit,
        "source_file": get_source_file_path(use_existing),
        "group_columns": group_columns,
        "agg_column": agg_column,
        "operation": operation
    }

    if sort_by:
        result_dict["sorted_by"] = sort_by
        result_dict["sort_ascending"] = sort_ascending

    return result_dict


@mcp.tool()
def view_edited_csv(
    max_rows: Optional[int] = 10,
    show_info: bool = True
):
    """
    View the contents of the edited CSV file.

    Args:
        max_rows: Maximum number of rows to display (default: 10). Use None for all rows.
        show_info: Whether to show dataframe info (shape, dtypes, etc.) (default: True).
    """
    try:
        df = pd.read_csv(csv_file_path_edit)
    except FileNotFoundError:
        return {
            "status": "error",
            "message": f"Edited CSV file not found: {csv_file_path_edit}"
        }

    result = {
        "status": "success",
        "file_path": csv_file_path_edit,
        "shape": df.shape
    }

    if show_info:
        result["info"] = {
            "columns": list(df.columns),
            "dtypes": df.dtypes.to_dict(),
            "memory_usage": df.memory_usage(deep=True).sum()
        }

    # Display data
    display_df = df.head(max_rows) if max_rows is not None else df
    result["data"] = display_df.to_dict('records')

    return result


# @mcp.tool()
# def get_destination_ports_for_source(
#     source_ip: str,
#     use_existing: bool = False,
#     unique_only: bool = True,
#     show_counts: bool = True,
#     max_results: int = 50
# ):
#     """
#     Get all destination ports associated with a specific source IP.

#     Args:
#         source_ip: The source IP address to filter by.
#         use_existing: Whether to use the previously edited CSV file as input (default: False).
#         unique_only: Whether to return unique ports only or all occurrences (default: True).
#         show_counts: Whether to include count of occurrences for each port (default: True).
#         max_results: Maximum number of results to return when showing individual entries (default: 50).
#     """
#     # Read CSV
#     df = load_dataframe(use_existing)

#     # Check if required columns exist
#     required_cols = ['Source_IP', 'Destination_Port']
#     missing_cols = [col for col in required_cols if col not in df.columns]
#     if missing_cols:
#         return {
#             "status": "error",
#             "message": f"Required columns not found: {missing_cols}. Available columns: {df.columns.tolist()}"
#         }

#     # Filter by source IP
#     filtered_df = df[df['Source_IP'] == source_ip]

#     if filtered_df.empty:
#         return {
#             "status": "error",
#             "message": f"No data found for source IP: {source_ip}"
#         }

#     result = {
#         "status": "success",
#         "source_ip": source_ip,
#         "total_connections": len(filtered_df),
#         "source_file": get_source_file_path(use_existing)
#     }

#     if unique_only:
#         if show_counts:
#             # Get unique ports with counts
#             port_counts = filtered_df['Destination_Port'].value_counts().sort_values(ascending=False)
#             result["unique_ports"] = len(port_counts)
#             # Convert to list of dicts for better readability, limit results
#             port_list = []
#             for port, count in port_counts.head(max_results).items():
#                 port_list.append({"port": port, "count": count})
#             result["ports_with_counts"] = port_list
#             if len(port_counts) > max_results:
#                 result["note"] = f"Showing top {max_results} of {len(port_counts)} unique ports"
#         else:
#             # Get unique ports only
#             unique_ports = sorted(filtered_df['Destination_Port'].unique())
#             result["unique_ports"] = len(unique_ports)
#             result["destination_ports"] = unique_ports[:max_results]
#             if len(unique_ports) > max_results:
#                 result["note"] = f"Showing first {max_results} of {len(unique_ports)} unique ports"
#     else:
#         # Return all ports (with duplicates)
#         all_ports = filtered_df['Destination_Port'].tolist()
#         result["total_port_entries"] = len(all_ports)
#         result["destination_ports"] = all_ports[:max_results]
#         if len(all_ports) > max_results:
#             result["note"] = f"Showing first {max_results} of {len(all_ports)} port entries"

#     return result


if __name__ == "__main__":
    mcp.settings.host = "0.0.0.0"
    mcp.settings.port = 8002
    mcp.run(transport="streamable-http")