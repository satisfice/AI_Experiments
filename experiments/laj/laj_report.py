"""
LAJ Report Generator

Generates HTML reports from LAJ evaluation run results stored in MongoDB.
By default, reports on the latest completion event.

Usage:
    python laj_report.py                                    # Latest completion from default_testset
    python laj_report.py --testset experiments              # Latest completion from experiments collection
    python laj_report.py --test-run-id <uuid>               # Specific test run by ID
    python laj_report.py --mongo-uri mongodb://host:port/   # Custom MongoDB connection
    python laj_report.py --output-file report.html          # Explicit output filename

Dependencies:
    - pymongo: MongoDB client
    - matplotlib: For visualization graphs
    - numpy: For statistics calculations
"""

import argparse
import json
import sys
import os
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from pymongo import MongoClient
import matplotlib
matplotlib.use('Agg')  # Non-GUI backend for server environments
import matplotlib.pyplot as plt
from io import BytesIO
import base64


def get_latest_completion(collection) -> Optional[Dict[str, Any]]:
    """
    Get the latest completion record from the collection.

    Args:
        collection: MongoDB collection

    Returns:
        Latest completion record or None if not found
    """
    try:
        # Find the most recent completion event
        completion = collection.find_one(
            {"type": "completion"},
            sort=[("timestamp", -1)]
        )
        return completion
    except Exception as e:
        print(f"Error querying MongoDB: {e}", file=sys.stderr)
        return None


def get_completion_by_test_run_id(collection, test_run_id: str) -> Optional[Dict[str, Any]]:
    """
    Get a specific completion record by testRunId.

    Args:
        collection: MongoDB collection
        test_run_id: The testRunId to search for

    Returns:
        Completion record or None if not found
    """
    try:
        completion = collection.find_one({
            "type": "completion",
            "testRunId": test_run_id
        })
        return completion
    except Exception as e:
        print(f"Error querying MongoDB: {e}", file=sys.stderr)
        return None


def get_all_completions(collection) -> List[Dict[str, Any]]:
    """
    Get all completion records from the collection.

    Args:
        collection: MongoDB collection

    Returns:
        List of completion records, sorted by timestamp (newest first)
    """
    try:
        completions = list(collection.find(
            {"type": "completion"}
        ).sort("timestamp", -1))
        return completions
    except Exception as e:
        print(f"Error querying MongoDB: {e}", file=sys.stderr)
        return []


def calculate_statistics(evaluations: List[Optional[Dict[str, Any]]]) -> Dict[str, Any]:
    """
    Calculate mean and standard deviation for correctness and relevance scores.

    Args:
        evaluations: List of evaluation results (may contain None for failed evaluations)

    Returns:
        Dictionary with statistics
    """
    # Filter out None values (failed evaluations)
    valid_evals = [e for e in evaluations if e is not None]

    if not valid_evals:
        return {
            "correctness_mean": None,
            "correctness_std": None,
            "relevance_mean": None,
            "relevance_std": None,
            "num_valid": 0,
            "num_failed": len(evaluations)
        }

    # Extract scores from nested structure
    correctness_scores = [e["correctness"]["score"] for e in valid_evals]
    relevance_scores = [e["relevance"]["score"] for e in valid_evals]

    return {
        "correctness_mean": np.mean(correctness_scores),
        "correctness_std": np.std(correctness_scores, ddof=1) if len(correctness_scores) > 1 else 0.0,
        "relevance_mean": np.mean(relevance_scores),
        "relevance_std": np.std(relevance_scores, ddof=1) if len(relevance_scores) > 1 else 0.0,
        "num_valid": len(valid_evals),
        "num_failed": len(evaluations) - len(valid_evals)
    }


def create_parallel_coordinates_plot(evaluations: List[Optional[Dict[str, Any]]],
                                     question: str, answer: str) -> str:
    """
    Create a visualization plot showing Correctness vs Relevance for all trials.

    Args:
        evaluations: List of evaluation results
        question: The question text
        answer: The answer text

    Returns:
        HTML string containing the plot and data table
    """
    # Filter out None values
    valid_evals = [e for e in evaluations if e is not None]

    if not valid_evals:
        return "<p>No valid evaluations to plot.</p>"

    # Extract data for plotting from nested structure
    correctness = [e["correctness"]["score"] for e in valid_evals]
    relevance = [e["relevance"]["score"] for e in valid_evals]
    trial_numbers = list(range(1, len(valid_evals) + 1))

    # Create Matplotlib parallel coordinates plot with two axes
    fig, ax = plt.subplots(figsize=(8, 4))

    # Define positions for the two axes
    axis_positions = [0, 1]  # Correctness at x=0, Relevance at x=1

    # Draw vertical axes
    for pos in axis_positions:
        ax.plot([pos, pos], [1, 5], 'k-', linewidth=1.5, zorder=1)

    # Draw horizontal lines connecting each trial's values
    for c, r in zip(correctness, relevance):
        ax.plot([0, 1], [c, r], 'o-', color='darkblue', linewidth=1.5,
                markersize=6, alpha=0.7, zorder=2)

    # Set axis labels
    ax.text(0, 0.5, 'Correctness', ha='center', fontsize=12, fontweight='bold')
    ax.text(1, 0.5, 'Relevance', ha='center', fontsize=12, fontweight='bold')

    # Add tick marks and labels on the vertical axes
    for pos in axis_positions:
        for val in range(1, 6):
            ax.plot([pos - 0.02, pos + 0.02], [val, val], 'k-', linewidth=1, zorder=1)
            ax.text(pos - 0.08, val, str(val), ha='right', va='center', fontsize=9)

    # Set plot limits and remove default axes
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(0.5, 5.5)
    ax.axis('off')

    plt.tight_layout()

    # Save to buffer and encode as base64
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
    plt.close(fig)

    # Create HTML img tag with embedded image
    plot_html = f'<img src="data:image/png;base64,{image_base64}" style="max-width: 100%; height: auto;" />'

    # Create data table with explanations
    table_rows = []
    for trial, eval_data in zip(trial_numbers, valid_evals):
        c = eval_data["correctness"]["score"]
        r = eval_data["relevance"]["score"]
        c_explanation = eval_data["correctness"].get("explanation", "N/A")
        r_explanation = eval_data["relevance"].get("explanation", "N/A")
        table_rows.append(f"<tr><td>{trial}</td><td>{c}</td><td>{r}</td><td>{c_explanation}</td><td>{r_explanation}</td></tr>")

    table_html = f"""
    <div style="margin-top: 10px;">
        <div style="cursor: pointer; padding: 5px; background-color: #ecf0f1; border-radius: 3px;"
             onclick="this.nextElementSibling.classList.toggle('expanded')">
            <span style="display: inline-block; margin-right: 8px;">▶</span>
            <strong>Show Data Table</strong>
        </div>
        <div style="max-height: 0; overflow: hidden; transition: max-height 0.3s ease-out;">
            <table style="width: 100%; border-collapse: collapse; margin-top: 10px;">
                <thead>
                    <tr style="background-color: #3498db; color: white;">
                        <th style="padding: 8px; border: 1px solid #2980b9;">Trial</th>
                        <th style="padding: 8px; border: 1px solid #2980b9;">Correctness</th>
                        <th style="padding: 8px; border: 1px solid #2980b9;">Relevance</th>
                        <th style="padding: 8px; border: 1px solid #2980b9;">Correctness Explanation</th>
                        <th style="padding: 8px; border: 1px solid #2980b9;">Relevance Explanation</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(table_rows)}
                </tbody>
            </table>
        </div>
    </div>
    <style>
        .expanded {{
            max-height: 2000px !important;
            overflow: auto !important;
            transition: max-height 0.5s ease-in !important;
            padding: 10px;
        }}
    </style>
    """

    return plot_html + table_html


def generate_html_report(completion: Dict[str, Any], output_file: str) -> None:
    """
    Generate an HTML report from completion data.

    Args:
        completion: Completion record from MongoDB
        output_file: Path to output HTML file
    """
    results = completion.get("results", {})
    parameters = results.get("parameters", {})
    data = results.get("data", [])

    # Calculate duration from start and end times
    duration_str = "N/A"
    try:
        start_time_str = parameters.get("start_time", "")
        end_time_str = parameters.get("end_time", "")
        if start_time_str and end_time_str:
            # Parse timestamps (format: "YYYY-MM-DD HH:MM:SS TZ")
            # Remove timezone suffix for parsing
            start_time_clean = " ".join(start_time_str.split()[:2])
            end_time_clean = " ".join(end_time_str.split()[:2])

            start_dt = datetime.strptime(start_time_clean, "%Y-%m-%d %H:%M:%S")
            end_dt = datetime.strptime(end_time_clean, "%Y-%m-%d %H:%M:%S")

            duration = end_dt - start_dt
            total_seconds = int(duration.total_seconds())

            hours = total_seconds // 3600
            minutes = (total_seconds % 3600) // 60
            seconds = total_seconds % 60

            if hours > 0:
                duration_str = f"{hours}h {minutes}m {seconds}s"
            elif minutes > 0:
                duration_str = f"{minutes}m {seconds}s"
            else:
                duration_str = f"{seconds}s"
    except Exception as e:
        duration_str = f"Error calculating duration: {e}"

    # Get testid for title
    testid = parameters.get("testid", "N/A")

    # Get protocol name and load the actual prompts
    protocol_name = parameters.get("protocol", "N/A")
    correctness_prompt = "N/A"
    relevance_prompt = "N/A"

    if protocol_name != "N/A":
        try:
            # Load the prompt protocols file (contains file paths)
            import json as json_module
            import html as html_module
            protocol_file = "experiments/prompt_protocols.json"
            if os.path.exists(protocol_file):
                with open(protocol_file, 'r', encoding='utf-8') as f:
                    protocol_paths = json_module.load(f)
                    if protocol_name in protocol_paths:
                        # Get the directory containing the protocol file
                        protocol_dir = os.path.dirname(protocol_file)

                        # Load correctness prompt from file
                        correctness_file = protocol_paths[protocol_name].get("correctness", "")
                        if correctness_file:
                            correctness_path = os.path.join(protocol_dir, correctness_file)
                            if os.path.exists(correctness_path):
                                with open(correctness_path, 'r', encoding='utf-8') as cf:
                                    # Escape HTML entities to prevent rendering issues
                                    correctness_prompt = html_module.escape(cf.read())

                        # Load relevance prompt from file
                        relevance_file = protocol_paths[protocol_name].get("relevance", "")
                        if relevance_file:
                            relevance_path = os.path.join(protocol_dir, relevance_file)
                            if os.path.exists(relevance_path):
                                with open(relevance_path, 'r', encoding='utf-8') as rf:
                                    # Escape HTML entities to prevent rendering issues
                                    relevance_prompt = html_module.escape(rf.read())
        except Exception as e:
            # If we can't load the protocols, just show N/A
            pass

    # Start building HTML
    html_parts = []
    html_parts.append(f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>LAJ Report - {testid}</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background-color: #2c3e50;
            color: white;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 20px;
        }}
        .header h1 {{
            margin: 0 0 10px 0;
        }}
        .parameters {{
            background-color: white;
            padding: 15px;
            border-radius: 5px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .parameters table {{
            width: 100%;
            border-collapse: collapse;
        }}
        .parameters td {{
            padding: 5px 10px;
            border-bottom: 1px solid #eee;
        }}
        .parameters td:first-child {{
            font-weight: bold;
            width: 200px;
        }}
        .category-section {{
            background-color: white;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .category-header {{
            background-color: #3498db;
            color: white;
            padding: 10px 15px;
            border-radius: 3px;
            margin: -20px -20px 20px -20px;
        }}
        .question-block {{
            border-left: 4px solid #3498db;
            padding-left: 15px;
            margin-bottom: 30px;
        }}
        .question-text {{
            font-weight: bold;
            color: #2c3e50;
            margin-bottom: 5px;
        }}
        .answer-text {{
            color: #7f8c8d;
            margin-bottom: 10px;
            font-style: italic;
        }}
        .stats-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 10px 0;
        }}
        .stats-table th {{
            background-color: #ecf0f1;
            padding: 8px;
            text-align: left;
            border: 1px solid #bdc3c7;
        }}
        .stats-table td {{
            padding: 8px;
            border: 1px solid #bdc3c7;
        }}
        .plot-container {{
            margin: 15px 0;
        }}
        .skipped {{
            color: #e74c3c;
            font-style: italic;
        }}
        .reference-text-container {{
            cursor: pointer;
            user-select: none;
        }}
        .reference-text-header {{
            font-weight: bold;
            padding: 10px;
            background-color: #ecf0f1;
            border-radius: 3px;
            margin-bottom: 10px;
        }}
        .reference-text-header:hover {{
            background-color: #d5dbdb;
        }}
        .reference-text-content {{
            white-space: pre-wrap;
            max-height: 0;
            overflow: hidden;
            transition: max-height 0.3s ease-out;
            padding: 0 10px;
        }}
        .reference-text-content.expanded {{
            max-height: 10000px;
            transition: max-height 0.5s ease-in;
            padding: 10px;
        }}
        .toggle-arrow {{
            display: inline-block;
            margin-right: 8px;
            transition: transform 0.3s ease;
        }}
        .toggle-arrow.expanded {{
            transform: rotate(90deg);
        }}
    </style>
    <script>
        function toggleReferenceText(id) {{
            var content = document.getElementById('ref-content-' + id);
            var arrow = document.getElementById('ref-arrow-' + id);

            if (content.classList.contains('expanded')) {{
                content.classList.remove('expanded');
                arrow.classList.remove('expanded');
            }} else {{
                content.classList.add('expanded');
                arrow.classList.add('expanded');
            }}
        }}

        function toggleProtocol(id) {{
            var content = document.getElementById('protocol-content-' + id);
            var arrow = document.getElementById('protocol-arrow-' + id);

            if (content.classList.contains('expanded')) {{
                content.classList.remove('expanded');
                arrow.classList.remove('expanded');
            }} else {{
                content.classList.add('expanded');
                arrow.classList.add('expanded');
            }}
        }}
    </script>
</head>
<body>
""")

    # Header
    html_parts.append(f"""
    <div class="header">
        <h1>LAJ Evaluation Report: {testid}</h1>
        <p>Test Run ID: {results.get('testRunId', 'N/A')}</p>
        <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    </div>
""")

    # Parameters
    html_parts.append("""
    <div class="parameters">
        <h2>Evaluation Parameters</h2>
        <table>
""")

    for key, value in parameters.items():
        html_parts.append(f"            <tr><td>{key.replace('_', ' ').title()}</td><td>{value}</td></tr>\n")

    # Add duration row
    html_parts.append(f"            <tr><td>Duration</td><td>{duration_str}</td></tr>\n")

    html_parts.append("""
        </table>
    </div>
""")

    # Process each data item
    for item_idx, item in enumerate(data):
        reference_text = item.get("text", "")
        answer_types = item.get("answer_types", {})

        # Show reference text if available
        if reference_text:
            html_parts.append(f"""
    <div class="category-section">
        <div class="reference-text-container" onclick="toggleReferenceText({item_idx})">
            <div class="reference-text-header">
                <span class="toggle-arrow" id="ref-arrow-{item_idx}">▶</span>
                Reference Text {item_idx + 1} (click to expand/collapse)
            </div>
            <div class="reference-text-content" id="ref-content-{item_idx}">
                {reference_text}
            </div>
        </div>
    </div>
""")

        # Show protocol prompts (only once, for the first item)
        if item_idx == 0:
            html_parts.append(f"""
    <div class="category-section">
        <div class="reference-text-container" onclick="toggleProtocol(0)">
            <div class="reference-text-header">
                <span class="toggle-arrow" id="protocol-arrow-0">▶</span>
                Prompt Protocol: {protocol_name} (click to expand/collapse)
            </div>
            <div class="reference-text-content" id="protocol-content-0">
                <h4>Correctness Prompt:</h4>
                <pre style="white-space: pre-wrap; background-color: #f8f8f8; padding: 10px; border-radius: 3px;">{correctness_prompt}</pre>
                <h4>Relevance Prompt:</h4>
                <pre style="white-space: pre-wrap; background-color: #f8f8f8; padding: 10px; border-radius: 3px;">{relevance_prompt}</pre>
            </div>
        </div>
    </div>
""")

        # Process each answer type category
        for category, category_data in answer_types.items():
            html_parts.append(f"""
    <div class="category-section">
        <div class="category-header">
            <h2>{category.replace('_', ' ').title()}</h2>
        </div>
""")

            questions_list = category_data.get("questions", [])

            for q_group in questions_list:
                for question_type, questions in q_group.items():
                    html_parts.append(f"        <h3>{question_type.title()} Questions</h3>\n")

                    for q_item in questions:
                        # Extract question and answer
                        position_keys = ["beginning", "middle", "end"]
                        question = None
                        answer = None
                        position = None

                        for pos in position_keys:
                            if pos in q_item:
                                position = pos
                                question = q_item[pos]
                                answer = q_item.get("answer", "")
                                break

                        if question is None:
                            continue

                        html_parts.append(f"""
        <div class="question-block">
            <div class="question-text">Question ({position}): {question}</div>
            <div class="answer-text">Answer: {answer}</div>
""")

                        # Check if skipped
                        if q_item.get("skipped", False):
                            reason = q_item.get("skip_reason", "unknown")
                            html_parts.append(f'            <p class="skipped">Skipped: {reason}</p>\n')
                        else:
                            # Calculate statistics
                            evaluations = q_item.get("evaluations", [])
                            stats = calculate_statistics(evaluations)

                            # Display statistics table
                            html_parts.append("""
            <table class="stats-table">
                <tr>
                    <th>Metric</th>
                    <th>Mean</th>
                    <th>Std Dev</th>
                    <th>Valid Trials</th>
                    <th>Failed Trials</th>
                </tr>
                <tr>
                    <td>Correctness</td>
""")
                            if stats["correctness_mean"] is not None:
                                html_parts.append(f"                    <td>{stats['correctness_mean']:.2f}</td>\n")
                                html_parts.append(f"                    <td>{stats['correctness_std']:.2f}</td>\n")
                            else:
                                html_parts.append("                    <td>N/A</td>\n")
                                html_parts.append("                    <td>N/A</td>\n")

                            html_parts.append(f"                    <td>{stats['num_valid']}</td>\n")
                            html_parts.append(f"                    <td>{stats['num_failed']}</td>\n")
                            html_parts.append("""
                </tr>
                <tr>
                    <td>Relevance</td>
""")
                            if stats["relevance_mean"] is not None:
                                html_parts.append(f"                    <td>{stats['relevance_mean']:.2f}</td>\n")
                                html_parts.append(f"                    <td>{stats['relevance_std']:.2f}</td>\n")
                            else:
                                html_parts.append("                    <td>N/A</td>\n")
                                html_parts.append("                    <td>N/A</td>\n")

                            html_parts.append(f"                    <td>{stats['num_valid']}</td>\n")
                            html_parts.append(f"                    <td>{stats['num_failed']}</td>\n")
                            html_parts.append("""
                </tr>
            </table>
""")

                            # Generate parallel coordinates plot
                            if stats["num_valid"] > 0:
                                plot_html = create_parallel_coordinates_plot(evaluations, question, answer)
                                html_parts.append(f"""
            <div class="plot-container">
                {plot_html}
            </div>
""")

                        html_parts.append("        </div>\n")

            html_parts.append("    </div>\n")

    html_parts.append("""
</body>
</html>
""")

    # Write to file
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(''.join(html_parts))
        print(f"Report generated: {output_file}")
    except Exception as e:
        print(f"Error writing report file: {e}", file=sys.stderr)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Generate HTML reports from LAJ evaluation results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python laj_report.py                              # Latest completion from default_testset
  python laj_report.py --testset experiments        # Latest completion from experiments collection
  python laj_report.py --test-run-id abc123def456   # Specific test run by ID
  python laj_report.py --all                        # Generate reports for all completions
  python laj_report.py --all --testset experiments  # Generate reports for all in experiments collection
  python laj_report.py --output-file my_report.html # Custom output file (single report only)
        """
    )

    parser.add_argument("--testset", type=str, default="default_testset",
                       help="Test set collection name (default: default_testset)")
    parser.add_argument("--test-run-id", type=str,
                       help="Specific test run ID to report on (default: latest)")
    parser.add_argument("--all", action="store_true",
                       help="Generate reports for all completion records in the database")
    parser.add_argument("--mongo-uri", type=str, default="mongodb://localhost:27017/",
                       help="MongoDB connection URI (default: mongodb://localhost:27017/)")
    parser.add_argument("--output-file", type=str,
                       help="Output HTML file path (default: laj_report_<testRunId>.html)")

    args = parser.parse_args()

    # Connect to MongoDB
    try:
        client = MongoClient(args.mongo_uri)
        db = client["LAJ"]
        collection = db[args.testset]
        print(f"Connected to MongoDB: LAJ.{args.testset}")
    except Exception as e:
        print(f"Error connecting to MongoDB: {e}", file=sys.stderr)
        sys.exit(1)

    # Check for conflicting arguments
    if args.all and args.test_run_id:
        print("Error: Cannot use --all and --test-run-id together", file=sys.stderr)
        sys.exit(1)

    if args.all and args.output_file:
        print("Error: Cannot use --all and --output-file together", file=sys.stderr)
        sys.exit(1)

    # Create reports directory if it doesn't exist
    reports_dir = "reports"
    if not os.path.exists(reports_dir):
        os.makedirs(reports_dir)
        print(f"Created directory: {reports_dir}")

    # Handle --all flag
    if args.all:
        print("Fetching all completion records...")
        completions = get_all_completions(collection)
        if not completions:
            print(f"Error: No completion records found in collection: {args.testset}", file=sys.stderr)
            sys.exit(1)

        print(f"Found {len(completions)} completion record(s)")
        print()

        for idx, completion in enumerate(completions, 1):
            test_run_id = completion.get("testRunId", "unknown")
            results = completion.get("results", {})
            parameters = results.get("parameters", {})
            testid = parameters.get("testid", test_run_id)
            print(f"[{idx}/{len(completions)}] Processing test run ID: {test_run_id} (testid: {testid})")

            output_file = os.path.join(reports_dir, f"laj_report_{testid}.html")

            try:
                generate_html_report(completion, output_file)
            except Exception as e:
                print(f"  Error generating report for {test_run_id}: {e}", file=sys.stderr)
                continue

        print()
        print(f"Successfully generated {len(completions)} report(s) in {reports_dir}/")

    else:
        # Get single completion record
        if args.test_run_id:
            print(f"Fetching completion for test run ID: {args.test_run_id}")
            completion = get_completion_by_test_run_id(collection, args.test_run_id)
            if not completion:
                print(f"Error: No completion found for test run ID: {args.test_run_id}", file=sys.stderr)
                sys.exit(1)
        else:
            print("Fetching latest completion...")
            completion = get_latest_completion(collection)
            if not completion:
                print(f"Error: No completion records found in collection: {args.testset}", file=sys.stderr)
                sys.exit(1)

        test_run_id = completion.get("testRunId", "unknown")
        results = completion.get("results", {})
        parameters = results.get("parameters", {})
        testid = parameters.get("testid", test_run_id)
        print(f"Processing test run ID: {test_run_id} (testid: {testid})")

        # Determine output filename
        if args.output_file:
            output_file = args.output_file
        else:
            output_file = os.path.join(reports_dir, f"laj_report_{testid}.html")

        # Generate report
        generate_html_report(completion, output_file)


if __name__ == "__main__":
    main()
