"""
LAJ Summary Report Generator

Creates summary HTML reports from individual LAJ evaluation reports.
Organizes data by model, temperature, and protocol with parallel coordinate visualizations.
"""

import argparse
import os
import re
import json
from typing import Dict, List, Any, Optional
from collections import defaultdict
from html.parser import HTMLParser
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import io
import base64


class ReportDataExtractor(HTMLParser):
    """Parser to extract evaluation data from LAJ HTML reports"""

    def __init__(self):
        super().__init__()
        self.in_question = False
        self.in_answer = False
        self.in_table = False
        self.in_tr = False
        self.in_td = False
        self.td_count = 0
        self.current_question = None
        self.current_answer = None
        self.current_row = []
        self.questions = []
        self.current_question_data = None
        self.collect_text = False
        self.text_buffer = ""
        self.in_category_header = False
        self.current_category = None

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)

        # Detect category header
        if tag == 'div' and attrs_dict.get('class') == 'category-header':
            self.in_category_header = True

        # Detect h2 inside category header
        if tag == 'h2' and self.in_category_header:
            self.text_buffer = ""

        # Detect question text
        if tag == 'div' and attrs_dict.get('class') == 'question-text':
            self.in_question = True
            self.text_buffer = ""
            if self.current_question_data:
                self.questions.append(self.current_question_data)
            self.current_question_data = {
                'category': self.current_category,
                'question': '',
                'answer': '',
                'evaluations': []
            }

        # Detect answer text
        if tag == 'div' and attrs_dict.get('class') == 'answer-text':
            self.in_answer = True
            self.text_buffer = ""

        # Detect data table
        if tag == 'table':
            style = attrs_dict.get('style', '')
            if 'border-collapse: collapse' in style and self.current_question_data:
                self.in_table = True

        if self.in_table:
            if tag == 'tr':
                self.in_tr = True
                self.current_row = []
                self.td_count = 0
            elif tag == 'td':
                self.in_td = True
                self.text_buffer = ""

    def handle_endtag(self, tag):
        if tag == 'h2' and self.in_category_header:
            # Extract category from h2 text like "Correct Relevant"
            category_text = self.text_buffer.strip()
            # Convert "Correct Relevant" to "correct_relevant"
            self.current_category = category_text.lower().replace(' ', '_')

        if tag == 'div':
            if self.in_category_header:
                self.in_category_header = False
            elif self.in_question:
                self.in_question = False
                self.current_question_data['question'] = self.text_buffer.strip()
            elif self.in_answer:
                self.in_answer = False
                # Extract answer from "Answer: <text>"
                answer_text = self.text_buffer.strip()
                if answer_text.startswith('Answer:'):
                    answer_text = answer_text[7:].strip()
                self.current_question_data['answer'] = answer_text

        if self.in_table:
            if tag == 'td':
                self.in_td = False
                self.current_row.append(self.text_buffer.strip())
                self.td_count += 1
            elif tag == 'tr' and self.in_tr:
                self.in_tr = False
                # Skip header row and rows with fewer than 4 columns
                if len(self.current_row) >= 4 and self.current_row[0] != 'Trial':
                    try:
                        trial = int(self.current_row[0])
                        correctness = int(self.current_row[1])
                        relevance = int(self.current_row[2])
                        explanation = self.current_row[3]

                        self.current_question_data['evaluations'].append({
                            'trial': trial,
                            'correctness': {'score': correctness},
                            'relevance': {'score': relevance},
                            'explanation': explanation
                        })
                    except (ValueError, IndexError):
                        pass
            elif tag == 'table':
                self.in_table = False

    def handle_data(self, data):
        if self.in_question or self.in_answer or self.in_td:
            self.text_buffer += data
        # Always collect text when in category header (for h2 content)
        elif self.in_category_header:
            self.text_buffer += data

    def get_questions(self):
        # Add final question if any
        if self.current_question_data:
            self.questions.append(self.current_question_data)
        return self.questions


def parse_testid(filename: str) -> Optional[Dict[str, str]]:
    """
    Parse testid from filename to extract model, temperature, trials, protocol.
    Format: laj_report_{base}-{model}-{temp}-{trials}-{protocol}-{timestamp}.html
    """
    # Extract testid from filename
    match = re.match(r'laj_report_(.+)\.html$', filename)
    if not match:
        return None

    testid = match.group(1)

    # Parse testid components
    # Format: {base}-{model}-{temp}-{trials}-{protocol}-{timestamp}
    parts = testid.split('-')
    if len(parts) < 6:
        return None

    # Last part is timestamp (14 digits)
    # Second to last is protocol
    # Third to last is trials
    # Fourth to last is temp
    # Everything before that is model (may contain dashes)
    # First part(s) before model is base

    timestamp = parts[-1]
    protocol = parts[-2]
    trials = parts[-3]
    temp = parts[-4]

    # Model could be multiple parts (e.g., llama318b)
    # Base could also be multiple parts
    # We need to find where base ends and model begins
    # For now, assume base is first part, rest is model
    remaining = parts[:-4]
    if len(remaining) < 2:
        return None

    base = remaining[0]
    model = '-'.join(remaining[1:])

    return {
        'base': base,
        'model': model,
        'temperature': temp,
        'trials': trials,
        'protocol': protocol,
        'timestamp': timestamp,
        'testid': testid
    }


def extract_data_from_html(filepath: str) -> Optional[List[Dict[str, Any]]]:
    """Extract evaluation data from an HTML report file"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()

        parser = ReportDataExtractor()
        parser.feed(content)

        questions = parser.get_questions()
        if questions:
            return questions

        return None
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None


def collect_reports(reports_dir: str) -> List[Dict[str, Any]]:
    """
    Collect and parse all LAJ reports from the specified directory.
    Returns list of dicts with testid metadata and evaluation data.
    """
    reports = []

    if not os.path.isdir(reports_dir):
        print(f"Error: {reports_dir} is not a directory")
        return reports

    files = [f for f in os.listdir(reports_dir) if f.startswith('laj_report_') and f.endswith('.html')]

    for filename in files:
        filepath = os.path.join(reports_dir, filename)

        # Parse testid from filename
        testid_info = parse_testid(filename)
        if not testid_info:
            print(f"Warning: Could not parse testid from {filename}")
            continue

        # Extract evaluation data
        eval_data = extract_data_from_html(filepath)
        if not eval_data:
            print(f"Warning: Could not extract data from {filename}")
            continue

        reports.append({
            'filename': filename,
            'testid_info': testid_info,
            'evaluation_data': eval_data
        })

    return reports


def organize_data(reports: List[Dict[str, Any]]) -> tuple:
    """
    Organize reports into nested structure:
    model -> temperature -> protocol -> question_type -> questions
    Returns tuple of (organized_data, report_tracking)
    """
    organized = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    # Track which report files contributed to each cell
    report_tracking = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(set))))

    for report in reports:
        info = report['testid_info']
        questions = report['evaluation_data']  # Now a list of questions
        filename = report['filename']

        model = info['model']
        temp = info['temperature']
        protocol = info['protocol']

        # Group questions by category (answer type)
        for question in questions:
            category = question.get('category')
            if category:
                organized[model][temp][protocol][category].append(question)
                report_tracking[model][temp][protocol][category].add(filename)

    return organized, report_tracking


def create_small_parallel_coordinates_plot(questions: List[Dict[str, Any]]) -> tuple:
    """
    Create a small parallel coordinates plot for the given questions.
    Returns tuple of (base64-encoded PNG image, trial count).
    """
    if not questions:
        return "", 0

    # Collect all valid evaluations from all questions
    all_correctness = []
    all_relevance = []

    for question in questions:
        if 'evaluations' not in question:
            continue

        valid_evals = [e for e in question['evaluations']
                      if e.get('correctness') and e.get('relevance')]

        for eval_data in valid_evals:
            all_correctness.append(eval_data['correctness']['score'])
            all_relevance.append(eval_data['relevance']['score'])

    trial_count = len(all_correctness)

    if not all_correctness:
        return "", 0

    # Create small plot (1.5x1.125 inches - 50% larger than 1x0.75)
    fig, ax = plt.subplots(figsize=(1.5, 1.125))

    # Plot lines
    for i in range(len(all_correctness)):
        ax.plot([0, 1], [all_correctness[i], all_relevance[i]],
               'o-', color='darkblue', linewidth=0.5, markersize=2, alpha=0.6)

    # Set labels and limits
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(0.5, 5.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Correctness', 'Relevance'], fontsize=6)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_yticklabels(['1', '2', '3', '4', '5'], fontsize=6)
    ax.grid(True, alpha=0.3, linewidth=0.5)

    plt.tight_layout()

    # Convert to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()

    return img_base64, trial_count


def generate_html_summary(organized_data: Dict[str, Any], report_tracking: Dict[str, Any], output_file: str):
    """Generate HTML summary report"""

    # Load protocol order from prompt_protocols.json
    protocol_order = []
    try:
        protocol_file = "experiments/prompt_protocols.json"
        if os.path.exists(protocol_file):
            with open(protocol_file, 'r', encoding='utf-8') as f:
                protocols_config = json.load(f)
                protocol_order = list(protocols_config.keys())
    except Exception as e:
        print(f"Warning: Could not load protocol order from {protocol_file}: {e}")

    # Get all unique protocols and answer types
    all_protocols = set()
    all_answer_types = ['correct_relevant', 'correct_irrelevant',
                       'incorrect_relevant', 'incorrect_irrelevant']

    for model_data in organized_data.values():
        for temp_data in model_data.values():
            all_protocols.update(temp_data.keys())

    # Use protocol order from file, fallback to alphabetical sort
    if protocol_order:
        protocols = [p for p in protocol_order if p in all_protocols]
    else:
        protocols = sorted(all_protocols)

    # Start building HTML
    html_parts = []

    html_parts.append("""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>LAJ Summary Report</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 20px;
        }
        h1 {
            color: #333;
        }
        h2 {
            color: #555;
            margin-top: 30px;
        }
        table {
            border-collapse: collapse;
            margin: 20px 0;
            width: 100%;
        }
        th, td {
            border: 1px solid #ccc;
            padding: 8px;
            text-align: center;
        }
        th {
            background-color: #f0f0f0;
            font-weight: bold;
        }
        .protocol-group {
            background-color: #e8e8e8;
        }
        .temp-header {
            background-color: #f8f8f8;
            font-weight: bold;
            text-align: center;
        }
        td {
            padding: 0;
        }
        img {
            display: block;
            margin: 0;
            cursor: context-menu;
        }
        .context-menu {
            position: absolute;
            background: white;
            border: 1px solid #ccc;
            box-shadow: 2px 2px 5px rgba(0,0,0,0.2);
            padding: 5px 0;
            display: none;
            z-index: 1000;
        }
        .context-menu div {
            padding: 8px 20px;
            cursor: pointer;
        }
        .context-menu div:hover {
            background-color: #f0f0f0;
        }
        .context-menu a {
            color: #0066cc;
            text-decoration: none;
            display: block;
        }
        .context-menu a:hover {
            text-decoration: underline;
        }
    </style>
    <script>
        let contextMenu = null;

        function showContextMenu(event, reports) {
            event.preventDefault();

            // Remove existing menu if any
            if (contextMenu) {
                contextMenu.remove();
            }

            // Create new menu
            contextMenu = document.createElement('div');
            contextMenu.className = 'context-menu';
            contextMenu.style.left = event.pageX + 'px';
            contextMenu.style.top = event.pageY + 'px';

            // Add report list
            reports.forEach(report => {
                const item = document.createElement('div');
                const link = document.createElement('a');
                link.href = './' + report;
                link.textContent = report;
                item.appendChild(link);
                contextMenu.appendChild(item);
            });

            document.body.appendChild(contextMenu);
            contextMenu.style.display = 'block';

            // Close menu on click anywhere
            document.addEventListener('click', closeContextMenu);
        }

        function closeContextMenu() {
            if (contextMenu) {
                contextMenu.remove();
                contextMenu = null;
            }
            document.removeEventListener('click', closeContextMenu);
        }
    </script>
</head>
<body>
    <h1>LAJ Summary Report</h1>
""")

    # Generate tables for each model
    for model in sorted(organized_data.keys()):
        html_parts.append(f"    <h2>Model: {model}</h2>\n")
        html_parts.append("    <table>\n")

        # Header row with protocol groups
        html_parts.append("        <tr>\n")
        html_parts.append("            <th>Temperature</th>\n")
        for protocol in protocols:
            html_parts.append(f"            <th colspan=\"4\" class=\"protocol-group\">{protocol}</th>\n")
        html_parts.append("        </tr>\n")

        # Sub-header row with answer types
        html_parts.append("        <tr>\n")
        html_parts.append("            <th></th>\n")
        for protocol in protocols:
            for answer_type in all_answer_types:
                # Convert to title case (e.g., "correct_relevant" -> "Correct Relevant")
                label = answer_type.replace('_', ' ').title()
                html_parts.append(f"            <th>{label}</th>\n")
        html_parts.append("        </tr>\n")

        # Data rows for each temperature
        model_data = organized_data[model]
        for temp in sorted(model_data.keys()):
            html_parts.append("        <tr>\n")
            html_parts.append(f"            <td class=\"temp-header\">{temp}</td>\n")

            temp_data = model_data[temp]
            for protocol in protocols:
                if protocol in temp_data:
                    protocol_data = temp_data[protocol]
                    for answer_type in all_answer_types:
                        if answer_type in protocol_data:
                            questions = protocol_data[answer_type]
                            img_base64, trial_count = create_small_parallel_coordinates_plot(questions)
                            if img_base64:
                                # Get report filenames for this cell
                                report_files = sorted(report_tracking[model][temp][protocol][answer_type])
                                # Escape the JSON properly for HTML attribute
                                reports_json = json.dumps(report_files).replace('"', '&quot;')
                                html_parts.append(f"            <td><img src=\"data:image/png;base64,{img_base64}\" alt=\"{answer_type}\" title=\"Total trials: {trial_count}\" oncontextmenu=\"showContextMenu(event, {reports_json}); return false;\"></td>\n")
                            else:
                                html_parts.append("            <td>-</td>\n")
                        else:
                            html_parts.append("            <td>-</td>\n")
                else:
                    # No data for this protocol
                    for _ in all_answer_types:
                        html_parts.append("            <td>-</td>\n")

            html_parts.append("        </tr>\n")

        html_parts.append("    </table>\n")

    html_parts.append("</body>\n</html>")

    # Write to file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(''.join(html_parts))

    print(f"Summary report written to {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Generate LAJ summary report from individual reports')
    parser.add_argument('--reports-dir', type=str, default='reports',
                       help='Directory containing individual LAJ reports (default: reports)')
    parser.add_argument('--output-file', type=str, default='laj_summary_report.html',
                       help='Output HTML file path (default: laj_summary_report.html)')

    args = parser.parse_args()

    print(f"Collecting reports from {args.reports_dir}...")
    reports = collect_reports(args.reports_dir)
    print(f"Found {len(reports)} valid reports")

    if not reports:
        print("No reports to process")
        return

    print("Organizing data...")
    organized_data, report_tracking = organize_data(reports)

    print("Generating summary report...")
    generate_html_summary(organized_data, report_tracking, args.output_file)


if __name__ == "__main__":
    main()
