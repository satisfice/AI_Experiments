"""
MongoDB Collection HTML Report Generator

A Flask-based web application that generates HTML reports from MongoDB collections
with configurable columns and nested data display. Supports real-time refresh
and custom column configuration via JSON.

Dependencies:
    - flask: Web framework
    - pymongo: MongoDB driver
    - datetime: For timestamp handling
    - json: For configuration handling

Usage:
    python mongo_report.py

Then navigate to http://localhost:5000 to view reports.

Author: Generated for logged_requests project
"""

from flask import Flask, render_template, request, jsonify, redirect, url_for
from pymongo import MongoClient
from datetime import datetime
import json
import os
from bson import ObjectId

app = Flask(__name__)

# Default configuration
DEFAULT_CONFIG = {
    "mongo_uri": "mongodb://localhost:27017/",
    "database": "HTTP_logging",
    "collection": "ollama",
    "page_size": 100,
    "columns": [
        {"name": "Inserted Time", "field": "_id", "type": "timestamp"},
        {"name": "Test Set", "field": "metadata.meta.header.testSet", "type": "string"},
        {"name": "Test Step", "field": "metadata.meta.header.testStep", "type": "string"},
        {"name": "Prompt", "field": "metadata.kwargs.json.prompt", "type": "string"},
        {"name": "Response", "field": "content.response", "type": "string"}
    ]
}

# Configuration storage file
CONFIG_STORAGE_FILE = "saved_configurations.json"

class MongoReporter:
    """
    MongoDB collection reporter that generates HTML reports with configurable columns.
    """

    def __init__(self, config=None):
        """
        Initialize the MongoDB reporter.

        Args:
            config (dict, optional): Configuration dictionary containing mongo_uri,
                                   database, collection, and columns settings.
        """
        self.config = config or DEFAULT_CONFIG
        self.client = MongoClient(self.config["mongo_uri"])
        self.db = self.client[self.config["database"]]
        self.collection = self.db[self.config["collection"]]

    def get_nested_value(self, doc, field_path):
        """
        Get a nested value from a document using dot notation and array indexing.

        Args:
            doc (dict): MongoDB document
            field_path (str): Dot-separated field path with optional array indices
                             (e.g., "metadata.meta.header.testSet" or "choices[0].message.content")

        Returns:
            The value at the specified path, or None if not found
        """
        if field_path == "_id" and hasattr(doc.get("_id"), "generation_time"):
            return doc["_id"].generation_time

        keys = field_path.split(".")
        value = doc

        for key in keys:
            # Check if key contains array index notation like "choices[0]"
            if '[' in key and key.endswith(']'):
                # Extract the base key and index
                bracket_pos = key.index('[')
                base_key = key[:bracket_pos]
                index_str = key[bracket_pos+1:-1]

                try:
                    index = int(index_str)
                except ValueError:
                    return None

                # Navigate to the array
                if isinstance(value, dict) and base_key in value:
                    value = value[base_key]
                else:
                    return None

                # Access the array element
                if isinstance(value, list) and 0 <= index < len(value):
                    value = value[index]
                else:
                    return None
            elif isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return None

        return value

    def format_value(self, value, value_type):
        """
        Format a value based on its type.

        Args:
            value: The value to format
            value_type (str): The type of formatting to apply

        Returns:
            Formatted string representation of the value
        """
        if value is None:
            return "N/A"

        if value_type == "timestamp":
            if isinstance(value, datetime):
                return value.strftime("%Y-%m-%d %H:%M:%S UTC")
            return str(value)

        if value_type == "json":
            # Pretty-print JSON data
            try:
                if isinstance(value, str):
                    # If it's a string, try to parse it as JSON first
                    json_obj = json.loads(value)
                else:
                    # If it's already a dict/list, use it directly
                    json_obj = value

                # Format with indentation, escape HTML
                json_str = json.dumps(json_obj, indent=2)
                # Wrap in pre tag to preserve formatting
                return f'<pre style="margin: 0; white-space: pre-wrap;">{json_str}</pre>'
            except (json.JSONDecodeError, TypeError):
                # If not valid JSON, fall back to string representation
                return str(value)

        if value_type == "string":
            str_value = str(value)
            # Convert newlines to paragraph tags for HTML display
            if '\n' in str_value:
                # Split by newlines, wrap each part in <p> tags, and join
                paragraphs = str_value.split('\n')
                # Filter out empty paragraphs and wrap non-empty ones
                formatted_paragraphs = [f'<p>{p.strip()}</p>' for p in paragraphs if p.strip()]
                return ''.join(formatted_paragraphs)
            return str_value

        return str(value)

    def serialize_document(self, doc):
        """
        Convert MongoDB document to JSON-serializable format.

        Args:
            doc (dict): MongoDB document

        Returns:
            dict: JSON-serializable document
        """
        if doc is None:
            return None

        serialized = {}
        for key, value in doc.items():
            if isinstance(value, ObjectId):
                serialized[key] = str(value)
            elif isinstance(value, datetime):
                serialized[key] = value.isoformat()
            elif isinstance(value, dict):
                serialized[key] = self.serialize_document(value)
            elif isinstance(value, list):
                serialized[key] = [self.serialize_document(item) if isinstance(item, dict) else
                                 str(item) if isinstance(item, ObjectId) else item for item in value]
            else:
                serialized[key] = value
        return serialized

    def get_collection_data(self, limit=None):
        """
        Retrieve data from the MongoDB collection.

        Args:
            limit (int): Maximum number of documents to retrieve.
                        If None, uses the configured page_size.

        Returns:
            list: List of formatted document data
        """
        try:
            if limit is None:
                limit = self.config.get("page_size", 100)
            documents = list(self.collection.find().limit(limit).sort("_id", -1))

            formatted_data = []
            for doc in documents:
                row = {}
                for col in self.config["columns"]:
                    raw_value = self.get_nested_value(doc, col["field"])
                    row[col["name"]] = self.format_value(raw_value, col["type"])

                # Add the full document for nested display
                row["_full_document"] = self.serialize_document(doc)
                formatted_data.append(row)

            return formatted_data

        except Exception as e:
            print(f"Error retrieving collection data: {e}")
            return []

    def get_collection_stats(self):
        """
        Get basic statistics about the collection.

        Returns:
            dict: Collection statistics
        """
        try:
            count = self.collection.count_documents({})
            return {
                "total_documents": count,
                "collection_name": self.config["collection"],
                "database_name": self.config["database"]
            }
        except Exception as e:
            print(f"Error getting collection stats: {e}")
            return {"error": str(e)}

# Global reporter instance
reporter = MongoReporter()
current_config_name = None  # Track the currently loaded configuration name

def load_saved_configurations():
    """Load saved configurations from file."""
    if os.path.exists(CONFIG_STORAGE_FILE):
        try:
            with open(CONFIG_STORAGE_FILE, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading saved configurations: {e}")
            return {}
    return {}

def save_configurations(configs):
    """Save configurations to file."""
    try:
        with open(CONFIG_STORAGE_FILE, 'w') as f:
            json.dump(configs, f, indent=2)
        return True
    except Exception as e:
        print(f"Error saving configurations: {e}")
        return False

def find_matching_config_name(config):
    """Find if the current config matches any saved configuration."""
    saved_configs = load_saved_configurations()
    for name, saved_config in saved_configs.items():
        if saved_config == config:
            return name
    return None

@app.route('/')
def index():
    """Main report page."""
    limit = request.args.get('limit', type=int)
    data = reporter.get_collection_data(limit)
    stats = reporter.get_collection_stats()
    config = reporter.config
    saved_configs = load_saved_configurations()

    # Determine current config name
    global current_config_name
    if current_config_name is None:
        current_config_name = find_matching_config_name(config)

    return render_template('report.html',
                         data=data,
                         stats=stats,
                         config=config,
                         saved_configs=saved_configs,
                         current_config_name=current_config_name,
                         current_limit=limit or config.get("page_size", 100))

@app.route('/api/refresh')
def api_refresh():
    """API endpoint to refresh data."""
    limit = request.args.get('limit', reporter.config.get("page_size", 100), type=int)
    data = reporter.get_collection_data(limit)
    stats = reporter.get_collection_stats()

    return jsonify({
        "data": data,
        "stats": stats,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

@app.route('/api/document/<int:index>')
def api_document_detail(index):
    """API endpoint to get full document details."""
    try:
        # Retrieve enough documents to include the requested index
        data = reporter.get_collection_data(limit=index + 1)
        if not data:
            return jsonify({"error": "No documents found"}), 404

        if 0 <= index < len(data):
            document = data[index]["_full_document"]
            return jsonify(document)

        return jsonify({"error": f"Document index {index} out of range (0-{len(data)-1})"}), 404
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500

@app.route('/api/databases')
def api_databases():
    """API endpoint to get list of available databases."""
    try:
        client = MongoClient(reporter.config["mongo_uri"])
        databases = client.list_database_names()
        # Filter out system databases and sort alphabetically
        databases = sorted([db for db in databases if db not in ['admin', 'local', 'config']])
        return jsonify({"databases": databases})
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500

@app.route('/api/collections/<database>')
def api_collections(database):
    """API endpoint to get list of collections in a database."""
    try:
        client = MongoClient(reporter.config["mongo_uri"])
        db = client[database]
        collections = sorted(db.list_collection_names())
        return jsonify({"collections": collections})
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500

@app.route('/api/switch-source', methods=['POST'])
def switch_source():
    """Switch database and/or collection without changing full config."""
    try:
        data = request.json
        database = data.get('database')
        collection = data.get('collection')

        global reporter, current_config_name

        # Create new config with updated database/collection
        new_config = reporter.config.copy()
        if database:
            new_config['database'] = database
        if collection:
            new_config['collection'] = collection

        # Update reporter
        reporter = MongoReporter(new_config)
        current_config_name = None  # Config changed, mark as unsaved

        return jsonify({"success": True, "message": "Source switched successfully"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@app.route('/config')
def config_page():
    """Configuration page."""
    return render_template('config.html', config=reporter.config)

@app.route('/config', methods=['POST'])
def update_config():
    """Update configuration."""
    try:
        new_config = request.json
        global reporter, current_config_name
        reporter = MongoReporter(new_config)
        current_config_name = None  # Config changed, mark as unsaved
        return jsonify({"success": True, "message": "Configuration updated successfully"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@app.route('/api/configurations', methods=['GET'])
def get_configurations():
    """Get all saved configurations."""
    configs = load_saved_configurations()
    return jsonify(configs)

@app.route('/api/configurations/<config_name>', methods=['GET'])
def get_configuration(config_name):
    """Get a specific configuration."""
    configs = load_saved_configurations()
    if config_name in configs:
        return jsonify(configs[config_name])
    return jsonify({"error": "Configuration not found"}), 404

@app.route('/api/configurations/<config_name>', methods=['POST'])
def save_configuration(config_name):
    """Save or update a configuration."""
    try:
        config_data = request.json
        configs = load_saved_configurations()
        configs[config_name] = config_data

        if save_configurations(configs):
            return jsonify({"success": True, "message": f"Configuration '{config_name}' saved successfully"})
        else:
            return jsonify({"success": False, "error": "Failed to save configuration"}), 500
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@app.route('/api/configurations/<config_name>', methods=['DELETE'])
def delete_configuration(config_name):
    """Delete a configuration."""
    try:
        configs = load_saved_configurations()
        if config_name not in configs:
            return jsonify({"error": "Configuration not found"}), 404

        del configs[config_name]

        if save_configurations(configs):
            return jsonify({"success": True, "message": f"Configuration '{config_name}' deleted successfully"})
        else:
            return jsonify({"success": False, "error": "Failed to delete configuration"}), 500
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@app.route('/api/configurations/<old_name>/rename/<new_name>', methods=['POST'])
def rename_configuration(old_name, new_name):
    """Rename a configuration."""
    try:
        configs = load_saved_configurations()

        if old_name not in configs:
            return jsonify({"error": "Configuration not found"}), 404

        if new_name in configs:
            return jsonify({"error": "A configuration with that name already exists"}), 400

        configs[new_name] = configs[old_name]
        del configs[old_name]

        if save_configurations(configs):
            return jsonify({"success": True, "message": f"Configuration renamed from '{old_name}' to '{new_name}'"})
        else:
            return jsonify({"success": False, "error": "Failed to rename configuration"}), 500
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@app.route('/api/configurations/<config_name>/load', methods=['POST'])
def load_configuration(config_name):
    """Load a saved configuration as the active configuration."""
    try:
        configs = load_saved_configurations()

        if config_name not in configs:
            return jsonify({"error": "Configuration not found"}), 404

        config_data = configs[config_name]
        global reporter, current_config_name
        reporter = MongoReporter(config_data)
        current_config_name = config_name  # Track the loaded config name

        return jsonify({"success": True, "message": f"Configuration '{config_name}' loaded successfully"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    app.run(debug=True, host='0.0.0.0', port=5000)