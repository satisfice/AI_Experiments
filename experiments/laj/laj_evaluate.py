"""
LLM Answer Quality Evaluator

This application uses local Ollama LLMs to evaluate the quality of answers
relative to questions. It processes JSON input files with reference texts,
questions, and answers, then outputs correctness and relevance scores.

The evaluator runs multiple trials per question and logs all API interactions
to MongoDB via the logged_requests library.

Dependencies:
    - logged_requests: Local HTTP request logger
    - requests: For direct Ollama API calls
    - argparse: CLI argument parsing
    - json: JSON processing

Usage:
    python evaluate.py input.json --model llama3.1:8b --temperature 0.8 --trials 3 --protocol soft
    python evaluate.py input.json --cycle --trials 3

Author: Created with Claude Code
"""

import argparse
import json
import sys
import os
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional
import requests
import pickle
import uuid
from pymongo import MongoClient
from logged_requests import loggedRequests


class OllamaClient:
    """
    Client for interacting with local Ollama API using logged_requests.

    This class wraps the Ollama API endpoints and logs all interactions
    to MongoDB for analysis and debugging purposes.

    Attributes:
        base_url (str): Ollama API base URL
        logger (loggedRequests): Request logger instance
        model (str): Model name to use for completions
        temperature (float): Sampling temperature
    """

    def __init__(self, model: str, temperature: float, thinking_mode: bool = False, log_name: str = "ollama_evaluations"):
        """
        Initialize the Ollama client.

        Args:
            model: Name of the Ollama model to use
            temperature: Sampling temperature (0.0 to 1.0)
            thinking_mode: Enable thinking mode for compatible models
            log_name: MongoDB collection name for logging
        """
        self.base_url = "http://localhost:11434"
        self.logger = loggedRequests(logName=log_name, caching=False, logResponse=True, vcrmode=False)
        self.model = model
        self.temperature = temperature
        self.thinking_mode = thinking_mode

    def list_models(self) -> List[str]:
        """
        List all available models in Ollama.

        Returns:
            List of model names

        Raises:
            requests.exceptions.RequestException: If Ollama is not running
        """
        try:
            response = self.logger.logged_request(
                meta={"action": "list_models"},
                method="GET",
                url=f"{self.base_url}/api/tags"
            )
            response.raise_for_status()
            data = response.json()
            return [model["name"] for model in data.get("models", [])]
        except requests.exceptions.RequestException as e:
            raise Exception(f"Failed to connect to Ollama. Is it running? Error: {e}")

    def pull_model(self, model_name: str) -> bool:
        """
        Pull (download) a model from Ollama registry.

        Args:
            model_name: Name of the model to pull

        Returns:
            True if successful

        Raises:
            Exception: If pull fails
        """
        try:
            response = self.logger.logged_request(
                meta={"action": "pull_model", "model": model_name},
                method="POST",
                url=f"{self.base_url}/api/pull",
                json={"name": model_name}
            )
            response.raise_for_status()
            return True
        except requests.exceptions.RequestException as e:
            raise Exception(f"Failed to pull model {model_name}: {e}")

    def generate(self, prompt: str, trial_number: int, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Send a generation request to Ollama.

        Args:
            prompt: The prompt text
            trial_number: Current trial number for logging
            metadata: Additional metadata for logging

        Returns:
            Response dictionary from Ollama

        Raises:
            requests.exceptions.RequestException: If request fails
        """
        meta = {
            "action": "generate",
            "model": self.model,
            "temperature": self.temperature,
            "trial": trial_number,
            **metadata
        }

        response = self.logger.logged_request(
            meta=meta,
            method="POST",
            url=f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": -1 
                },
#                "format": "json",
                "think" : self.thinking_mode
            }
        )
        response.raise_for_status()
        return response.json()


class EvaluationError(Exception):
    """Custom exception for evaluation-related errors."""
    pass


class Evaluator:
    """
    Main evaluation engine that processes questions and answers.

    This class handles the evaluation logic, including prompt generation,
    response validation, retry logic, and result aggregation. Uses configurable
    prompt templates loaded from prompt_protocols.json.

    Attributes:
        client (OllamaClient): Ollama API client
        correctness_template (str): Prompt template for correctness evaluation
        relevance_template (str): Prompt template for relevance evaluation
        max_retries (int): Maximum retry attempts for schema validation
        error_log (List[str]): Accumulated error messages
    """

    def __init__(self, client: OllamaClient, correctness_template: str, relevance_template: str, max_retries: int = 2):
        """
        Initialize the evaluator.

        Args:
            client: OllamaClient instance
            correctness_template: The prompt template string for correctness evaluations
            relevance_template: The prompt template string for relevance evaluations
            max_retries: Maximum number of retries for schema validation
        """
        self.client = client
        self.correctness_template = correctness_template
        self.relevance_template = relevance_template
        self.max_retries = max_retries
        self.error_log = []

    def create_evaluation_prompt(self, template: str, reference_text: str, question: str, answer: str) -> str:
        """
        Create the evaluation prompt for the LLM using the provided template.

        Args:
            template: The prompt template to use
            reference_text: The reference text that questions are about
            question: The question being asked
            answer: The answer to evaluate

        Returns:
            Formatted prompt string
        """
        return template.format(
            reference_text=reference_text,
            question=question,
            answer=answer
        )

    def validate_correctness_response(self, response_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Validate that the correctness response matches the required schema.

        Args:
            response_data: Parsed JSON response from LLM

        Returns:
            Validated response dict if valid, None otherwise
        """
        try:
            # Check required fields
            if not all(key in response_data for key in ["correctness", "explanation"]):
                return None

            # Validate correctness score
            correctness = response_data["correctness"]
            if not isinstance(correctness, (int, float)) or not (1 <= correctness <= 5):
                return None

            # Validate explanation
            explanation = response_data["explanation"]
            if not isinstance(explanation, str) or len(explanation.strip()) == 0:
                return None

            return {
                "score": correctness,
                "explanation": explanation.strip()
            }
        except (KeyError, TypeError, ValueError):
            return None

    def validate_relevance_response(self, response_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Validate that the relevance response matches the required schema.

        Args:
            response_data: Parsed JSON response from LLM

        Returns:
            Validated response dict if valid, None otherwise
        """
        try:
            # Check required fields
            if not all(key in response_data for key in ["relevance", "explanation"]):
                return None

            # Validate relevance score
            relevance = response_data["relevance"]
            if not isinstance(relevance, (int, float)) or not (1 <= relevance <= 5):
                return None

            # Validate explanation
            explanation = response_data["explanation"]
            if not isinstance(explanation, str) or len(explanation.strip()) == 0:
                return None

            return {
                "score": relevance,
                "explanation": explanation.strip()
            }
        except (KeyError, TypeError, ValueError):
            return None

    def evaluate_dimension(self, dimension: str, template: str, reference_text: str,
                          question: str, answer: str, trial_number: int,
                          metadata: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Evaluate a single dimension (correctness or relevance) with retry logic.

        Args:
            dimension: Either "correctness" or "relevance"
            template: The prompt template to use
            reference_text: The reference text
            question: The question
            answer: The answer to evaluate
            trial_number: Current trial number
            metadata: Additional metadata for logging

        Returns:
            Evaluation result dict with 'score' and 'explanation' if successful, None if all retries failed
        """
        prompt = self.create_evaluation_prompt(template, reference_text, question, answer)

        # Add dimension to metadata for logging
        dimension_metadata = {**metadata, "evaluation_dimension": dimension}

        # Select the appropriate validator
        validator = self.validate_correctness_response if dimension == "correctness" else self.validate_relevance_response

        for attempt in range(self.max_retries + 1):
            try:
                # Call LLM
                response = self.client.generate(prompt, trial_number, dimension_metadata)

                # Extract content from response
                content = response.get("response", "")

                # Try to parse JSON
                try:
                    # Try to extract JSON from response (in case there's extra text)
                    start_idx = content.find("{")
                    end_idx = content.rfind("}") + 1
                    if start_idx >= 0 and end_idx > start_idx:
                        json_str = content[start_idx:end_idx]
                        parsed = json.loads(json_str)
                    else:
                        parsed = json.loads(content)
                except json.JSONDecodeError as e:
                    error_msg = f"{dimension} JSON parse error on attempt {attempt + 1}: {e}. Content: {content[:200]}"
                    self.error_log.append(error_msg)
                    print(f"ERROR: {error_msg}", file=sys.stderr)
                    if attempt < self.max_retries:
                        continue
                    return None

                # Validate schema
                validated = validator(parsed)
                if validated:
                    return validated
                else:
                    error_msg = f"{dimension} schema validation failed on attempt {attempt + 1}. Response: {parsed}"
                    self.error_log.append(error_msg)
                    print(f"ERROR: {error_msg}", file=sys.stderr)
                    if attempt < self.max_retries:
                        continue
                    return None

            except Exception as e:
                error_msg = f"{dimension} evaluation error on attempt {attempt + 1}: {e}"
                self.error_log.append(error_msg)
                print(f"ERROR: {error_msg}", file=sys.stderr)
                if attempt < self.max_retries:
                    continue
                return None

        return None

    def evaluate_answer(self, reference_text: str, question: str, answer: str,
                       trial_number: int, metadata: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Evaluate a single answer by calling both correctness and relevance evaluations.

        Args:
            reference_text: The reference text
            question: The question
            answer: The answer to evaluate
            trial_number: Current trial number
            metadata: Additional metadata for logging

        Returns:
            Combined evaluation result dict if successful, None if either dimension failed
        """
        # Evaluate correctness
        correctness_result = self.evaluate_dimension(
            "correctness",
            self.correctness_template,
            reference_text,
            question,
            answer,
            trial_number,
            metadata
        )

        if correctness_result is None:
            return None

        # Evaluate relevance
        relevance_result = self.evaluate_dimension(
            "relevance",
            self.relevance_template,
            reference_text,
            question,
            answer,
            trial_number,
            metadata
        )

        if relevance_result is None:
            return None

        # Combine results into new structure
        return {
            "correctness": correctness_result,
            "relevance": relevance_result
        }

    def process_input_file(self, input_data: Dict[str, Any], num_trials: int, type_filter: str = "all", testid: str = "N/A") -> Dict[str, Any]:
        """
        Process the entire input file, evaluating all questions across multiple trials.

        Args:
            input_data: Parsed input JSON data
            num_trials: Number of trials to run per question
            type_filter: Filter for question types (default: "all")
            testid: Test ID for metadata (default: "N/A")

        Returns:
            Output data structure with evaluations
        """
        output_data = []

        for item_idx, item in enumerate(input_data):
            reference_text = item.get("text", "")
            output_item = {"text": reference_text, "answer_types": {}}

            # Navigate the nested structure (no complexity levels)
            answer_types = item.get("answer_types", {})

            for correctness_relevance in ["correct_relevant", "correct_irrelevant",
                                          "incorrect_relevant", "incorrect_irrelevant"]:
                if correctness_relevance not in answer_types:
                    continue

                # Skip if type filter doesn't match
                if type_filter != "all" and correctness_relevance != type_filter:
                    continue

                output_item["answer_types"][correctness_relevance] = {"questions": []}
                category_data = answer_types[correctness_relevance]
                questions_list = category_data.get("questions", [])

                for q_group in questions_list:
                    output_q_group = {}

                    for question_type in ["factual", "interpretation"]:
                        if question_type not in q_group:
                            continue

                        output_q_group[question_type] = []
                        questions = q_group[question_type]

                        for q_idx, q_item in enumerate(questions):
                            # Extract question and answer
                            # The structure has position keys (beginning/middle/end)
                            position_keys = ["beginning", "middle", "end"]
                            position = None
                            question = None
                            answer = None

                            for pos in position_keys:
                                if pos in q_item:
                                    position = pos
                                    question = q_item[pos]
                                    answer = q_item.get("answer", "")
                                    break

                            if question is None:
                                continue

                            # Check if question is blank
                            if not question or question.strip() == "":
                                skip_msg = f"Skipped blank question: {correctness_relevance}/{question_type}/{position} (question {q_idx + 1})"
                                self.error_log.append(skip_msg)
                                print(f"SKIPPED: {skip_msg}")

                                # Add to output with empty evaluations
                                output_q_item = {
                                    position: question,
                                    "answer": answer,
                                    "evaluations": [],
                                    "skipped": True,
                                    "skip_reason": "blank question"
                                }
                                output_q_group[question_type].append(output_q_item)
                                continue

                            # Run trials
                            evaluations = []
                            metadata = {
                                "item_index": item_idx,
                                "category": correctness_relevance,
                                "question_type": question_type,
                                "position": position,
                                "question_index": q_idx,
                                "testid": testid
                            }

                            print(f"Evaluating: {correctness_relevance}/{question_type}/{position} (question {q_idx + 1})")

                            for trial in range(num_trials):
                                print(f"  Trial {trial + 1}/{num_trials}...", end=" ")
                                result = self.evaluate_answer(
                                    reference_text,
                                    question,
                                    answer,
                                    trial + 1,
                                    metadata
                                )

                                if result:
                                    evaluations.append(result)
                                    print(f"Success (C:{result['correctness']}, R:{result['relevance']})")
                                else:
                                    evaluations.append(None)
                                    print("Failed")

                            # Build output item
                            output_q_item = {
                                position: question,
                                "answer": answer,
                                "evaluations": evaluations
                            }

                            output_q_group[question_type].append(output_q_item)

                    output_item["answer_types"][correctness_relevance]["questions"].append(output_q_group)

            output_data.append(output_item)

        return output_data


def check_and_install_model(client: OllamaClient, model_name: str) -> bool:
    """
    Check if model is available, prompt for installation if not.

    Args:
        client: OllamaClient instance
        model_name: Name of the model to check

    Returns:
        True if model is available or successfully installed, False otherwise
    """
    try:
        models = client.list_models()

        # Check if model exists (with or without tag)
        model_exists = any(model_name in model for model in models)

        if model_exists:
            return True

        # Model not found, prompt for installation
        print(f"Model '{model_name}' not found in Ollama.", file=sys.stderr)
        print(f"Available models: {', '.join(models) if models else 'none'}", file=sys.stderr)

        response = input(f"Would you like to install '{model_name}'? (yes/no): ").strip().lower()
        if response in ["yes", "y"]:
            print(f"Installing {model_name}...", file=sys.stderr)
            client.pull_model(model_name)
            print(f"Successfully installed {model_name}", file=sys.stderr)
            return True
        else:
            print("Model installation declined. Exiting.", file=sys.stderr)
            return False

    except Exception as e:
        print(f"Error checking/installing model: {e}", file=sys.stderr)
        return False


def generate_testid_and_logfile(input_file: str, model: str, temperature: float, trials: int,
                                protocol: str, start_time: datetime) -> tuple:
    """
    Generate testid and error log filename based on parameters.

    Args:
        input_file: Path to input JSON file
        model: Model name
        temperature: Temperature setting
        trials: Number of trials
        protocol: Prompt protocol name
        start_time: Start time of the evaluation run

    Returns:
        Tuple of (testid, error_log_filename)
    """
    # Extract base name without extension
    base_name = os.path.splitext(os.path.basename(input_file))[0]

    # Clean model name (remove dots and special characters)
    clean_model = model.replace(".", "").replace(":", "").replace("/", "")

    # Format temperature (remove decimal point)
    temp_str = str(int(temperature * 10))

    # Format timestamp as YYYYMMDDHHMM
    timestamp = start_time.strftime("%Y%m%d%H%M")

    # Build testid and error log filename
    testid = f"{base_name}-{clean_model}-{temp_str}-{trials}-{protocol}-{timestamp}"
    error_file = f"{testid}.log"

    return testid, error_file


def load_prompt_protocols(protocol_file: str = "experiments/prompt_protocols.json") -> Dict[str, Dict[str, str]]:
    """
    Load prompt protocols from JSON file.

    The JSON file contains file paths to prompt template text files.
    Paths are resolved relative to the protocol_file location.

    Args:
        protocol_file: Path to prompt protocols JSON file

    Returns:
        Dictionary mapping protocol names to dicts with 'correctness' and 'relevance' templates

    Raises:
        Exception: If file not found, invalid JSON, or missing required keys
    """
    try:
        # Load the protocol file
        with open(protocol_file, 'r', encoding='utf-8') as f:
            protocol_paths = json.load(f)

        # Get the directory containing the protocol file for resolving relative paths
        protocol_dir = os.path.dirname(protocol_file)

        # Load each template from its file
        protocols = {}
        for protocol_name, protocol_data in protocol_paths.items():
            if not isinstance(protocol_data, dict):
                raise Exception(f"Protocol '{protocol_name}' must be a dictionary with 'correctness' and 'relevance' keys")
            if 'correctness' not in protocol_data:
                raise Exception(f"Protocol '{protocol_name}' missing required key: 'correctness'")
            if 'relevance' not in protocol_data:
                raise Exception(f"Protocol '{protocol_name}' missing required key: 'relevance'")

            # Load the correctness template from file
            correctness_path = os.path.join(protocol_dir, protocol_data['correctness'])
            try:
                with open(correctness_path, 'r', encoding='utf-8') as f:
                    correctness_template = f.read()
            except FileNotFoundError:
                raise Exception(f"Correctness template file not found: {correctness_path}")

            # Load the relevance template from file
            relevance_path = os.path.join(protocol_dir, protocol_data['relevance'])
            try:
                with open(relevance_path, 'r', encoding='utf-8') as f:
                    relevance_template = f.read()
            except FileNotFoundError:
                raise Exception(f"Relevance template file not found: {relevance_path}")

            protocols[protocol_name] = {
                'correctness': correctness_template,
                'relevance': relevance_template
            }

        return protocols
    except FileNotFoundError:
        raise Exception(f"Prompt protocols file '{protocol_file}' not found")
    except json.JSONDecodeError as e:
        raise Exception(f"Invalid JSON in prompt protocols file: {e}")


def run_evaluation_for_protocol(input_file: str, model: str, temperature: float,
                               trials: int, protocol: str, correctness_template: str,
                               relevance_template: str, input_data: Dict[str, Any],
                               client: OllamaClient, testid: str = "N/A",
                               description: str = "N/A", testset: str = "N/A",
                               mongo_uri: str = "mongodb://localhost:27017/",
                               type_filter: str = "all") -> None:
    """
    Run evaluation for a single protocol.

    Args:
        input_file: Path to input JSON file
        model: Model name
        temperature: Temperature setting
        trials: Number of trials
        protocol: Protocol name
        correctness_template: Prompt template for correctness evaluation
        relevance_template: Prompt template for relevance evaluation
        input_data: Loaded input data
        client: OllamaClient instance
        testid: Test ID for metadata
        description: Test description for metadata
        testset: Test set name for MongoDB collection
        mongo_uri: MongoDB connection URI
        type_filter: Filter for question types (default: "all")
    """
    # Create unique test run ID
    test_run_id = uuid.uuid4().hex

    # Record start time
    start_time = datetime.now(timezone.utc)

    print(f"Starting evaluation with parameters:")
    print(f"  Test Run ID: {test_run_id}")
    print(f"  Input file: {input_file}")
    print(f"  Model: {model}")
    print(f"  Temperature: {temperature}")
    print(f"  Trials: {trials}")
    print(f"  Protocol: {protocol}")
    print(f"  Test Set: {testset}")
    print(f"  Test ID: {testid}")
    print(f"  Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print()

    # Log start record to MongoDB
    start_record = {
        "testRunId": test_run_id,
        "type": "start",
        "timestamp": start_time.strftime('%Y-%m-%d %H:%M:%S %Z'),
        "metadata": {
            "test_set": testset,
            "test_id": testid,
            "description": description
        },
        "config": {
            "input_file": input_file,
            "model": model,
            "temperature": temperature,
            "trials": trials,
            "protocol": protocol,
            "testid": testid,
            "description": description,
            "testset": testset,
            "mongo_uri": mongo_uri
        }
    }

    try:
        mongo_client = MongoClient(mongo_uri)
        db = mongo_client["LAJ"]
        collection_name = testset if testset != "N/A" else "default_testset"
        collection = db[collection_name]
        collection.insert_one(start_record)
        print(f"Start record logged to MongoDB collection: LAJ.{collection_name}")
    except Exception as e:
        print(f"Warning: Failed to store start record in MongoDB: {e}", file=sys.stderr)
    print()

    # Generate testid and error log filename
    if testid == "N/A":
        testid, error_file = generate_testid_and_logfile(
            input_file, model, temperature, trials,
            protocol, start_time
        )
    else:
        # If testid was explicitly provided, just generate the error log filename
        timestamp = start_time.strftime("%Y%m%d%H%M")
        error_file = f"{testid}-{timestamp}.log"

    # Initialize evaluator with selected prompt protocols
    evaluator = Evaluator(client, correctness_template, relevance_template, max_retries=2)

    # Process all questions
    print("Processing evaluations...")
    if type_filter != "all":
        print(f"Filtering for type: {type_filter}")
    print()
    output_data = evaluator.process_input_file(input_data, trials, type_filter, testid)

    # Record end time
    end_time = datetime.now(timezone.utc)

    # Build final output with parameters (for MongoDB only)
    final_output = {
        "testRunId": test_run_id,
        "parameters": {
            "input_file": input_file,
            "model": model,
            "temperature": temperature,
            "trials": trials,
            "protocol": protocol,
            "testid": testid,
            "description": description,
            "testset": testset,
            "start_time": start_time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "end_time": end_time.strftime("%Y-%m-%d %H:%M:%S %Z")
        },
        "data": output_data
    }

    print()
    print(f"Evaluation complete. Results stored in MongoDB.")

    # Write error log
    try:
        with open(error_file, 'w', encoding='utf-8') as f:
            f.write(f"Evaluation Error Log\n")
            f.write(f"===================\n\n")
            f.write(f"Test Run ID: {test_run_id}\n")
            f.write(f"Input file: {input_file}\n")
            f.write(f"Model: {model}\n")
            f.write(f"Temperature: {temperature}\n")
            f.write(f"Trials: {trials}\n")
            f.write(f"Protocol: {protocol}\n")
            f.write(f"Test Set: {testset}\n")
            f.write(f"Test ID: {testid}\n")
            f.write(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S %Z')}\n")
            f.write(f"End time: {end_time.strftime('%Y-%m-%d %H:%M:%S %Z')}\n\n")

            if evaluator.error_log:
                f.write(f"Total errors: {len(evaluator.error_log)}\n\n")
                for idx, error in enumerate(evaluator.error_log, 1):
                    f.write(f"[{idx}] {error}\n")
            else:
                f.write("No errors encountered.\n")

        print(f"Error log written to: {error_file}")
        if evaluator.error_log:
            print(f"  Total errors: {len(evaluator.error_log)}")
    except Exception as e:
        print(f"Error writing error log: {e}", file=sys.stderr)

    # Log completion record to MongoDB with full output
    completion_record = {
        "testRunId": test_run_id,
        "type": "completion",
        "timestamp": end_time.strftime('%Y-%m-%d %H:%M:%S %Z'),
        "metadata": {
            "test_set": testset,
            "test_id": testid,
            "description": description
        },
        "results": final_output  # Store the entire output file contents
    }

    try:
        mongo_client = MongoClient(mongo_uri)
        db = mongo_client["LAJ"]
        collection_name = testset if testset != "N/A" else "default_testset"
        collection = db[collection_name]
        collection.insert_one(completion_record)
        print(f"Completion record logged to MongoDB collection: LAJ.{collection_name}")
    except Exception as e:
        print(f"Warning: Failed to store completion record in MongoDB: {e}", file=sys.stderr)

    print()
    print("Evaluation complete")


def main():
    """
    Main execution function.

    Parses command-line arguments, initializes components, processes input,
    and generates output files with results and error logs.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate answer quality using local Ollama LLMs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluate.py input.json
  python evaluate.py input.json --model llama3.1:8b --temperature 0.5 --trials 5
  python evaluate.py input.json --protocol soft --trials 3
  python evaluate.py input.json --cycle --trials 3
  python evaluate.py input.json --config myconfig.json
  python evaluate.py --continue experiment_state.pkl
        """
    )

    parser.add_argument("input_file", nargs='?', help="Path to input JSON file (required unless --continue is used)")
    parser.add_argument("--config", type=str, help="JSON config file containing all settings (overrides other arguments)")
    parser.add_argument("--model", default="llama3.1:8b", help="Ollama model name (default: llama3.1:8b)")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature 0.0-1.0 (default: 0.8)")
    parser.add_argument("--trials", type=int, default=3, help="Number of evaluation trials per question (default: 3)")
    parser.add_argument("--protocol", default="soft", help="Prompt protocol to use from prompt_protocols.json (default: soft)")
    parser.add_argument("--cycle", action="store_true", help="Run evaluation for all protocols in prompt_protocols.json")
    parser.add_argument("--type", type=str, default="all", help="Question type to evaluate: all, correct_relevant, correct_irrelevant, incorrect_relevant, incorrect_irrelevant (default: all)")
    parser.add_argument("--testid", type=str, default="N/A", help="Test ID (default: auto-generated output filename root)")
    parser.add_argument("--description", type=str, default="N/A", help="Test description (default: N/A)")
    parser.add_argument("--testset", type=str, default="N/A", help="Test set name (default: N/A)")
    parser.add_argument("--mongo-uri", type=str, default="mongodb://localhost:27017/", help="MongoDB connection URI (default: mongodb://localhost:27017/)")
    parser.add_argument("--continue", type=str, dest="continue_file", help="Continue from saved state file (pkl format)")

    # Parse command line args, keeping track of which were explicitly provided
    args, unknown = parser.parse_known_args()
    cli_provided = set()

    # Parse again with full error checking, but capture which args were in sys.argv
    for arg in sys.argv[1:]:
        if arg.startswith('--'):
            arg_name = arg.split('=')[0].lstrip('--').replace('-', '_')
            cli_provided.add(arg_name)

    args = parser.parse_args()

    # Load config file if specified
    if args.config:
        try:
            with open(args.config, 'r', encoding='utf-8') as f:
                config = json.load(f)

            # Apply config values only if not explicitly provided on command line
            config_keys = ['input_file', 'model', 'temperature', 'trials', 'protocol',
                          'cycle', 'type', 'testid', 'description', 'testset', 'mongo_uri']

            for key in config_keys:
                if key not in cli_provided and key in config:
                    setattr(args, key, config[key])

            print(f"Loaded configuration from {args.config}")
        except FileNotFoundError:
            print(f"Error: Config file {args.config} not found", file=sys.stderr)
            sys.exit(1)
        except json.JSONDecodeError as e:
            print(f"Error: Invalid JSON in config file {args.config}: {e}", file=sys.stderr)
            sys.exit(1)
        except Exception as e:
            print(f"Error loading config file {args.config}: {e}", file=sys.stderr)
            sys.exit(1)

    # Handle --continue mode vs normal mode
    if args.continue_file:
        # When --continue is used, prohibit all other arguments that were explicitly provided
        prohibited_args = []
        for arg_name in cli_provided:
            if arg_name != 'continue' and arg_name != 'continue_file':
                # Convert back to command-line format
                cli_arg = '--' + arg_name.replace('_', '-')
                prohibited_args.append(cli_arg)

        if prohibited_args:
            print(f"Error: When using --continue, these arguments are prohibited: {', '.join(prohibited_args)}", file=sys.stderr)
            print("All settings are restored from the saved state file.", file=sys.stderr)
            sys.exit(1)

        # Load saved state - this will be handled later in protocol execution
        # For now, just validate the file exists
        if not os.path.exists(args.continue_file):
            print(f"Error: State file '{args.continue_file}' not found", file=sys.stderr)
            sys.exit(1)
    else:
        # Normal mode: validate required arguments
        if not args.input_file:
            print("Error: input_file is required when not using --continue", file=sys.stderr)
            sys.exit(1)

        if not os.path.exists(args.input_file):
            print(f"Error: Input file '{args.input_file}' not found", file=sys.stderr)
            sys.exit(1)

        if not (0.0 <= args.temperature <= 1.0):
            print(f"Error: Temperature must be between 0.0 and 1.0", file=sys.stderr)
            sys.exit(1)

        if args.trials < 1:
            print(f"Error: Trials must be at least 1", file=sys.stderr)
            sys.exit(1)

        # Validate --type parameter
        valid_types = ["all", "correct_relevant", "correct_irrelevant", "incorrect_relevant", "incorrect_irrelevant"]
        if args.type not in valid_types:
            print(f"Error: --type must be one of: {', '.join(valid_types)}", file=sys.stderr)
            sys.exit(1)

    # Load prompt protocols
    try:
        prompt_protocols = load_prompt_protocols()
    except Exception as e:
        print(f"Error loading prompt protocols: {e}", file=sys.stderr)
        sys.exit(1)

    # Determine which protocols to run
    if args.cycle:
        protocols_to_run = list(prompt_protocols.keys())
        print(f"Cycle mode: Running evaluation for all {len(protocols_to_run)} protocols")
        print(f"Protocols: {', '.join(protocols_to_run)}")
        print()
    else:
        # Validate selected protocol
        if args.protocol not in prompt_protocols:
            print(f"Error: Protocol '{args.protocol}' not found in prompt_protocols.json", file=sys.stderr)
            print(f"Available protocols: {', '.join(prompt_protocols.keys())}", file=sys.stderr)
            sys.exit(1)
        protocols_to_run = [args.protocol]

    # Handle --continue mode
    if args.continue_file:
        # Load saved state
        try:
            with open(args.continue_file, 'rb') as f:
                state = pickle.load(f)
            print(f"Restoring state from {args.continue_file}")
            print(f"Continuing evaluation...")
            print()

            # Restore variables from state
            input_file = state['input_file']
            model = state['model']
            temperature = state['temperature']
            trials = state['trials']
            protocol = state['protocol']
            testid = state['testid']
            description = state['description']
            testset = state['testset']
            mongo_uri = state['mongo_uri']
            output_file_override = state.get('output_file_override')
            input_data = state['input_data']
            prompt_template = state['prompt_template']
            test_run_id = state['test_run_id']
            start_time = state['start_time']
            partial_output_data = state['partial_output_data']
            current_position = state['current_position']
            # Enable thinking mode for deepseek-r1:8b model
            thinking_mode = (model == "deepseek-r1:8b")

            # Initialize client
            client = OllamaClient(model, temperature, thinking_mode)

            # TODO: Implement resume logic for process_input_file
            # For now, print a message that --continue is not fully implemented
            print("Warning: --continue functionality is not yet fully implemented.", file=sys.stderr)
            print("The program will exit. This feature will be completed in a future update.", file=sys.stderr)
            sys.exit(1)

        except FileNotFoundError:
            print(f"Error: State file '{args.continue_file}' not found", file=sys.stderr)
            sys.exit(1)
        except Exception as e:
            print(f"Error: Failed to restore state: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        # Normal mode
        # Initialize client
        # Enable thinking mode for deepseek-r1:8b model
        thinking_mode = (args.model == "deepseek-r1:8b")
        client = OllamaClient(args.model, args.temperature, thinking_mode)

        # Check/install model
        if not check_and_install_model(client, args.model):
            sys.exit(1)

        # Load input file
        try:
            with open(args.input_file, 'r', encoding='utf-8') as f:
                input_data = json.load(f)
        except Exception as e:
            print(f"Error loading input file: {e}", file=sys.stderr)
            sys.exit(1)

        # Run evaluation for each protocol
        for protocol_idx, protocol in enumerate(protocols_to_run, 1):
            if args.cycle:
                print(f"{'='*60}")
                print(f"Protocol {protocol_idx}/{len(protocols_to_run)}: {protocol}")
                print(f"{'='*60}")
                print()

            # Extract both correctness and relevance templates
            protocol_data = prompt_protocols[protocol]
            correctness_template = protocol_data['correctness']
            relevance_template = protocol_data['relevance']

            run_evaluation_for_protocol(
                args.input_file,
                args.model,
                args.temperature,
                args.trials,
                protocol,
                correctness_template,
                relevance_template,
                input_data,
                client,
                args.testid,
                args.description,
                args.testset,
                getattr(args, 'mongo_uri', 'mongodb://localhost:27017/'),
                args.type
            )

            if args.cycle and protocol_idx < len(protocols_to_run):
                print()
                print()

        if args.cycle:
            print(f"{'='*60}")
            print(f"All {len(protocols_to_run)} protocol evaluations complete")
            print(f"{'='*60}")


if __name__ == "__main__":
    main()
