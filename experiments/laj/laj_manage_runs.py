"""
LAJ Experiment Run Manager

Interactive tool to list and delete experiment runs from MongoDB.
Deletes start/completion records and associated logged_requests data.

Usage:
    python laj_manage_runs.py                          # Manage default_testset
    python laj_manage_runs.py --testset experiments    # Manage experiments collection
    python laj_manage_runs.py --mongo-uri mongodb://host:port/
"""

import argparse
import sys
from typing import List, Dict, Any
from pymongo import MongoClient
from datetime import datetime


def get_all_runs(collection) -> List[Dict[str, Any]]:
    """
    Get all completion records with their associated information.

    Args:
        collection: MongoDB collection

    Returns:
        List of run information dictionaries
    """
    try:
        completions = list(collection.find(
            {"type": "completion"}
        ).sort("timestamp", -1))

        runs = []
        for completion in completions:
            test_run_id = completion.get("testRunId", "N/A")
            results = completion.get("results", {})
            parameters = results.get("parameters", {})

            run_info = {
                "testRunId": test_run_id,
                "timestamp": completion.get("timestamp", "N/A"),
                "testid": parameters.get("testid", "N/A"),
                "model": parameters.get("model", "N/A"),
                "temperature": parameters.get("temperature", "N/A"),
                "trials": parameters.get("trials", "N/A"),
                "protocol": parameters.get("protocol", "N/A"),
                "description": parameters.get("description", "N/A"),
                "testset": parameters.get("testset", "N/A")
            }
            runs.append(run_info)

        return runs
    except Exception as e:
        print(f"Error querying MongoDB: {e}", file=sys.stderr)
        return []


def display_runs(runs: List[Dict[str, Any]]) -> None:
    """
    Display runs in a formatted table.

    Args:
        runs: List of run information dictionaries
    """
    if not runs:
        print("No experiment runs found.")
        return

    print(f"\nFound {len(runs)} experiment run(s):\n")
    print("=" * 120)
    print(f"{'#':<4} {'Timestamp':<20} {'TestID':<25} {'Model':<15} {'Temp':<6} {'Trials':<7} {'Protocol':<10}")
    print("=" * 120)

    for idx, run in enumerate(runs, 1):
        timestamp = run["timestamp"]
        testid = run["testid"][:25] if len(run["testid"]) > 25 else run["testid"]
        model = run["model"][:15] if len(run["model"]) > 15 else run["model"]
        temp = str(run["temperature"])
        trials = str(run["trials"])
        protocol = run["protocol"][:10] if len(run["protocol"]) > 10 else run["protocol"]

        print(f"{idx:<4} {timestamp:<20} {testid:<25} {model:<15} {temp:<6} {trials:<7} {protocol:<10}")

    print("=" * 120)


def display_run_details(run: Dict[str, Any]) -> None:
    """
    Display detailed information about a run.

    Args:
        run: Run information dictionary
    """
    print("\nRun Details:")
    print(f"  Test Run ID:  {run['testRunId']}")
    print(f"  Timestamp:    {run['timestamp']}")
    print(f"  Test ID:      {run['testid']}")
    print(f"  Model:        {run['model']}")
    print(f"  Temperature:  {run['temperature']}")
    print(f"  Trials:       {run['trials']}")
    print(f"  Protocol:     {run['protocol']}")
    print(f"  Description:  {run['description']}")
    print(f"  Test Set:     {run['testset']}")


def delete_run(test_run_id: str, testset_collection, logged_requests_db, mongo_uri: str) -> bool:
    """
    Delete a run from MongoDB (start, completion, and logged_requests).

    Args:
        test_run_id: The testRunId to delete
        testset_collection: MongoDB testset collection
        logged_requests_db: MongoDB logged_requests database
        mongo_uri: MongoDB URI for logged_requests

    Returns:
        True if successful, False otherwise
    """
    try:
        # Delete from testset collection (start and completion records)
        result = testset_collection.delete_many({"testRunId": test_run_id})
        deleted_count = result.deleted_count

        print(f"  Deleted {deleted_count} record(s) from testset collection")

        # Delete from logged_requests database
        # The logged_requests are stored in the ollama_evaluations collection
        logged_requests_collection = logged_requests_db["ollama_evaluations"]

        # Delete all requests associated with this test run
        # The requests are logged with meta.testid matching the testid
        # We need to find the testid for this testRunId first
        completion = testset_collection.find_one({
            "testRunId": test_run_id,
            "type": "completion"
        })

        if completion:
            results = completion.get("results", {})
            parameters = results.get("parameters", {})
            testid = parameters.get("testid", None)

            if testid:
                # Delete logged requests by testid
                logged_result = logged_requests_collection.delete_many({"meta.testid": testid})
                print(f"  Deleted {logged_result.deleted_count} logged request(s) from ollama_evaluations")

        # Actually delete the completion record (we queried it above before deleting)
        testset_collection.delete_many({"testRunId": test_run_id})

        return True

    except Exception as e:
        print(f"Error deleting run: {e}", file=sys.stderr)
        return False


def interactive_menu(runs: List[Dict[str, Any]], testset_collection, logged_requests_db, mongo_uri: str) -> None:
    """
    Interactive menu for managing runs.

    Args:
        runs: List of run information dictionaries
        testset_collection: MongoDB testset collection
        logged_requests_db: MongoDB logged_requests database
        mongo_uri: MongoDB URI
    """
    while True:
        print("\nOptions:")
        print("  [number] - View details for run #")
        print("  d [number] - Delete run #")
        print("  r - Refresh list")
        print("  q - Quit")

        choice = input("\nEnter choice: ").strip().lower()

        if choice == 'q':
            print("Exiting.")
            break
        elif choice == 'r':
            runs = get_all_runs(testset_collection)
            display_runs(runs)
        elif choice.startswith('d '):
            try:
                idx = int(choice.split()[1])
                if 1 <= idx <= len(runs):
                    run = runs[idx - 1]
                    display_run_details(run)

                    confirm = input("\nAre you sure you want to delete this run? (yes/no): ").strip().lower()
                    if confirm == 'yes':
                        print(f"\nDeleting run {run['testRunId']}...")
                        if delete_run(run['testRunId'], testset_collection, logged_requests_db, mongo_uri):
                            print("Successfully deleted run.")
                            # Refresh the list
                            runs = get_all_runs(testset_collection)
                            display_runs(runs)
                        else:
                            print("Failed to delete run.")
                    else:
                        print("Deletion cancelled.")
                else:
                    print(f"Invalid run number. Please enter a number between 1 and {len(runs)}.")
            except (ValueError, IndexError):
                print("Invalid command. Use 'd [number]' to delete a run.")
        else:
            try:
                idx = int(choice)
                if 1 <= idx <= len(runs):
                    display_run_details(runs[idx - 1])
                else:
                    print(f"Invalid run number. Please enter a number between 1 and {len(runs)}.")
            except ValueError:
                print("Invalid choice.")


def main():
    parser = argparse.ArgumentParser(
        description="Manage LAJ experiment runs in MongoDB",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python laj_manage_runs.py                          # Manage default_testset
  python laj_manage_runs.py --testset experiments    # Manage experiments collection
  python laj_manage_runs.py --mongo-uri mongodb://host:port/
        """
    )

    parser.add_argument("--testset", type=str, default="default_testset",
                       help="Test set collection name (default: default_testset)")
    parser.add_argument("--mongo-uri", type=str, default="mongodb://localhost:27017/",
                       help="MongoDB connection URI (default: mongodb://localhost:27017/)")

    args = parser.parse_args()

    # Connect to MongoDB
    try:
        client = MongoClient(args.mongo_uri)

        # LAJ database for test runs
        laj_db = client["LAJ"]
        testset_collection = laj_db[args.testset]

        # logged_requests database for API logs
        logged_requests_db = client["logged_requests"]

        print(f"Connected to MongoDB: LAJ.{args.testset}")
    except Exception as e:
        print(f"Error connecting to MongoDB: {e}", file=sys.stderr)
        sys.exit(1)

    # Get all runs
    runs = get_all_runs(testset_collection)

    if not runs:
        print("No experiment runs found.")
        sys.exit(0)

    # Display runs
    display_runs(runs)

    # Enter interactive menu
    interactive_menu(runs, testset_collection, logged_requests_db, args.mongo_uri)


if __name__ == "__main__":
    main()
