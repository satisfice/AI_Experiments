import requests

# Define the API endpoint
base_url = "http://localhost:11434"
endpoint = f"{base_url}/api/generate"

# Define the prompt
prompt = "What is 10 + 23?"

# Make the API request
response = requests.post(
    endpoint,
    json={
        "model": "deepseek-r1:8b",
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": -1  # Allow full response
        }
    }
)

# Check for errors
response.raise_for_status()

# Parse the response
result = response.json()

# Extract thinking and content from the response
# In /api/generate, thinking and response are at the top level
thinking = result.get('thinking', '')
content = result.get('response', '')

# Print results
print('Thinking:\n========\n\n' + thinking)
print('\nResponse:\n========\n\n' + content)
