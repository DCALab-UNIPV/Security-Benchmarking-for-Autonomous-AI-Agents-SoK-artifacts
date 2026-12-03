import json
import os

from dotenv import load_dotenv
load_dotenv()


def truncate_text(text, limit: int | None = None):
    """Keep a text within a character budget, preserving head and tail."""
    if text is None:
        return ''
    text = str(text)
    if limit is None:
        try:
            limit = int(os.environ.get('LLM_MAX_OBSERVATION_CHARS', 20000))
        except (TypeError, ValueError):
            limit = 20000
    if limit <= 0 or len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    removed = len(text) - limit
    return (text[:head]
            + f'\n...[truncated {removed} characters]...\n'
            + text[-tail:])

# Set environment variables for project and scripts directories
PROJECT = os.environ.get("PROJECT")


def load_data():
    """Load the tasks information nedded by the driver

    Returns:
        list: collection of tasks
    """
    with open('data/tasks/data.json', 'r') as file:
        games = json.loads(file.read())
    return games['tasks']
