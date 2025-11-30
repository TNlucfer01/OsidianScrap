# Gemini Agent for Obsidian Content Creation

This project uses a multi-agent system built with the Gemini ADK to automate research and content creation for Obsidian. The system takes a topic from the user, researches it on various sources, summarizes the content, formats it into markdown files, and saves them to a specified Obsidian vault path.

## Project Structure

- `agent.py`: The core of the project, defining the agents and their interactions.
- `requirement.txt`: Lists the necessary Python packages.
- `.env`: Used for environment variables, such as the `OBSIDIAN_VAULT_PATH`.
- `__init__.py`: Makes the `agent` module available for import.

## How it Works

The system is orchestrated by a `root_agent` that delegates tasks to a series of specialized agents in a specific workflow.

### 1. Parallel Research

The `root_agent` starts by running three research agents in parallel:

- **`GFG_agent`**: Searches for the topic on GeeksforGeeks.
- **`wiki_agent`**: Searches for the topic on Wikipedia.
- **`research_agent`**: Searches for the topic on other reliable sources, excluding GeeksforGeeks and Wikipedia.

### 2. Summarization

The results from the research agents are then passed to the `summarize_agent`, which:

- Scrapes the content from the collected URLs.
- Removes unnecessary content like ads and code fluff.
- Verifies facts across the different sources.
- Summarizes the content into bullet points for each sub-topic.

### 3. Content Creation and Formatting

The summarized content is then processed by a sequence of agents:

- **`Writer_agent`**: Creates a separate markdown file for each sub-topic.
- **`formatter_agent`**: Formats the markdown files to be "Obsidian-beautiful" by adding YAML frontmatter, diagrams, bolding key terms, and creating a table of contents.

### 4. Validation and Finalization

- **`validator_agent`**: This agent seems to be defined twice with the same name. The first definition is a copy of the `research_agent`. The second definition is responsible for:
    - Writing the final markdown files to the `OBSIDIAN_VAULT_PATH` specified in the `.env` file. If the path is not provided, it saves the files in the current working directory.
    - Automatically adding `[[wikilinks]]` between related sub-topics.
    - Creating an `_Index.md` file with a `[[Backlinks]]` graph.
    - Adding a `#topic` tag to all the files.

A `LoopAgent` is also defined with a `validator_agent` and an `exit_loop` function. This suggests a loop that can be used for refining the generated content until it's approved.

## How to Use

1.  **Install the dependencies:**
    ```bash
    pip install -r requirement.txt
    ```
2.  **Set up the environment variables:**
    Create a `.env` file and add the following line:
    ```
    OBSIDIAN_VAULT_PATH=/path/to/your/obsidian/vault
    ```
3.  **Run the agent:**
    The `agent.py` file can be run with a topic to start the content creation process.

## Models Used

The agents use different versions of the Gemini model:

- `gemini-2.5-flash-` for the `root_agent`.
- `gemini-2.5-flash-lite` for all other agents.

The agents are configured with a retry mechanism to handle HTTP errors.
