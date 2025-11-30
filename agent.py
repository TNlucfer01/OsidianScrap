"""
Enhanced Multi-Source Content Scraper for Obsidian
Scrapes from Internet, Wikipedia, and GeeksforGeeks
"""

from google.adk.agents.llm_agent import Agent
from google.adk.agents import SequentialAgent, ParallelAgent, LoopAgent
from google.adk.models.google_llm import Gemini
from google.adk.runners import InMemoryRunner
from google.adk.tools import FunctionTool, google_search
from google.genai import types
from dotenv import load_dotenv
import os
import json
from datetime import datetime

# Retry configuration for API calls
retry_config = types.HttpRetryOptions(
    attempts=5,
    exp_base=7,
    initial_delay=1,
    http_status_codes=[429, 500, 503, 504],
)

# ============================================================================
# SCRAPING AGENTS
# ============================================================================

gfg_scraper_agent = Agent(
    name="GFGScraperAgent",
    model=Gemini(
        model="gemini-2.0-flash-exp",
        retry_options=retry_config
    ),
    instruction="""
    You are a specialized GeeksforGeeks scraper.

    Task: Search site:geeksforgeeks.org for "{topic}"

    Steps:
    1. Use google_search with query: "{topic} site:geeksforgeeks.org"
    2. Extract top 5 relevant URLs
    3. For each URL, scrape:
       - Article title
       - Main content (remove ads, navigation, footers)
       - Code examples (if present)
       - Key concepts
    4. Return structured JSON with:
       {{
         "source": "GeeksforGeeks",
         "urls": ["url1", "url2", ...],
         "content": [
           {{
             "title": "...",
             "summary": "...",
             "code_examples": ["...", ...],
             "key_points": ["...", ...]
           }}
         ]
       }}
    """,
    tools=[google_search],
    output_key="gfg_scraped_data",
)

wikipedia_scraper_agent = Agent(
    name="WikipediaScraperAgent",
    model=Gemini(
        model="gemini-2.0-flash-exp",
        retry_options=retry_config
    ),
    instruction="""
    You are a specialized Wikipedia scraper.

    Task: Search and scrape Wikipedia for "{topic}"

    Steps:
    1. Use google_search with query: "{topic} site:en.wikipedia.org"
    2. Find the most relevant Wikipedia page
    3. Scrape the page and extract:
       - Page title
       - Introduction/summary (first few paragraphs)
       - Table of contents structure
       - Main sections with content
       - Important definitions
       - References (top 3-5)
    4. Return structured JSON with:
       {{
         "source": "Wikipedia",
         "url": "...",
         "title": "...",
         "summary": "...",
         "sections": [
           {{
             "heading": "...",
             "content": "..."
           }}
         ],
         "references": ["...", ...]
       }}

    If no Wikipedia page exists, return {{"source": "Wikipedia", "status": "not_found"}}
    """,
    tools=[google_search],
    output_key="wiki_scraped_data",
)

general_web_scraper_agent = Agent(
    name="GeneralWebScraperAgent",
    model=Gemini(
        model="gemini-2.0-flash-exp",
        retry_options=retry_config
    ),
    instruction="""
    You are a general web content scraper.

    Task: Search reliable sources for "{topic}" (excluding GFG and Wikipedia)

    Steps:
    1. Use google_search with query: "{topic} -site:geeksforgeeks.org -site:wikipedia.org"
    2. Prioritize sources from:
       - .edu domains
       - .org domains
       - Official documentation sites
       - Medium, Dev.to, FreeCodeCamp
       - GitHub repositories
    3. Extract top 7 URLs
    4. For each URL, scrape:
       - Page title
       - Author/source
       - Publication date (if available)
       - Main content (cleaned)
       - Code snippets (if present)
       - Key insights
    5. Return structured JSON with:
       {{
         "source": "General Web",
         "articles": [
           {{
             "url": "...",
             "title": "...",
             "author": "...",
             "date": "...",
             "summary": "...",
             "code_snippets": ["...", ...],
             "key_insights": ["...", ...]
           }}
         ]
       }}
    """,
    tools=[google_search],
    output_key="web_scraped_data",
)

# Parallel execution of all scrapers
parallel_scraper_agent = ParallelAgent(
    name="ParallelScraperAgent",
    sub_agents=[gfg_scraper_agent, wikipedia_scraper_agent, general_web_scraper_agent]
)

# ============================================================================
# CONTENT PROCESSING AGENTS
# ============================================================================

content_merger_agent = Agent(
    name="ContentMergerAgent",
    model=Gemini(
        model="gemini-2.0-flash-exp",
        retry_options=retry_config
    ),
    instruction="""
    You are a content synthesis expert.

    Input: Raw scraped data from {gfg_scraped_data}, {wiki_scraped_data}, {web_scraped_data}

    Task:
    1. Analyze all scraped content
    2. Identify main subtopics and themes
    3. Cross-reference information across sources
    4. Remove duplicate information
    5. Verify facts (flag contradictions)
    6. Organize into logical subtopics

    Output JSON structure:
    {{
      "main_topic": "...",
      "subtopics": [
        {{
          "name": "...",
          "content": "...",
          "sources": ["GFG", "Wikipedia", "Web"],
          "code_examples": ["...", ...],
          "key_concepts": ["...", ...],
          "references": ["...", ...]
        }}
      ],
      "metadata": {{
        "total_sources": 0,
        "subtopic_count": 0,
        "date_created": "..."
      }}
    }}
    """,
    output_key="merged_content"
)

markdown_writer_agent = Agent(
    name="MarkdownWriterAgent",
    model=Gemini(
        model="gemini-2.0-flash-exp",
        retry_options=retry_config
    ),
    instruction="""
    You are a markdown content writer specializing in Obsidian format.

    Input: Merged content from {merged_content}

    Task: Create markdown files for each subtopic

    File structure for each subtopic:
    ```markdown
    ---
    title: {{subtopic_name}}
    date: {{current_date}}
    tags: [{{main_topic}}, auto-generated]
    sources: [GFG, Wikipedia, Web]
    ---

    # {{subtopic_name}}

    ## Overview
    {{brief_introduction}}

    ## Key Concepts
    - Concept 1
    - Concept 2

    ## Detailed Explanation
    {{main_content_with_proper_formatting}}

    ## Code Examples
    ```language
    {{code_here}}
    ```

    ## Related Topics
    - [[related_topic_1]]
    - [[related_topic_2]]

    ## References
    1. [Source 1](url)
    2. [Source 2](url)

    ---
    Tags: #{{main_topic}} #{{subtopic}} #auto-generated
    ```

    Output: JSON with files array
    {{
      "files": [
        {{
          "filename": "subtopic_name.md",
          "content": "full_markdown_content"
        }}
      ]
    }}
    """,
    output_key="markdown_files"
)

obsidian_formatter_agent = Agent(
    name="ObsidianFormatterAgent",
    model=Gemini(
        model="gemini-2.0-flash-exp",
        retry_options=retry_config
    ),
    instruction="""
    You are an Obsidian formatting specialist.

    Input: Markdown files from {markdown_files}

    Task: Enhance markdown files with Obsidian-specific features

    Enhancements:
    1. Add proper YAML frontmatter
    2. Create [[wikilinks]] for cross-references
    3. Add Mermaid diagrams where appropriate:
       - Flowcharts for processes
       - Mind maps for concepts
       - Graphs for relationships
    4. Use callouts for important notes:
       > [!note] Title
       > Content
    5. Add table of contents
    6. Bold **key terms**
    7. Create code blocks with proper syntax highlighting
    8. Add metadata tags

    Also create an index file: _{{main_topic}}_Index.md with:
    - Table of contents linking all subtopics
    - Mermaid graph showing relationships
    - Tag index
    - Source summary

    Output: Enhanced files JSON
    {{
      "formatted_files": [
        {{
          "filename": "...",
          "content": "..."
        }}
      ],
      "index_file": {{
        "filename": "_Index.md",
        "content": "..."
      }}
    }}
    """,
    output_key="formatted_files"
)

content_processing_pipeline = SequentialAgent(
    name="ContentProcessingPipeline",
    sub_agents=[content_merger_agent, markdown_writer_agent, obsidian_formatter_agent]
)

# ============================================================================
# VALIDATION AND REFINEMENT
# ============================================================================

def exit_refinement_loop(validation_result: str) -> dict:
    """Exit loop when content is approved"""
    if "APPROVED" in validation_result.upper():
        return {"status": "approved", "message": "All files validated and approved"}
    return {"status": "needs_refinement", "message": "Files need improvement"}

quality_validator_agent = Agent(
    name="QualityValidatorAgent",
    model=Gemini(
        model="gemini-2.0-flash-exp",
        retry_options=retry_config
    ),
    instruction="""
    You are a content quality validator.

    Input: Formatted files from {formatted_files}

    Validation criteria for EACH file:
    1. Max 300 lines per file
    2. Valid markdown syntax
    3. All [[wikilinks]] are valid
    4. Code blocks have proper syntax highlighting
    5. YAML frontmatter is complete
    6. Each file covers ONE subtopic only
    7. No duplicate content across files
    8. All sources are cited
    9. Proper heading hierarchy (H1 -> H2 -> H3)
    10. Mermaid diagrams are valid (if present)

    If ANY file fails validation:
    - Provide specific feedback
    - List what needs to be fixed
    - Return status: "NEEDS_REFINEMENT"

    If ALL files pass:
    - Return status: "APPROVED"

    Output format:
    {{
      "status": "APPROVED" or "NEEDS_REFINEMENT",
      "feedback": [
        {{
          "file": "filename",
          "issues": ["issue1", "issue2"],
          "suggestions": ["fix1", "fix2"]
        }}
      ]
    }}
    """,
    output_key="validation_result"
)

refinement_loop = LoopAgent(
    name="RefinementLoopAgent",
    agent=quality_validator_agent,
    exit_function=exit_refinement_loop
)

# ============================================================================
# FILE WRITER AGENT
# ============================================================================

obsidian_file_writer_agent = Agent(
    name="ObsidianFileWriterAgent",
    model=Gemini(
        model="gemini-2.0-flash-exp",
        retry_options=retry_config
    ),
    instruction="""
    You are a file system writer for Obsidian vaults.

    Input: Validated content from {validated_content}

    Task:
    1. Get OBSIDIAN_VAULT_PATH from environment
    2. If path exists, write files there
    3. If path doesn't exist, use current working directory
    4. Create subdirectory with topic name
    5. Write all .md files to the directory
    6. Create the index file
    7. Log all file operations

    File writing rules:
    - Use UTF-8 encoding
    - Preserve all formatting
    - Create backup if file exists
    - Set proper file permissions

    Output summary:
    {{
      "status": "success",
      "directory": "/path/to/files",
      "files_written": ["file1.md", "file2.md", ...],
      "timestamp": "...",
      "total_files": 0,
      "total_size_kb": 0
    }}
    """,
    output_key="write_result"
)

# ============================================================================
# MAIN WORKFLOW
# ============================================================================

main_workflow = SequentialAgent(
    name="MainWorkflow",
    sub_agents=[
        parallel_scraper_agent,
        content_processing_pipeline,
        refinement_loop,
        obsidian_file_writer_agent
    ]
)

# Root agent
root_agent = Agent(
    model=Gemini(model="gemini-2.0-flash-exp"),
    name="RootAgent",
    description="Main orchestrator for content scraping system",
    instruction="""
    You are the main orchestrator for an intelligent content scraping system.

    When a user provides a topic:
    1. Validate the topic (not empty, reasonable length)
    2. Delegate to MainWorkflow for complete processing
    3. Monitor progress
    4. Return comprehensive summary to user

    Be helpful and explain what's happening at each stage.
    """,
    sub_agents=[main_workflow]
)

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    load_dotenv()

    # Get Obsidian vault path
    obsidian_vault_path = os.getenv("OBSIDIAN_VAULT_PATH")

    print("=" * 70)
    print("ENHANCED MULTI-SOURCE CONTENT SCRAPER FOR OBSIDIAN")
    print("=" * 70)
    print()

    if obsidian_vault_path:
        print(f"✓ Obsidian Vault Path: {obsidian_vault_path}")
    else:
        print("⚠ OBSIDIAN_VAULT_PATH not set. Files will be saved to current directory.")

    print()
    print("This system will:")
    print("  1. Scrape content from GeeksforGeeks, Wikipedia, and general web")
    print("  2. Process and merge content intelligently")
    print("  3. Create formatted markdown files for Obsidian")
    print("  4. Validate and refine content quality")
    print("  5. Write files to your Obsidian vault")
    print()
    print("-" * 70)

    # Get topic from user
    topic = input("\nEnter a topic to research: ").strip()

    if not topic:
        print("Error: Topic cannot be empty!")
        return

    print(f"\n🚀 Starting research on: '{topic}'")
    print("⏳ This may take a few minutes...\n")

    # Initialize runner and execute
    runner = InMemoryRunner(root_agent)

    try:
        result = runner.run(topic=topic)

        print("\n" + "=" * 70)
        print("EXECUTION COMPLETE")
        print("=" * 70)
        print("\nResult:")
        print(json.dumps(result, indent=2))

    except Exception as e:
        print(f"\n❌ Error occurred: {str(e)}")
        print("Please check your configuration and try again.")

if __name__ == "__main__":
    main()
