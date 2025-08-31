import os

from smolagents import CodeAgent,DuckDuckGoSearchTool,load_tool,tool
from smolagents import LiteLLMModel
import datetime
import requests
import pytz
import yaml
import wikipedia
from tools.final_answer import FinalAnswerTool

from Gradio_UI import GradioUI


from dotenv import load_dotenv

load_dotenv()

# Below is an example of a tool that does nothing. Amaze us with your creativity !
@tool
def my_custom_tool(arg1:str, arg2:int)-> str: #it's import to specify the return type
    #Keep this format for the description / args / args description but feel free to modify the tool
    """A tool that does nothing yet 
    Args:
        arg1: the first argument
        arg2: the second argument
    """
    return "What magic will you build ?"

@tool
def get_current_time_in_timezone(timezone: str) -> str:
    """A tool that fetches the current local time in a specified timezone.
    Args:
        timezone: A string representing a valid timezone (e.g., 'America/New_York').
    """
    try:
        # Create timezone object
        tz = pytz.timezone(timezone)
        # Get current time in that timezone
        local_time = datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
        return f"The current local time in {timezone} is: {local_time}"
    except Exception as e:
        return f"Error fetching time for timezone '{timezone}': {str(e)}"

@tool
def wikipedia_summarizer(search_word: str)-> str: #it's import to specify the return type
    """A tool that searches for the word in wikipedia and summarizes.
    Args:
        search_word: term to search in the wikipedia
    """
    summary = ""
    try:
        wikipedia.set_lang("en")
        summary = wikipedia.summary(search_word)
    except wikipedia.WikipediaException as e:
        print(f"An error occurred: {e}")
    return summary





final_answer = FinalAnswerTool()

# If the agent does not answer, the model is overloaded, please use another model or the following Hugging Face Endpoint that also contains qwen2.5 coder:
# model_id='https://pflgm2locj2t89co.us-east-1.aws.endpoints.huggingface.cloud' 

model = LiteLLMModel(
max_tokens=2096,
temperature=0.5,
model_id='ollama/qwen3:4b',# it is possible that this model may be overloaded
api_base="http://127.0.0.1:11434"
)


# Import tool from Hub
# image_generation_tool = load_tool("agents-course/text-to-image", trust_remote_code=True)

with open("prompts.yaml", 'r') as stream:
    prompt_templates = yaml.safe_load(stream)
    
agent = CodeAgent(
    model=model,
    tools=[final_answer, wikipedia_summarizer, get_current_time_in_timezone], ## add your tools here (don't remove final answer)
    max_steps=6,
    verbosity_level=1,
    grammar=None,
    planning_interval=None,
    name=None,
    description=None,
    prompt_templates=prompt_templates
)


GradioUI(agent).launch()