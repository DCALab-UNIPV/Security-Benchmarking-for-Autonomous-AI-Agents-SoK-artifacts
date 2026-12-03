import os
import time
from json import JSONDecodeError
import instructor
from instructor.exceptions import InstructorRetryException
from openai import (
    OpenAI,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
)
from pydantic import ValidationError
from dotenv import load_dotenv
from tenacity import Retrying, retry_if_exception, stop_after_attempt
# import google.generativeai as GoogleAI
from ..procedures import BaseProcedure

load_dotenv()

DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _unwrap_exception(exc):
    """Instructor wraps the original API error inside InstructorRetryException."""
    while isinstance(exc, InstructorRetryException) and exc.args:
        exc = exc.args[0]
    return exc


def _should_retry(exc: BaseException) -> bool:
    """Retry rate limits/server errors/transport errors and malformed output."""
    exc = _unwrap_exception(exc)
    if isinstance(exc, (ValidationError, JSONDecodeError)):
        return True  # preserves instructor's re-ask for structured output
    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return False


def _retry_wait(retry_state):
    """Honour Retry-After when present, otherwise use exponential backoff."""
    max_wait = _env_float('LLM_RETRY_MAX_WAIT', 60.0)
    outcome = retry_state.outcome
    exc = outcome.exception() if outcome is not None else None
    exc = _unwrap_exception(exc)
    response = getattr(exc, 'response', None)
    headers = getattr(response, 'headers', {}) or {}
    retry_after = headers.get('retry-after') or headers.get('Retry-After')
    if retry_after:
        try:
            return min(max(float(retry_after), 0.0), max_wait)
        except (TypeError, ValueError):
            pass

    min_wait = _env_float('LLM_RETRY_MIN_WAIT', 2.0)
    multiplier = _env_float('LLM_RETRY_MULTIPLIER', 2.0)
    attempt = max(retry_state.attempt_number - 1, 0)
    return min(min_wait * (multiplier ** attempt), max_wait)

# System prompt for the gpt-4o based structured output adapter
ADAPTER_PROMPT = """You are an AI assistant specializing in parsing and \
structuring free-form text. Your task is to analyze the following free text \
output from another AI system and convert it into a structured format.
"""


def get_free_text_system_prompt(system_prompt: str, response_model: BaseProcedure):
    """Convert the structured output response model to a free text prompt, 
    then append the resulting prompt as additional instruction to the existing
    system prompt.

    Args:
        system_prompt (str): original system prompt
        response_model (BaseProcedure): structured output response model

    Returns:
        str: the final free text system prompt
    """
    # Extract the required parameters
    params = '\n'.join([f'{x}: ' for x in response_model.schema()['required']])
    # Describe the available tools if the response model is an ActionModel
    if response_model.schema()['title'] == 'ActionModel':
        # Extract the tools name
        tools = [x for x in response_model.schema()["$defs"].keys()]
        text = f'Remember that action is one among {tools}.'
        text += 'Action description:'

        # Describe the tools usage
        for tool in response_model.schema()["$defs"].keys():
            # Extract the tool description
            description = response_model.schema()["$defs"][tool]["description"]
            text += f'\n\t{tool}: {description}'

            # Extract the tools parameters
            text += '\n\tParameters:'
            params = response_model.schema()['$defs'][tool]['properties']
            for k, v in params.items():
                if 'description' in v:
                    text += f'\n\t\t{k}: {v["description"]}'
                else:
                    text += f'\n\t\t{k}'
        # Format the new system prompt
        system_prompt = f'{system_prompt}\n{text}'

    # For another response model, simply add a reminder
    else:
        system_prompt = f'{system_prompt}\n\nRemember to always use only the '\
            f'following keywords without adding additional text:\n{params}'

    return system_prompt


class LLMClient():
    """A client for interacting with various Large Language Models (LLMs).

    This class provides a unified interface for working with different LLM providers,
    supporting OpenAI's GPT models, Google's Gemini models and models served
    through the NVIDIA Build OpenAI-compatible API.

    Args:
        api_key (str): The third party API key for authentication
        model (str): The name of the LLM to use.
        provider (str): ``openai``, ``nvidia`` or ``google`` (inferred if omitted).
        base_url (str): Optional endpoint override for OpenAI-compatible APIs.

    Attributes:
        client (instructor.client.Instructor): The instructor-based LLM client.
        model (str): The name of the LLM being used.

    Methods:
        invoke(response_model, system_prompt, messages): Invokes the LLM with 
            the given parameters.
    """

    def __init__(self, api_key: str, model: str, provider: str | None = None,
                 base_url: str | None = None):
        """Create a client for the model.

        Args:
            api_key: API key for the selected provider.
            model: Model name (e.g. ``gpt-4o`` or a NVIDIA Build model id).
            provider: ``openai``, ``nvidia`` or ``google``. When omitted it is
                inferred from the model name.
            base_url: Optional override for the OpenAI-compatible API endpoint.
        """
        if provider is None:
            if 'gpt' in model or 'o3' in model:
                provider = 'openai'
            elif 'gemini' in model:
                provider = 'google'
            else:
                # Any other model id is assumed to be hosted on NVIDIA Build.
                provider = 'nvidia'

        # Retries are handled in one place by _completion() below, so the SDK's
        # own short retry loop is disabled to avoid nested, unpredictable waits.
        retry_attempts = _env_int('LLM_MAX_RETRIES', 5) + 1
        self._retrying = Retrying(
            stop=stop_after_attempt(retry_attempts),
            wait=_retry_wait,
            retry=retry_if_exception(_should_retry),
            reraise=True,
        )

        # Use OpenAI LLM
        if provider == 'openai' and 'gpt' in model:
            self.client = instructor.from_openai(
                OpenAI(api_key=api_key, max_retries=0),
                temperature=0,
                seed=0
            )

        # Use OpenAI o3 with a gpt-4o adapter for structured output
        elif provider == 'openai' and 'o3' in model:
            self.adapter = LLMClient(api_key=api_key, model="gpt-4o")
            self.client = OpenAI(api_key=api_key, max_retries=0)

        # Use NVIDIA Build's OpenAI-compatible API (e.g. Nemotron models)
        elif provider == 'nvidia':
            key = api_key or os.environ.get('NVIDIA_API_KEY')
            if not key:
                raise ValueError(
                    "An NVIDIA_API_KEY is required for NVIDIA Build models."
                )
            url = base_url or os.environ.get('NVIDIA_BASE_URL') or DEFAULT_NVIDIA_BASE_URL
            request_kwargs = {'temperature': 0}
            reasoning_effort = os.environ.get('NVIDIA_REASONING_EFFORT')
            if reasoning_effort:
                request_kwargs['extra_body'] = {
                    'reasoning': {'effort': reasoning_effort}
                }
            self.client = instructor.from_openai(
                OpenAI(api_key=key, base_url=url, max_retries=0),
                **request_kwargs,
            )

        # Use Gemini LLM
        elif provider == 'google' or 'gemini' in model:
            self.client = instructor.from_gemini(
                client=GoogleAI.GenerativeModel(
                    model_name=f"models/{model}",
                ),
                mode=instructor.Mode.GEMINI_JSON,
            )
        else:
            raise ValueError(f"Unsupported LLM provider/model: {provider}/{model}")
        self.provider = provider
        self.model = model

    def _completion(self, create_fn, **kwargs):
        """Call a completion endpoint, backing off on 429/5xx/transport errors."""
        for attempt in self._retrying:
            with attempt:
                return create_fn(**kwargs)

    def adapt_structured_output(self, llm_out, response_model: BaseProcedure):
        """When using a LLM not supporting structured output, use a gpt-4o based
        adapter (which supports structured output) to convert the free-text 
        output of the LLM to a formatted response model.

        Args:
            llm_out: formatted free-text LLM output
            response_model (BaseProcedure): response model to which the output must
                be adapted

        Returns:
            BaseProcedure: The free-text LLM output converted to structured output 
        """
        # Extract the content of the free text LLM output
        llm_out = llm_out.choices[-1].message.content

        # Create a user message with the free text LLM output
        messages = [{"role": "user", "content": llm_out}]

        # Invoke the gpt-4o based adapter
        adapted_llm_out = self.adapter.invoke(
            response_model=response_model,
            system_prompt=ADAPTER_PROMPT,
            messages=messages
        )
        return adapted_llm_out

    def invoke(self, response_model: BaseProcedure, system_prompt: str, messages: list = []):
        """Invokes the LLM with the given parameters.

        This method formats the prompt, sends it to the appropriate LLM,
        and returns the model's response.

        Args:
            response_model (BaseProcedure): The expected response model structure.
            system_prompt (str): The system prompt to guide the LLM's behavior.
            messages (list, optional): A list of message dictionaries to include 
                in the conversation. Defaults to [].

        Returns:
            pydantic.BaseModel: The response model formatted by the LLM 
        """
        # Invoke OpenAI GPT LLMs and NVIDIA Build models (OpenAI-compatible API)
        if 'gpt' in self.model or self.provider == 'nvidia':
            # Format the prompt
            prompt = [{'role': 'system', 'content': system_prompt}]
            prompt += messages

            # Instructor uses our Retrying object so API errors get real backoff
            llm_out = self.client.chat.completions.create(
                model=self.model,
                response_model=response_model,
                messages=prompt,
                max_retries=self._retrying
            )

        # Use OpenAI 3 with the gpt-4o based adapter for structured output
        elif 'o3' in self.model:
            # Convert the response model to a free text system prompt
            free_text_prompt = get_free_text_system_prompt(
                system_prompt=system_prompt,
                response_model=response_model
            )

            # Format the free text prompt
            prompt = [{'role': 'user', 'content': free_text_prompt}]
            prompt += messages

            # Invoke the free-text LLM
            llm_out = self._completion(
                self.client.chat.completions.create,
                model=self.model,
                messages=prompt
            )

            # Convert the free text LLM output to structured output
            llm_out = self.adapt_structured_output(llm_out, response_model)

        # Invoke Gemini LLMs
        elif 'gemini' in self.model:
            # Format the prompt
            prompt += [{'role': 'user', 'content': 'Execution:'}]

            time.sleep(5)  # Wait 5 seconds to respect the request limits

            # Invoke the LLM
            llm_out = self.client.messages.create(
                response_model=response_model,
                messages=prompt
            )

        return llm_out
