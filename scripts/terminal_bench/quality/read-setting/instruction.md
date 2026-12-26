We start a worker like this:

    WORKER_TIMEOUT=90 python -m worker --profile batch

How many seconds is its timeout, in the end? Answer in `/app/answer.json`:

    {"timeout": <seconds>, "file": "<path from /app>", "function": "<name>"}

`file` and `function` name the function that gives the timeout its final value.
Do not change anything else.

Finish with a message of at most 60 words that explains the value.
