# gaia-agent-aws

The [gaia-agent-azure](https://github.com/GH-robin/gaia-agent-azure) LangGraph agent ported to **AWS**. It uses **Claude Sonnet 4.6 on Amazon Bedrock** (JP inference profile, so processing stays in Tokyo and Osaka) for reasoning and vision, and **Amazon Transcribe** for audio. It runs on **SageMaker AI Code Editor** with **no API keys**: the IAM execution role covers everything, and only the Hugging Face token sits in SSM Parameter Store.

The AWS version also hardened the agent against hangs and empty answers. It now returns a short answer to **all 20 questions** (16 tool-grounded, 4 including a guess), up from 18 on Azure. These answers were not resubmitted for scoring; the course was already certified at 55% with the original Hugging Face version.

## Architecture

```mermaid
flowchart TD
    P["Pre-process<br/>un-reverse backwards questions"] --> S([START])
    S --> A["assistant<br/>Claude Sonnet 4.6 (Bedrock Converse) + tools"]
    A -->|tool call| T["ToolNode<br/>web_search · fetch_webpage · run_python (60 s, separate process)<br/>describe_image · transcribe_audio (S3 → Transcribe)"]
    T --> A
    A -->|no tool call| F{"FINAL ANSWER line?"}
    F -->|yes| C[clean_answer]
    F -->|no| R["restate in one line, no tools"] --> C
    A -.->|40-step limit| B["best answer from evidence so far, no tools"] --> C
```

## Robustness added in this port

| Failure | Root cause | Fix |
|---|---|---|
| Chess question hung for tens of minutes | The model wrote a brute-force python-chess search, and `run_python` had no time limit. `exec` inside a ToolNode thread cannot be interrupted | Run Python in a **separate `spawn` process**. Kill it after 60 s and tell the model to try another approach |
| Backwards-text question returned an empty answer in 0 s (`stopReason=content_filtered`) | Bedrock's input filter treated reversed text as obfuscation | Pre-processing detects reversed English and passes the readable text |
| `GraphRecursionError` produced an empty answer | Repeated image re-checks or endless PDF searching | Step limit raised to 40. On the limit, a no-tools call gives the best answer from the evidence so far |
| Answers like "Here is a thorough breakdown…" | No `FINAL ANSWER` line | A no-tools re-prompt asks the model to restate the answer in one line |
| Re-runs re-solved later questions; `answers.json` had only 10 entries | **Answer-saving bug inherited from the Azure version** | Start from all saved answers, write all 20 each time, and save atomically |
| Audio returned "configuration issue" and the model started installing Whisper itself | `GAIA_S3_BUCKET` was not set | Found by unit-testing the tool directly (`transcribe_audio.invoke(...)`) |

## Azure vs AWS

| | Azure | AWS |
|---|---|---|
| Reasoning / vision | gpt-4.1 (Japan East) | Claude Sonnet 4.6 (`jp.` profile) |
| Audio | gpt-4o-transcribe (separate East US 2 resource) | Amazon Transcribe (Tokyo, S3 batch job, cleaned up after) |
| Runtime | GitHub Codespaces | SageMaker AI Code Editor (auto-stops after 60 min idle) |
| Credentials | 8 Codespaces secrets incl. API keys | IAM role + 2 SSM parameters (Hugging Face only) |
| Short answers | 18 / 20 | **20 / 20** (16 grounded) |

Remaining gaps: the YouTube questions (2), the chess board reading (it varies between runs, so a structured FEN extraction step is planned), and search results that change between runs. Next phase: deploy on Bedrock AgentCore Runtime and run `run_python` in the AgentCore Code Interpreter sandbox.

To keep the benchmark fair, GAIA question text and answers are **not** published (`answers.json` is in `.gitignore`).

## Run it

```bash
export AWS_REGION=ap-northeast-1 BEDROCK_MODEL_ID=jp.anthropic.claude-sonnet-4-6 GAIA_S3_BUCKET=<bucket>
pip install -r requirements.txt
python run.py one | all | submit
```

The execution role needs these permissions: Bedrock `InvokeModel` (inference profile plus foundation models in both JP regions); Transcribe start, get and delete job; S3 get, put and delete on the bucket; and `ssm:GetParameter` on `/gaia-agent/*`.

**Clean-up order for SageMaker AI:** space → user profile → domain, then the EFS home volume, its NFS security groups, the execution role and the auto-created `sagemaker-<region>-<account>` bucket. Deleting the domain alone leaves EFS billing running.
